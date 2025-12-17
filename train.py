"""
Training script for Vision Transformer on CIFAR-100
with RandAugment and Mixup augmentation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.transforms import autoaugment

import numpy as np
import random
import time
import argparse
from pathlib import Path

from vit import vit_small, vit_tiny, vit_base, count_parameters


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Mixup:
    """
    Mixup augmentation: creates convex combinations of pairs of examples.
    Paper: "mixup: Beyond Empirical Risk Minimization" (Zhang et al., 2018)
    """
    def __init__(self, alpha=0.8):
        self.alpha = alpha

    def __call__(self, images, labels, num_classes=100):
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0

        batch_size = images.size(0)
        index = torch.randperm(batch_size).to(images.device)

        # Mix images
        mixed_images = lam * images + (1 - lam) * images[index]

        # Convert labels to one-hot and mix
        labels_one_hot = torch.zeros(batch_size, num_classes, device=images.device)
        labels_one_hot.scatter_(1, labels.unsqueeze(1), 1)

        labels_shuffled = torch.zeros(batch_size, num_classes, device=images.device)
        labels_shuffled.scatter_(1, labels[index].unsqueeze(1), 1)

        mixed_labels = lam * labels_one_hot + (1 - lam) * labels_shuffled

        return mixed_images, mixed_labels


def mixup_criterion(pred, mixed_labels):
    """Cross entropy loss for mixup (with soft labels)."""
    log_probs = torch.log_softmax(pred, dim=1)
    loss = -torch.sum(mixed_labels * log_probs, dim=1)
    return loss.mean()


def get_dataloaders(batch_size=128, num_workers=4):
    """
    Get CIFAR-100 dataloaders with RandAugment.
    """
    # Training transforms with RandAugment
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        autoaugment.RandAugment(num_ops=2, magnitude=9),  # RandAugment
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761]
        ),
        transforms.RandomErasing(p=0.25)  # Cutout-like augmentation
    ])

    # Validation/test transforms (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761]
        )
    ])

    # Download and load datasets
    train_dataset = torchvision.datasets.CIFAR100(
        root='./data', train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR100(
        root='./data', train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, test_loader


def train_epoch(model, train_loader, optimizer, scheduler, mixup, device, num_classes=100):
    """Train for one epoch with Mixup."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # Apply Mixup
        mixed_images, mixed_labels = mixup(images, labels, num_classes)

        optimizer.zero_grad()
        outputs = model(mixed_images)
        loss = mixup_criterion(outputs, mixed_labels)

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        # For accuracy, use original labels (not mixed)
        with torch.no_grad():
            outputs_orig = model(images)
            _, predicted = outputs_orig.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100. * correct / total
    avg_loss = total_loss / len(train_loader)

    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, test_loader, device):
    """Evaluate model on test set."""
    model.eval()
    correct = 0
    total = 0
    total_loss = 0
    criterion = nn.CrossEntropyLoss()

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    accuracy = 100. * correct / total
    avg_loss = total_loss / len(test_loader)

    return avg_loss, accuracy


def main(args):
    # Setup
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model
    model_dict = {
        'tiny': vit_tiny,
        'small': vit_small,
        'base': vit_base
    }
    model = model_dict[args.model](num_classes=100).to(device)
    print(f"\nModel: ViT-{args.model.capitalize()}")
    print(f"Parameters: {count_parameters(model):,}")

    # Data
    train_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    print(f"Training samples: {len(train_loader.dataset):,}")
    print(f"Test samples: {len(test_loader.dataset):,}")

    # Mixup
    mixup = Mixup(alpha=args.mixup_alpha)

    # Optimizer with weight decay
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )

    # Cosine annealing with warmup
    total_steps = len(train_loader) * args.epochs
    warmup_steps = len(train_loader) * args.warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        else:
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Training loop
    best_acc = 0
    save_path = Path(args.save_dir)
    save_path.mkdir(exist_ok=True)

    print(f"\nStarting training for {args.epochs} epochs...")
    print("-" * 60)

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, mixup, device
        )

        # Evaluate
        test_loss, test_acc = evaluate(model, test_loader, device)

        epoch_time = time.time() - start_time

        # Print progress
        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | "
              f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s")

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
            }, save_path / 'best_model.pth')
            print(f"  -> New best model saved! Acc: {best_acc:.2f}%")

    print("-" * 60)
    print(f"Training complete! Best Test Accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train ViT on CIFAR-100')

    # Model
    parser.add_argument('--model', type=str, default='small',
                        choices=['tiny', 'small', 'base'],
                        help='Model variant (default: small)')

    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=300,
                        help='Number of training epochs (default: 300)')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size (default: 128)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--weight-decay', type=float, default=0.05,
                        help='Weight decay (default: 0.05)')
    parser.add_argument('--warmup-epochs', type=int, default=10,
                        help='Warmup epochs (default: 10)')

    # Augmentation
    parser.add_argument('--mixup-alpha', type=float, default=0.8,
                        help='Mixup alpha (default: 0.8)')

    # Other
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--save-dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')

    args = parser.parse_args()
    main(args)
