"""Train MobileNetV3-Small (ImageNet pretrained) in two phases with early stopping."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import yaml

from results_store import update_results


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_config(config_path: Path) -> dict:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Create train (augmented) and val (clean) torchvision transforms."""
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, val_tf


def build_model(num_classes: int, dropout: float = 0.2, pretrained: bool = True) -> nn.Module:
    """Load MobileNetV3-Small and replace the classification head."""
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    for module in model.classifier:
        if isinstance(module, nn.Dropout):
            module.p = dropout
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, unfreeze_last_blocks: int = 0) -> None:
    """Freeze backbone features, optionally unfreezing the last N blocks."""
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    if unfreeze_last_blocks > 0:
        for block in list(model.features.children())[-unfreeze_last_blocks:]:
            for param in block.parameters():
                param.requires_grad = True


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one train or eval epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def save_training_curves(
    history: dict[str, list[float]],
    phase1_end_epoch: int,
    out_path: Path,
) -> None:
    """Plot and save train/val loss and accuracy curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    if 0 < phase1_end_epoch < len(history["train_loss"]):
        ax1.axvline(phase1_end_epoch + 0.5, color="gray", linestyle="--", label="Phase 2 Start")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train Acc")
    ax2.plot(epochs, history["val_acc"], label="Val Acc")
    if 0 < phase1_end_epoch < len(history["train_acc"]):
        ax2.axvline(phase1_end_epoch + 0.5, color="gray", linestyle="--", label="Phase 2 Start")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def run_dry_check(cfg: dict, device: torch.device) -> None:
    """Verify MobileNetV3-Small download, transforms, and one forward/backward step."""
    image_size = int(cfg["prepare_data"]["image_size"])
    num_classes = len(cfg["classes"])
    train_cfg = cfg["train"]

    model = build_model(num_classes=num_classes, dropout=float(train_cfg["dropout"]), pretrained=True).to(device)
    set_backbone_trainable(model, unfreeze_last_blocks=0)
    p1_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    set_backbone_trainable(model, unfreeze_last_blocks=int(train_cfg["unfreeze_last_blocks"]))
    p2_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    dummy_x = torch.randn(2, 3, image_size, image_size, device=device)
    dummy_y = torch.tensor([0, 1], dtype=torch.long, device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg["phase2_lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    optimizer.zero_grad()
    out = model(dummy_x)
    loss = criterion(out, dummy_y)
    loss.backward()
    optimizer.step()

    print(f"[DRY-RUN OK] device={device} | total_params={total_params:,} | "
          f"phase1_trainable={p1_trainable:,} | phase2_trainable={p2_trainable:,} | "
          f"output_shape={tuple(out.shape)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small classifier in 2 phases.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Verify model build and forward/backward pass only")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device = get_device()

    if args.dry_run:
        run_dry_check(cfg, device)
        return

    splits_root = Path(cfg["paths"]["splits_dir"])
    models_root = Path(cfg["paths"]["models_dir"])
    outputs_root = Path(cfg["paths"]["outputs_dir"])
    models_root.mkdir(parents=True, exist_ok=True)
    outputs_root.mkdir(parents=True, exist_ok=True)

    train_dir = splits_root / "train"
    val_dir = splits_root / "val"
    image_size = int(cfg["prepare_data"]["image_size"])
    train_tf, val_tf = build_transforms(image_size)

    try:
        train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
        val_ds = datasets.ImageFolder(val_dir, transform=val_tf)
    except FileNotFoundError:
        print("[INFO] No training/validation images found in data/splits/{train,val}.")
        print("       Record videos -> run extract_frames.py -> run prepare_data.py -> re-run train.py.")
        return

    if len(train_ds) == 0 or len(val_ds) == 0:
        print(f"[INFO] Insufficient data: train={len(train_ds)}, val={len(val_ds)}.")
        print("       Ensure both train and val splits contain images before training.")
        return

    train_cfg = cfg["train"]
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg["num_workers"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Device: {device} | Classes: {train_ds.classes} | Train: {len(train_ds)} | Val: {len(val_ds)}")

    model = build_model(
        num_classes=len(train_ds.classes),
        dropout=float(train_cfg["dropout"]),
        pretrained=True,
    ).to(device)
    criterion = nn.CrossEntropyLoss()

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    patience = int(train_cfg["early_stopping_patience"])

    # Phase 1: Freeze backbone, train classifier head
    print("\n--- Phase 1: Training classifier head (backbone frozen) ---")
    set_backbone_trainable(model, unfreeze_last_blocks=0)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg["phase1_lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    no_improve = 0
    for epoch in range(1, int(train_cfg["phase1_epochs"]) + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, None)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"  [P1 Epoch {epoch:02d}] train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} acc={va_acc:.4f}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping Phase 1 after {epoch} epochs.")
                break

    phase1_end_epoch = len(history["train_loss"])

    # Phase 2: Unfreeze last blocks with 10x lower LR
    print("\n--- Phase 2: Fine-tuning last backbone blocks + head ---")
    model.load_state_dict(best_state)
    set_backbone_trainable(model, unfreeze_last_blocks=int(train_cfg["unfreeze_last_blocks"]))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg["phase2_lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    no_improve = 0
    for epoch in range(1, int(train_cfg["phase2_epochs"]) + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, None)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"  [P2 Epoch {epoch:02d}] train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} acc={va_acc:.4f}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping Phase 2 after {epoch} epochs.")
                break

    best_model_path = models_root / "best_model.pth"
    torch.save(
        {
            "model_state_dict": best_state,
            "classes": train_ds.classes,
            "class_to_idx": train_ds.class_to_idx,
            "image_size": image_size,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
        },
        best_model_path,
    )
    print(f"\nSaved best model to {best_model_path} (best_val_loss={best_val_loss:.4f}, best_val_acc={best_val_acc:.4f})")

    curves_path = outputs_root / "training_curves.png"
    save_training_curves(history, phase1_end_epoch, curves_path)
    print(f"Saved training curves to {curves_path}")

    update_results(
        outputs_root,
        "train",
        {
            "classes": train_ds.classes,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "phase1_epochs_run": phase1_end_epoch,
            "total_epochs_run": len(history["train_loss"]),
            "best_val_loss": round(best_val_loss, 6),
            "best_val_acc": round(best_val_acc, 6),
            "history": history,
            "checkpoint": str(best_model_path),
            "training_curves": "training_curves.png",
        },
    )


if __name__ == "__main__":
    main()
