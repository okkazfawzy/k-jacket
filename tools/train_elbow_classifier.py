"""Train binary PointNet classifier for elbow detection (elbow vs not-elbow).

Trains on the prepared elbow_classifier dataset (1,072 elbows + 1,200 non-elbows
train; 269+300 val) for industrial-grade elbow detection.

Usage::

    python -m tools.train_elbow_classifier --epochs 50 --batch 32 --lr 0.001

Output:
    models/elbow_classifier.pt - best model checkpoint
    artifacts/elbow_training.json - training curves + final metrics
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from kjacket.ml_classify import PointNetClassifier, sample_fixed_points
from kjacket.validation_pipework import load_xyz, normalize_units, voxel_downsample, limit_points


class ElbowDataset(Dataset):
    """Binary elbow classification dataset."""
    
    def __init__(self, root: Path, n_points: int = 2048, seed: int = 42):
        self.n_points = n_points
        self.seed = seed
        self.files = []
        self.labels = []
        
        # Load elbow class (label=1)
        elbow_dir = root / "elbow"
        if elbow_dir.exists():
            for f in elbow_dir.glob("*.xyz"):
                self.files.append(f)
                self.labels.append(1)
        
        # Load not-elbow class (label=0)
        not_elbow_dir = root / "not_elbow"
        if not_elbow_dir.exists():
            for f in not_elbow_dir.glob("*.xyz"):
                self.files.append(f)
                self.labels.append(0)
        
        print(f"  Loaded {len(self.files)} files from {root.name}: "
              f"{sum(self.labels)} elbows, {len(self.labels) - sum(self.labels)} non-elbows")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        pts = load_xyz(self.files[idx])
        pts = normalize_units(pts)
        pts = voxel_downsample(pts, voxel_mm=2.0)
        pts = limit_points(pts, budget=250_000)
        pts = sample_fixed_points(pts, n=self.n_points, seed=self.seed + idx)
        # PointNet expects (3, n_points)
        return torch.from_numpy(pts.T).float(), self.labels[idx]


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for pts, labels in loader:
        pts, labels = pts.to(device), labels.to(device)
        
        optimizer.zero_grad()
        logits = model(pts)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * pts.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += pts.size(0)
    
    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for pts, labels in loader:
            pts, labels = pts.to(device), labels.to(device)
            logits = model(pts)
            loss = criterion(logits, labels)
            
            total_loss += loss.item() * pts.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += pts.size(0)
            
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    acc = correct / total
    
    # Binary metrics
    preds = np.array(all_preds)
    labels = np.array(all_labels)
    
    # Elbow (class=1) metrics
    elbow_mask = labels == 1
    if elbow_mask.sum() > 0:
        elbow_recall = (preds[elbow_mask] == 1).sum() / elbow_mask.sum()
    else:
        elbow_recall = 0.0
    
    # Non-elbow (class=0) metrics
    non_elbow_mask = labels == 0
    if non_elbow_mask.sum() > 0:
        non_elbow_precision = (preds[non_elbow_mask] == 0).sum() / non_elbow_mask.sum()
    else:
        non_elbow_precision = 0.0
    
    # FP rate (non-elbows classified as elbows)
    fp_rate = (preds[non_elbow_mask] == 1).sum() / non_elbow_mask.sum() if non_elbow_mask.sum() > 0 else 0.0
    
    return total_loss / total, acc, elbow_recall, fp_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("data/elbow_classifier"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--n-points", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    print(f"Device: {device}")
    
    # Load datasets
    print("\nLoading datasets...")
    train_ds = ElbowDataset(args.data_root / "train", n_points=args.n_points, seed=args.seed)
    val_ds = ElbowDataset(args.data_root / "val", n_points=args.n_points, seed=args.seed)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    
    # Compute class weights (balance)
    n_elbow = sum(train_ds.labels)
    n_not = len(train_ds.labels) - n_elbow
    weight = torch.tensor([n_elbow / n_not, 1.0]).to(device)
    print(f"Class weights: not_elbow={weight[0]:.3f}, elbow={weight[1]:.3f}")
    
    # Model
    model = PointNetClassifier(n_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    best_val_acc = 0.0
    best_epoch = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "val_elbow_recall": [], "val_fp_rate": []}
    
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, elbow_recall, fp_rate = validate(model, val_loader, criterion, device)
        
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_elbow_recall"].append(elbow_recall)
        history["val_fp_rate"].append(fp_rate)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc": val_acc,
                "elbow_recall": elbow_recall,
                "fp_rate": fp_rate,
                "n_points": args.n_points,
                "classes": ["not_elbow", "elbow"],
            }, "models/elbow_classifier.pt")
        
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            print(f"[{epoch+1:3d}/{args.epochs}] "
                  f"train={train_acc:.3f} val={val_acc:.3f} "
                  f"elbow_recall={elbow_recall:.3f} fp={fp_rate:.3f} "
                  f"{'*BEST*' if epoch == best_epoch else ''}")
    
    elapsed = time.perf_counter() - t0
    print(f"\nTraining completed in {elapsed:.1f}s")
    print(f"Best val_acc={best_val_acc:.4f} at epoch {best_epoch+1}")
    
    # Save training history
    meta = {
        "epochs": args.epochs,
        "batch_size": args.batch,
        "lr": args.lr,
        "n_points": args.n_points,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "final_elbow_recall": history["val_elbow_recall"][best_epoch],
        "final_fp_rate": history["val_fp_rate"][best_epoch],
        "training_time_s": elapsed,
        "history": history,
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/elbow_training.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved: models/elbow_classifier.pt, artifacts/elbow_training.json")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
