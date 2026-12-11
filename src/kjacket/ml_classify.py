"""Learned part-family classifier (valve / flange / sleeve) for K-JACKET.

Backs the "AI-assisted" step of the client workflow with a real learned model
instead of the weak geometric heuristic. Design:

- Trained on the public **Pipework** dataset (real industrial scans), using
  only the three MVP families, on point clouds **normalised to millimetres and
  aligned to the local Z-axis** — exactly the representation the K-JACKET
  pipeline produces in `step3_classify.align_to_z`. Training and inference share
  this convention, so the model plugs straight into the pipeline.
- A PointNet-style deep classifier (shared-MLP + max-pool global descriptor).
  No T-net: the input is already canonicalised/axis-aligned, so an input
  transform adds no value.
- **Class weights** counter the severe imbalance (Pipe/sleeve = 72, flange =
  1.6k, valve = 699 in Pipework) so the rare sleeve class is learned, not
  ignored.
- Kept inside the Open3D/torch ML environment (``.venv310``); the lightweight
  global CAD stack never imports torch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .validation_pipework import normalize_units
from .step3_classify import _pca_eigensystem, _rotate_to_z, align_to_z, choose_axis
from .models import ClassificationResult

CLASSES = ["sleeve", "flange", "valve"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# hard-coded to match the trained checkpoint (see scripts/train/learned_classifier.py)
DEFAULT_N_POINTS = 1024
SAMPLE_SEED = 42


def default_device() -> str:
    """Pick the best available compute device (CUDA > CPU)."""
    return "cuda" if torch.cuda.is_available() else "cpu"

# class weights (inverse-frequency, L2-normalised) computed for Pipework counts:
#   sleeve=72, flange=1617, valve=699
_CLASS_WEIGHTS = {
    "sleeve": 0.700, "flange": 0.031, "valve": 0.072,
}
DEFAULT_WEIGHTS = [ _CLASS_WEIGHTS[c] for c in CLASSES ]


def set_seed(seed: int = 0) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_fixed_points(points: np.ndarray, n: int = 2048, seed: int | None = None) -> np.ndarray:
    """Deterministic subset to exactly ``n`` points per cloud.

    Uses a seeded RNG so repeated calls with the same ``seed`` are identical.
    When the cloud is larger than ``n`` points, sample without replacement;
    otherwise tile by resampling with replacement to reach ``n``.
    """
    m = len(points)
    rng = np.random.default_rng(seed)
    if m <= n:
        idx = rng.integers(0, m, size=n)
    else:
        idx = rng.choice(m, size=n, replace=False)
    return points[idx].astype(np.float32)


def _normalise_scale(points: np.ndarray) -> np.ndarray:
    r"""Normalise a canonicalised cloud to a mean-free, unit-span box.

    After Z-alignment the cloud is translated to its centroid and rescaled so
    its spatial span is unit, making the network invariant to absolute part
    size (a 2\" flange and a 36\" flange look identical at this stage).
    """
    pts = points - points.mean(axis=0)
    span = float(np.max(pts.max(axis=0) - pts.min(axis=0))) or 1.0
    return pts / span


# ---------------------------------------------------------------------------
# PointNet classification network
# ---------------------------------------------------------------------------

class PointNetClassifier(nn.Module):
    """Classification head of the PointNet architecture (no T-net).

    Input: ``(B, 3, N)`` batch of Z-aligned, unit-scale point sets.
    Output: ``(B, n_classes)`` logits.
    """

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, pts):  # pts: (B, 3, N)
        feat = self.mlp1(pts)
        feat = self.mlp2(feat)
        global_feat = feat.max(dim=-1).values  # (B, 1024)
        return self.head(global_feat)


# ---------------------------------------------------------------------------
# Dataset + training helpers
# ---------------------------------------------------------------------------

def build_tensors(points_list: list[np.ndarray], labels: list[int],
                  n_points: int = 2048, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Build batched ``(points (B,3,N), labels (B,))`` tensors.

    Each cloud is canonically aligned to Z (PCA axis), unit-scale normalised,
    and sampled to ``n_points``.
    """
    rng = np.random.default_rng(seed)
    arrs = []
    for pts in points_list:
        pts = normalize_units(np.asarray(pts, dtype=np.float64))
        eigvals, eigvecs = _pca_eigensystem(pts)
        # same axis choice as the production pipeline (tightest radial profile)
        axis, _src, _conf, _det = choose_axis(pts, eigvals, eigvecs)
        rotation = _rotate_to_z(axis)
        aligned = align_to_z(pts, rotation)
        aligned = _normalise_scale(aligned)
        s = sample_fixed_points(aligned, n_points, seed=int(rng.integers(0, 1 << 30)))
        arrs.append(s.T.astype(np.float32))  # (3, N)
    pts_t = torch.from_numpy(np.stack(arrs)).contiguous()
    lab_t = torch.tensor(labels, dtype=torch.long)
    return pts_t, lab_t


def train_model(pts_t: torch.Tensor, lab_t: torch.Tensor, val_pts=None, val_lab=None,
                epochs: int = 60, batch_size: int = 16, lr: float = 1e-3,
                weights=None, seed: int = 0, device: str | None = None,
                progress=True):
    """Train ``PointNetClassifier`` with class-weighted cross-entropy.

    Returns ``(model, history)`` where ``history`` records per-epoch train loss
    and (train/val) accuracy. ``device`` defaults to the best available
    (CUDA > CPU).
    """
    import time
    set_seed(seed)
    device = device or default_device()
    n_classes = len(CLASSES)
    model = PointNetClassifier(n_classes).to(device)
    cls_weights = torch.tensor(weights if weights is not None else DEFAULT_WEIGHTS, dtype=torch.float32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.5)
    loss_fn = nn.CrossEntropyLoss(weight=cls_weights)

    n = pts_t.shape[0]
    history = []
    for ep in range(epochs):
        model.train()
        order = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            x = pts_t[idx].to(device)
            y = lab_t[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()

        train_acc = _accuracy(model, pts_t, lab_t, batch_size, device)
        val_acc = None
        if val_pts is not None:
            val_acc = _accuracy(model, val_pts, val_lab, batch_size, device)
        rec = {"epoch": ep + 1, "loss": round(tot / max(1, (n + batch_size - 1) // batch_size), 4),
               "train_acc": round(train_acc, 4)}
        if val_acc is not None:
            rec["val_acc"] = round(val_acc, 4)
        history.append(rec)
        if progress:
            print(f"  ep {ep+1:>3}  loss={rec['loss']:.4f}  train_acc={train_acc:.2%}"
                  + (f"  val_acc={val_acc:.2%}" if val_acc is not None else ""))
    return model, history


@torch.inference_mode()
def _accuracy(model, pts, lab, batch_size, device):
    model.eval()
    n = pts.shape[0]
    corr = 0
    for s in range(0, n, batch_size):
        x = pts[s:s + batch_size].to(device)
        y = lab[s:s + batch_size].to(device)
        pred = model(x).argmax(dim=1)
        corr += int((pred == y).sum())
    return corr / n


@torch.inference_mode()
def predict(tensor_pts: torch.Tensor, model: nn.Module) -> np.ndarray:
    """Return one-hot probabilities ``(B, n_classes)`` for a ``(B,3,N)`` batch.

    Moves the batch to the model's device automatically, so callers may pass a
    CPU tensor regardless of where the model lives (CUDA or CPU).
    """
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        logits = model(tensor_pts.to(dev))
    return F.softmax(logits, dim=1).cpu().numpy()


# ---------------------------------------------------------------------------
# Production inference API (drop-in for step3_classify.classify_cloud)
# ---------------------------------------------------------------------------

def default_model_path() -> Path:
    """Repo-local default checkpoint (``models/kjacket_vfs.pt``)."""
    return Path(__file__).resolve().parents[2] / "models" / "kjacket_vfs.pt"


def load_ml_model(path: str | Path | None = None) -> tuple[PointNetClassifier, dict]:
    """Load the trained PointNet classifier -> ``(model, checkpoint)``.

    The checkpoint is a dict with ``model_state_dict``, ``classes``,
    ``n_points`` and ``mean_acc`` keys (see ``scripts/train/learned_classifier.py``).
    ``None`` path resolves to the repo-default checkpoint.
    """
    p = Path(path) if path else default_model_path()
    import os
    if not p.is_absolute():
        p = Path(os.getcwd()) / p
    if not p.exists():
        raise FileNotFoundError(
            f"ML classifier checkpoint not found: {p} "
            "(train first with scripts/train/learned_classifier.py)"
        )
    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    if sd is None:
        raise KeyError(
            "checkpoint has no state_dict; re-train with scripts/train/learned_classifier.py"
        )
    model = PointNetClassifier(n_classes=len(CLASSES))
    model.load_state_dict(sd)
    model.eval()
    return model, ckpt


def classify_cloud_ml(
    points: np.ndarray,
    model=None,
    model_path: str | Path | None = None,
    device: str | None = None,
    n_points: int = DEFAULT_N_POINTS,
    sample_seed: int = SAMPLE_SEED,
    hint: str = "unknown",
) -> tuple[ClassificationResult, np.ndarray]:
    """Learned classifier — drop-in for ``step3_classify.classify_cloud``.

    Runs the exact training-time preprocessing (units-normalise -> PCA/axis
    alignment via ``choose_axis`` -> unit-scale -> fixed-point sample) so the
    model sees data in its training distribution, and returns

      ``(result, aligned_mm_points)``

    where ``aligned_mm_points`` is the canonical Z-aligned, centroid-centred
    cloud in **millimetres** (safe downstream input for the profile step, same
    contract as ``classify_cloud``). ``result`` carries the per-class softmax
    probabilities in ``detail["probabilities"]`` and marks
    ``method="ml-pointnet"``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 4:
        raise ValueError("too few points for classification")

    mm = normalize_units(pts)
    eigvals, eigvecs = _pca_eigensystem(mm)
    axis, axis_source, _axis_conf, detail = choose_axis(mm, eigvals, eigvecs)
    rotation = _rotate_to_z(axis)
    aligned = align_to_z(mm, rotation)

    # geometric measurements in mm (same estimators as classify_cloud)
    hi = aligned.max(axis=0)
    z_t, z_h = np.percentile(aligned[:, 2], [0.5, 99.5])
    length = float(z_h - z_t)
    diam = float(np.median(2.0 * np.hypot(aligned[:, 0], aligned[:, 1])))
    if diam <= 0:
        diam = float(np.median(hi[:2] - aligned.min(axis=0)[:2]))

    if model is None:
        model, ckpt = load_ml_model(model_path)
        n_points = int(ckpt.get("n_points", n_points))
    if device is not None:
        model = model.to(device)

    feat = _normalise_scale(aligned)
    sampled = sample_fixed_points(feat, n_points, seed=sample_seed)
    batch = torch.from_numpy(sampled.T[None].astype(np.float32)).contiguous()
    probs = predict(batch, model)[0]  # (n_classes,)
    prob = dict(zip(CLASSES, (float(p) for p in probs)))
    label = int(np.argmax(probs))
    family = CLASSES[label]

    detail.update({
        "hint": (hint or "unknown").lower(),
        "probabilities": prob,
        "n_points_used": len(sampled),
    })
    result = ClassificationResult(
        part_family=family,
        confidence=round(float(probs[label]), 4),
        axis=[round(float(x), 6) for x in axis],
        axis_source=axis_source,
        pipe_diameter_mm=round(diam, 4),
        pipe_length_mm=round(length, 4),
        method="ml-pointnet",
        detail=detail,
    )
    return result, aligned
