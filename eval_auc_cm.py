# eval_auc_cm.py
# Compute ROC-AUC + confusion matrix (and best threshold) for your trained checkpoint
# Works with the same model definition you used (EfficientNetTemporal) and cached-face dataset.
#
# Install:
#   pip install scikit-learn pandas numpy opencv-python torch torchvision albumentations tqdm
#
# Example:
#   python eval_auc_cm.py --val_csv splits/val.csv --cache_dir cache_faces --ckpt checkpoints/best.pt \
#       --backbone efficientnet_b0 --frames 16 --batch_size 8 --workers 4 --val_clips 5
#
# Also try:
#   python eval_auc_cm.py --val_csv splits/val.csv --cache_dir cache_faces --ckpt checkpoints/best.pt \
#       --backbone efficientnet_b2 --frames 16 --batch_size 6 --val_clips 7

import os
import argparse
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision

import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, f1_score


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def sample_frame_indices(num_frames: int, k: int) -> List[int]:
    if num_frames <= 0:
        return []
    if k <= 1:
        return [num_frames // 2]
    if num_frames < k:
        idxs = list(range(num_frames))
        while len(idxs) < k:
            idxs.append(idxs[-1])
        return idxs[:k]
    return [int(round(i)) for i in np.linspace(0, num_frames - 1, k)]


def build_val_augs(img_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


class FaceCacheDataset(Dataset):
    """
    Each item is one video -> loads cached crops from cache_dir/<video_id>/*.jpg
    and samples T frames per item.

    For multi-clip evaluation, set random_sampling=True so each pass samples new frames.
    """
    def __init__(
        self,
        csv_path: str,
        cache_dir: str,
        frames: int,
        img_size: int,
        random_sampling: bool = False
    ):
        self.df = pd.read_csv(csv_path).copy()
        self.cache_dir = cache_dir
        self.frames = frames
        self.img_size = img_size
        self.random_sampling = random_sampling

        self.df["y"] = (self.df["label"].astype(str).str.upper() == "FAKE").astype(int)
        self.augs = build_val_augs(img_size)

        self.video_ids: List[str] = []
        self.labels: List[int] = []

        for _, row in self.df.iterrows():
            vp = row["video_path"]
            vid = os.path.splitext(os.path.basename(vp))[0]
            folder = os.path.join(cache_dir, vid)
            if os.path.isdir(folder):
                self.video_ids.append(vid)
                self.labels.append(int(row["y"]))

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx: int):
        vid = self.video_ids[idx]
        y = self.labels[idx]

        folder = os.path.join(self.cache_dir, vid)
        frames_list = sorted([f for f in os.listdir(folder) if f.lower().endswith(".jpg")])

        if len(frames_list) == 0:
            x = torch.zeros((self.frames, 3, self.img_size, self.img_size), dtype=torch.float32)
            return x, torch.tensor(y, dtype=torch.float32)

        if self.random_sampling:
            chosen = np.random.choice(frames_list, size=self.frames, replace=(len(frames_list) < self.frames))
        else:
            idxs = sample_frame_indices(len(frames_list), self.frames)
            chosen = [frames_list[i] for i in idxs]

        tensors = []
        for fn in chosen:
            path = os.path.join(folder, fn)
            img = cv2.imread(path)
            if img is None:
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = self.augs(image=img)["image"]  # normalized tensor
            tensors.append(t)

        x = torch.stack(tensors, dim=0)  # [T, C, H, W]
        return x, torch.tensor(y, dtype=torch.float32)


class EfficientNetTemporal(nn.Module):
    """
    Same architecture as your training file:
    EfficientNet features per frame -> Transformer -> mean pool -> 1 logit.
    """
    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = False,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()

        name = backbone_name.lower().strip()
        if name == "efficientnet_b0":
            weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            model = torchvision.models.efficientnet_b0(weights=weights)
            feat_dim = model.classifier[1].in_features
        elif name == "efficientnet_b1":
            weights = torchvision.models.EfficientNet_B1_Weights.DEFAULT if pretrained else None
            model = torchvision.models.efficientnet_b1(weights=weights)
            feat_dim = model.classifier[1].in_features
        elif name == "efficientnet_b2":
            weights = torchvision.models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
            model = torchvision.models.efficientnet_b2(weights=weights)
            feat_dim = model.classifier[1].in_features
        else:
            raise ValueError("Unsupported backbone_name. Use efficientnet_b0/b1/b2.")

        model.classifier = nn.Identity()
        self.encoder = model

        enc_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim,
            nhead=transformer_heads,
            dim_feedforward=feat_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=transformer_layers)

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.encoder(x)          # [B*T, D]
        feats = feats.view(B, T, -1)     # [B, T, D]
        feats = self.temporal(feats)
        pooled = feats.mean(dim=1)
        return self.head(pooled).squeeze(1)  # [B]


def load_checkpoint(path: str, model: nn.Module, device: torch.device):
    ckpt = torch.load(path, map_location=str(device))
    model.load_state_dict(ckpt["model_state"])
    return ckpt


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    val_clips: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      y_true: shape [N]
      y_prob: shape [N] predicted probability of FAKE
    If val_clips > 1, averages logits across multiple passes with random sampling enabled in dataset.
    """
    model.eval()

    if val_clips <= 1:
        all_probs = []
        all_y = []
        for x, y in tqdm(loader, desc="Predict"):
            x = x.to(device, non_blocking=True)
            logits = model(x)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_y.append(y.numpy())
        y_prob = np.concatenate(all_probs, axis=0)
        y_true = np.concatenate(all_y, axis=0)
        return y_true.astype(np.int64), y_prob.astype(np.float32)

    # multi-clip: average logits across passes
    all_logits_passes = []
    y_true = None

    for c in range(val_clips):
        logits_list = []
        y_list = []
        for x, y in tqdm(loader, desc=f"Predict clip {c+1}/{val_clips}"):
            x = x.to(device, non_blocking=True)
            logits = model(x).detach().cpu()
            logits_list.append(logits)
            if y_true is None:
                y_list.append(y)
        all_logits_passes.append(torch.cat(logits_list, dim=0))
        if y_true is None:
            y_true = torch.cat(y_list, dim=0)

    avg_logits = torch.stack(all_logits_passes, dim=0).mean(dim=0)
    y_prob = torch.sigmoid(avg_logits).numpy()
    return y_true.numpy().astype(np.int64), y_prob.astype(np.float32)


def best_threshold_by_f1(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """
    Finds threshold in [0,1] that maximizes F1.
    Returns: (best_thr, best_f1)
    """
    thresholds = np.linspace(0.0, 1.0, 1001)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(np.int64)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, float(best_f1)


def main():
    ap = argparse.ArgumentParser("Evaluate ROC-AUC + Confusion Matrix for trained deepfake model")
    ap.add_argument("--val_csv", type=str, required=True)
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)

    ap.add_argument("--backbone", type=str, default="efficientnet_b0")
    ap.add_argument("--tf_layers", type=int, default=2)
    ap.add_argument("--tf_heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)

    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)

    ap.add_argument("--val_clips", type=int, default=1, help="Average over N random clips (set >1 for stability)")
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()

    # seeds (for repeatability of random sampling)
    random_seed = args.seed
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # if multi-clip, enable random sampling in dataset so each pass changes frames
    ds = FaceCacheDataset(
        csv_path=args.val_csv,
        cache_dir=args.cache_dir,
        frames=args.frames,
        img_size=args.img_size,
        random_sampling=(args.val_clips > 1)
    )
    if len(ds) == 0:
        print("ERROR: Dataset has 0 samples. Check cache_dir and naming.")
        return

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True
    )

    model = EfficientNetTemporal(
        backbone_name=args.backbone,
        pretrained=False,
        transformer_layers=args.tf_layers,
        transformer_heads=args.tf_heads,
        dropout=args.dropout
    ).to(device)

    load_checkpoint(args.ckpt, model, device=device)
    print("Loaded checkpoint:", args.ckpt)

    y_true, y_prob = predict_probs(model, loader, device, val_clips=args.val_clips)
    print("N samples:", len(y_true))
    print("Label balance (0=REAL,1=FAKE):", np.bincount(y_true))

    # ROC-AUC
    try:
        auc = roc_auc_score(y_true, y_prob)
        print(f"ROC-AUC: {auc:.4f}")
    except Exception as e:
        print("ROC-AUC failed:", repr(e))

    # default threshold
    y_pred_05 = (y_prob >= 0.5).astype(np.int64)
    cm05 = confusion_matrix(y_true, y_pred_05, labels=[0, 1])
    print("\nConfusion matrix @ thr=0.50  (rows=true, cols=pred) labels [REAL(0), FAKE(1)]:")
    print(cm05)
    print("\nClassification report @ thr=0.50:")
    print(classification_report(y_true, y_pred_05, target_names=["REAL", "FAKE"], digits=4, zero_division=0))

    # best threshold by F1
    best_thr, best_f1 = best_threshold_by_f1(y_true, y_prob)
    y_pred_best = (y_prob >= best_thr).astype(np.int64)
    cm_best = confusion_matrix(y_true, y_pred_best, labels=[0, 1])
    acc_best = (y_pred_best == y_true).mean()
    print(f"\nBest threshold by F1: {best_thr:.3f}  best_F1={best_f1:.4f}  acc@best={acc_best:.4f}")
    print("Confusion matrix @ best_thr (rows=true, cols=pred):")
    print(cm_best)
    print("\nClassification report @ best_thr:")
    print(classification_report(y_true, y_pred_best, target_names=["REAL", "FAKE"], digits=4, zero_division=0))

    # quick sanity: average predicted probability
    print(f"\nAvg predicted P(FAKE): {float(np.mean(y_prob)):.4f}")
    print(f"Min/Max P(FAKE): {float(np.min(y_prob)):.4f} / {float(np.max(y_prob)):.4f}")


if __name__ == "__main__":
    main()