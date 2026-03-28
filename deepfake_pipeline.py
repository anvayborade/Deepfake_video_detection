"""
deepfake_pipeline.py  (RGB+FFT + EfficientNet/ConvNeXt + Attention + Ensemble Eval)

Dataset expected:
  data_root/
    real/  *.mp4
    fake/  *.mp4

Implemented:
- InsightFace caching (better faces for small/wide shots)
- Cache folder naming ALWAYS includes label: REAL_<base>, FAKE_<base>
- RGB + FFT dual-stream models:
    * EfficientNet (b0/b1/b2) RGB backbone + small FFT CNN encoder
    * ConvNeXt-Tiny RGB backbone + same FFT CNN encoder
- Temporal Transformer + Attention pooling
- AdamW + CosineAnnealingLR
- Multi-clip validation averaging
- Ensemble validation: averages logits from 2 checkpoints

Fixes added (NEW):
- GATED FUSION: FFT cannot overpower RGB early (fixes collapse, AUC < 0.5)
- --fft_gate_init: initial gate bias (more negative => less FFT at start)
- --fft_warmup_epochs: optionally freeze FFT branch early epochs
- validate prints mean prob and % predicted fake to debug collapse fast

(ADDED NOW - ONLY 2 CHANGES):
1) validate can PICK BEST THRESHOLD on val (by best F1 over thresholds)
2) CLI flag: --report_best_thr to print best threshold + confusion matrix + report

Install:
  pip install numpy pandas scikit-learn tqdm opencv-python pillow albumentations torch torchvision

InsightFace (recommended):
  pip install insightface
  pip install onnxruntime-gpu   (recommended)
  # or: pip install onnxruntime  (CPU)
"""

import os
import shutil
import random
import argparse
import math
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

import cv2
from PIL import Image

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, f1_score  # <-- ADDED

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchvision
import albumentations as A
from albumentations.pytorch import ToTensorV2


# -------------------------
# Utilities
# -------------------------

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def torch_env_info() -> Dict[str, str]:
    info = {
        "torch_version": str(torch.__version__),
        "cuda_available": str(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        info["vram_gb"] = f"{vram_gb:.2f}"
    return info


def open_video_capture(video_path: str) -> Optional[cv2.VideoCapture]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    return cap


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


def read_frame_at(cap: cv2.VideoCapture, frame_idx: int) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame


def center_square_crop(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return img[y0:y0 + side, x0:x0 + side]


def make_cache_video_id(video_path: str, label: str) -> str:
    base = os.path.splitext(os.path.basename(video_path))[0]
    lab = str(label).upper()
    return f"{lab}_{base}"


# -------------------------
# FFT feature image
# -------------------------

def compute_fft_magnitude_uint8(rgb_uint8: np.ndarray) -> np.ndarray:
    """
    Compute a frequency-domain magnitude image from RGB uint8.
    Output: uint8 HxW (grayscale magnitude image).
    """
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = np.log1p(np.abs(fshift))

    # per-image normalize to 0..255
    mag -= mag.min()
    denom = (mag.max() - mag.min()) + 1e-8
    mag = (mag / denom * 255.0).astype(np.uint8)
    return mag


# -------------------------
# InsightFace detector (for caching)
# -------------------------

class InsightFaceDetector:
    """
    Face detection via InsightFace FaceAnalysis.
    Requires insightface + onnxruntime backend.
    """
    def __init__(self, det_size: int = 640, providers: Optional[List[str]] = None):
        self.available = False
        self.app = None

        try:
            from insightface.app import FaceAnalysis  # type: ignore

            if providers is None:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

            self.app = FaceAnalysis(name="buffalo_l", providers=providers)
            self.app.prepare(ctx_id=0, det_size=(det_size, det_size))
            self.available = True

            print("[InsightFace] Initialized OK")
            print("[InsightFace] Providers:", providers)
            print("[InsightFace] det_size:", det_size)
        except Exception as e:
            print("[InsightFace] init failed:", repr(e))
            self.available = False
            self.app = None

    def detect_faces(self, img_rgb: np.ndarray):
        if not self.available or self.app is None:
            return []
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        return self.app.get(img_bgr)

    def pick_best_face_bbox(self, img_rgb: np.ndarray, prefer: str = "largest") -> Optional[Tuple[int, int, int, int]]:
        faces = self.detect_faces(img_rgb)
        if not faces:
            return None

        h, w = img_rgb.shape[:2]
        best = None
        best_score = -1e18

        for f in faces:
            b = getattr(f, "bbox", None)
            if b is None:
                continue
            x1, y1, x2, y2 = [int(v) for v in b]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            bw = max(0, x2 - x1)
            bh = max(0, y2 - y1)
            if bw < 10 or bh < 10:
                continue

            if prefer == "center":
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                dx = (cx - w / 2.0) / max(1.0, w)
                dy = (cy - h / 2.0) / max(1.0, h)
                dist = math.sqrt(dx * dx + dy * dy)
                score = -dist
            else:
                score = float(bw * bh)

            if score > best_score:
                best_score = score
                best = (x1, y1, x2, y2)

        return best

    def crop_face(
        self,
        img_rgb: np.ndarray,
        pad: float = 0.35,
        prefer: str = "largest",
        min_area_ratio: float = 0.02,
    ) -> np.ndarray:
        bbox = self.pick_best_face_bbox(img_rgb, prefer=prefer)
        if bbox is None:
            return center_square_crop(img_rgb)

        h, w = img_rgb.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1

        face_area = bw * bh
        frame_area = max(1, w * h)
        if (face_area / frame_area) < min_area_ratio:
            return center_square_crop(img_rgb)

        px = int(bw * pad)
        py = int(bh * pad)
        x1 = max(0, x1 - px)
        y1 = max(0, y1 - py)
        x2 = min(w, x2 + px)
        y2 = min(h, y2 + py)

        crop = img_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return center_square_crop(img_rgb)
        return crop


# -------------------------
# Step 0: Env check
# -------------------------

def step_env_check(args) -> None:
    print("\n=== ENV CHECK ===")
    print("FFmpeg found:", has_ffmpeg())
    info = torch_env_info()
    for k, v in info.items():
        print(f"{k}: {v}")
    print("OpenCV:", cv2.__version__)
    print("Torchvision:", torchvision.__version__)
    print("=== DONE ===\n")


# -------------------------
# Step 1: Build index
# -------------------------

def step_build_index_folders(args) -> None:
    data_root = args.data_root
    out_csv = args.index_csv

    real_dir = os.path.join(data_root, "real")
    fake_dir = os.path.join(data_root, "fake")

    print("\n=== BUILD INDEX (FOLDERS) ===")
    print("Data root:", os.path.abspath(data_root))

    if not os.path.isdir(real_dir) or not os.path.isdir(fake_dir):
        print("ERROR: Expected folders 'real' and 'fake' inside:", data_root)
        return

    rows = []
    for label_name, folder in [("REAL", real_dir), ("FAKE", fake_dir)]:
        for fn in os.listdir(folder):
            if fn.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                vp = os.path.join(folder, fn)
                base = os.path.splitext(fn)[0]
                group_id = f"{label_name}_{base}"
                rows.append({
                    "video_path": vp,
                    "filename": fn,
                    "label": label_name,
                    "group_id": group_id,
                })

    df = pd.DataFrame(rows)
    if df.empty:
        print("No videos found.")
        return

    df.to_csv(out_csv, index=False)
    print(f"Wrote {len(df)} rows to {out_csv}")
    print("=== DONE ===\n")


# -------------------------
# Step 2: Clean index
# -------------------------

def step_clean_index(args) -> None:
    in_csv = args.index_csv
    out_csv = args.clean_csv
    min_frames = args.min_frames
    sample_k = args.sample_k

    print("\n=== CLEAN INDEX ===")
    df = pd.read_csv(in_csv)
    if df.empty:
        print("Index CSV is empty.")
        return

    keep_rows = []
    bad = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Checking videos"):
        vp = row["video_path"]
        cap = open_video_capture(vp)
        if cap is None:
            bad += 1
            continue

        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n < min_frames:
            cap.release()
            bad += 1
            continue

        idxs = sample_frame_indices(n, sample_k)
        ok_frames = 0
        for fi in idxs:
            fr = read_frame_at(cap, fi)
            if fr is not None and fr.size > 0:
                ok_frames += 1
        cap.release()

        if ok_frames >= max(1, sample_k // 2):
            keep_rows.append(row.to_dict())
        else:
            bad += 1

    out = pd.DataFrame(keep_rows)
    out.to_csv(out_csv, index=False)
    print(f"Kept {len(out)} / {len(df)} videos. Dropped {bad}.")
    print(f"Wrote cleaned CSV to: {out_csv}")
    print("=== DONE ===\n")


# -------------------------
# Step 3: Split
# -------------------------

def step_split(args) -> None:
    in_csv = args.index_csv
    splits_dir = args.splits_dir
    val_ratio = args.val_ratio
    test_ratio = args.test_ratio
    seed = args.seed

    print("\n=== SPLIT DATASET ===")
    ensure_dir(splits_dir)

    df = pd.read_csv(in_csv)
    if df.empty:
        print("Index CSV is empty.")
        return

    df["y"] = (df["label"].astype(str).str.upper() == "FAKE").astype(int)
    groups = df["group_id"].astype(str).values

    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    trainval_idx, test_idx = next(gss1.split(df, df["y"].values, groups=groups))
    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    val_size_rel = val_ratio / (1.0 - test_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size_rel, random_state=seed)
    groups_tv = df_trainval["group_id"].astype(str).values
    train_idx, val_idx = next(gss2.split(df_trainval, df_trainval["y"].values, groups=groups_tv))
    df_train = df_trainval.iloc[train_idx].reset_index(drop=True)
    df_val = df_trainval.iloc[val_idx].reset_index(drop=True)

    train_csv = os.path.join(splits_dir, "train.csv")
    val_csv = os.path.join(splits_dir, "val.csv")
    test_csv = os.path.join(splits_dir, "test.csv")

    df_train.to_csv(train_csv, index=False)
    df_val.to_csv(val_csv, index=False)
    df_test.to_csv(test_csv, index=False)

    print(f"Train: {len(df_train)}  Val: {len(df_val)}  Test: {len(df_test)}")
    print("Saved:", train_csv, val_csv, test_csv)
    print("=== DONE ===\n")


# -------------------------
# Step 4: Cache faces (InsightFace)
# -------------------------

def cache_video_faces(
    video_path: str,
    label: str,
    out_dir: str,
    frames_per_video: int,
    img_size: int,
    detector: InsightFaceDetector,
    face_pad: float,
    prefer: str,
    min_area_ratio: float,
) -> int:
    cap = open_video_capture(video_path)
    if cap is None:
        return 0

    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n <= 0:
        cap.release()
        return 0

    idxs = sample_frame_indices(n, frames_per_video)
    saved = 0

    for j, fi in enumerate(idxs):
        fr = read_frame_at(cap, fi)
        if fr is None:
            continue

        if detector.available:
            crop = detector.crop_face(fr, pad=face_pad, prefer=prefer, min_area_ratio=min_area_ratio)
        else:
            crop = center_square_crop(fr)

        crop_pil = Image.fromarray(crop)
        crop_pil = crop_pil.resize((img_size, img_size), resample=Image.BILINEAR)
        fp = os.path.join(out_dir, f"{j:03d}.jpg")
        crop_pil.save(fp, quality=95)
        saved += 1

    cap.release()
    return saved


def step_cache_faces(args) -> None:
    split_csv = args.split_csv
    cache_dir = args.cache_dir

    print("\n=== CACHE FACES (InsightFace) ===")
    ensure_dir(cache_dir)

    df = pd.read_csv(split_csv)
    if df.empty:
        print("Split CSV empty:", split_csv)
        return

    detector = InsightFaceDetector(det_size=args.det_size)
    print("InsightFace available:", detector.available)

    kept = 0
    dropped = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Caching videos"):
        video_path = row["video_path"]
        label = row["label"]

        video_id = make_cache_video_id(video_path, label)
        out_dir = os.path.join(cache_dir, video_id)

        if os.path.exists(out_dir) and not args.overwrite:
            kept += 1
            continue

        ensure_dir(out_dir)

        saved = cache_video_faces(
            video_path=video_path,
            label=label,
            out_dir=out_dir,
            frames_per_video=args.frames_per_video,
            img_size=args.img_size,
            detector=detector,
            face_pad=args.face_pad,
            prefer=args.prefer_face,
            min_area_ratio=args.min_area_ratio,
        )

        if saved < args.min_saved:
            shutil.rmtree(out_dir, ignore_errors=True)
            dropped += 1
        else:
            kept += 1

    print(f"Cached OK: {kept}  Dropped: {dropped}")
    print("=== DONE ===\n")


# -------------------------
# Augmentations & normalization
# -------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

FFT_MEAN = (0.5,)
FFT_STD = (0.5,)


def build_train_pre(img_size: int) -> A.Compose:
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.02, scale_limit=0.1, rotate_limit=10, p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.ImageCompression(quality_lower=50, quality_upper=95, p=0.3),
        A.CoarseDropout(max_holes=4, max_height=32, max_width=32, p=0.2),
        A.Resize(img_size, img_size),
    ])


def build_val_pre(img_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
    ])


def build_rgb_post() -> A.Compose:
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def build_fft_post() -> A.Compose:
    return A.Compose([
        A.Normalize(mean=FFT_MEAN, std=FFT_STD),
        ToTensorV2(),
    ])


# -------------------------
# Dataset returns RGB + FFT
# -------------------------

class FaceCacheRGBFFTDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        cache_dir: str,
        frames: int,
        img_size: int,
        train: bool = True,
        random_sampling: bool = False
    ):
        self.df = pd.read_csv(csv_path).copy()
        self.cache_dir = cache_dir
        self.frames = frames
        self.img_size = img_size
        self.train = train
        self.random_sampling = random_sampling

        self.df["y"] = (self.df["label"].astype(str).str.upper() == "FAKE").astype(int)

        self.pre = build_train_pre(img_size) if train else build_val_pre(img_size)
        self.rgb_post = build_rgb_post()
        self.fft_post = build_fft_post()

        self.video_ids: List[str] = []
        self.labels: List[int] = []

        for _, row in self.df.iterrows():
            vp = row["video_path"]
            label = row["label"]
            vid = make_cache_video_id(vp, label)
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
            x_rgb = torch.zeros((self.frames, 3, self.img_size, self.img_size), dtype=torch.float32)
            x_fft = torch.zeros((self.frames, 1, self.img_size, self.img_size), dtype=torch.float32)
            return x_rgb, x_fft, torch.tensor(y, dtype=torch.float32)

        do_random = self.train or self.random_sampling
        if do_random:
            chosen = np.random.choice(frames_list, size=self.frames, replace=(len(frames_list) < self.frames))
        else:
            idxs = sample_frame_indices(len(frames_list), self.frames)
            chosen = [frames_list[i] for i in idxs]

        rgb_tensors = []
        fft_tensors = []

        for fn in chosen:
            path = os.path.join(folder, fn)
            img = cv2.imread(path)
            if img is None:
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            img_aug = self.pre(image=img)["image"]  # uint8 HWC

            fft_u8 = compute_fft_magnitude_uint8(img_aug)  # HxW
            fft_u8 = fft_u8[..., None]  # HxWx1

            rgb_t = self.rgb_post(image=img_aug)["image"]      # 3xHxW float
            fft_t = self.fft_post(image=fft_u8)["image"]       # 1xHxW float

            rgb_tensors.append(rgb_t)
            fft_tensors.append(fft_t)

        x_rgb = torch.stack(rgb_tensors, dim=0)
        x_fft = torch.stack(fft_tensors, dim=0)
        return x_rgb, x_fft, torch.tensor(y, dtype=torch.float32)


# -------------------------
# Models: RGB backbone + FFT CNN -> fuse -> transformer -> attention pool
# -------------------------

class FFTEncoderSmall(nn.Module):
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        h = h.flatten(1)
        return self.fc(h)


class RGBFFTTemporalAttn(nn.Module):
    """
    GATED FUSION version:
      z = z_rgb + gate(z_rgb)*z_fft
    gate starts small using --fft_gate_init (default -2.5 => ~0.075)
    """
    def __init__(
        self,
        rgb_backbone: nn.Module,
        rgb_feat_dim: int,
        d_model: int = 768,
        fft_dim: int = 256,
        transformer_layers: int = 2,
        transformer_heads: int = 8,
        dropout: float = 0.3,
        fft_gate_init: float = -2.5,
    ):
        super().__init__()
        self.rgb = rgb_backbone
        self.fft = FFTEncoderSmall(out_dim=fft_dim)

        self.proj_rgb = nn.Linear(rgb_feat_dim, d_model)
        self.proj_fft = nn.Linear(fft_dim, d_model)

        # --- GATED FUSION ---
        self.fuse_gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )
        self.gate_bias = nn.Parameter(torch.tensor(float(fft_gate_init), dtype=torch.float32))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=transformer_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=transformer_layers)

        self.attn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_rgb: torch.Tensor, x_fft: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x_rgb.shape
        x_rgb = x_rgb.view(B * T, C, H, W)
        x_fft = x_fft.view(B * T, 1, H, W)

        # channels_last only works on 4D tensors (N,C,H,W)
        if x_rgb.is_cuda:
            x_rgb = x_rgb.contiguous(memory_format=torch.channels_last)

        rgb_feat = self.rgb(x_rgb)
        if rgb_feat.dim() == 4:
            rgb_feat = rgb_feat.flatten(1)

        fft_feat = self.fft(x_fft)

        z_rgb = self.proj_rgb(rgb_feat)   # [B*T, d_model]
        z_fft = self.proj_fft(fft_feat)   # [B*T, d_model]

        g = torch.sigmoid(self.fuse_gate(z_rgb).squeeze(-1) + self.gate_bias)  # [B*T]
        z = z_rgb + (g.unsqueeze(-1) * z_fft)

        z = z.view(B, T, -1)
        z = self.temporal(z)

        scores = self.attn(z).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        pooled = (z * weights.unsqueeze(-1)).sum(dim=1)

        logits = self.head(pooled).squeeze(1)
        return logits


class ConvNeXtFeatureExtractor(nn.Module):
    """
    Robust ConvNeXt feature extractor that works across torchvision versions.
    Returns a flat [B, C] embedding.
    """
    def __init__(self, convnext_model: nn.Module):
        super().__init__()
        self.features = convnext_model.features
        self.avgpool = convnext_model.avgpool
        self.norm = convnext_model.classifier[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = self.norm(x)
        x = torch.flatten(x, 1)
        return x


def build_rgb_backbone(model_name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    name = model_name.lower().strip()

    if name.startswith("efficientnet"):
        if name == "efficientnet_b0":
            weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            m = torchvision.models.efficientnet_b0(weights=weights)
            feat_dim = m.classifier[1].in_features
        elif name == "efficientnet_b1":
            weights = torchvision.models.EfficientNet_B1_Weights.DEFAULT if pretrained else None
            m = torchvision.models.efficientnet_b1(weights=weights)
            feat_dim = m.classifier[1].in_features
        elif name == "efficientnet_b2":
            weights = torchvision.models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
            m = torchvision.models.efficientnet_b2(weights=weights)
            feat_dim = m.classifier[1].in_features
        else:
            raise ValueError("Use efficientnet_b0/b1/b2")
        m.classifier = nn.Identity()
        return m, feat_dim

    if name == "convnext_tiny":
        weights = torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        m = torchvision.models.convnext_tiny(weights=weights)
        feat_dim = m.classifier[-1].in_features  # usually 768
        m = ConvNeXtFeatureExtractor(m)
        return m, feat_dim

    raise ValueError("Unsupported model_name. Use efficientnet_b0/b1/b2 or convnext_tiny.")


def build_model(args, pretrained: bool) -> nn.Module:
    rgb_backbone, rgb_dim = build_rgb_backbone(args.backbone, pretrained=pretrained)

    d_model = args.d_model
    heads = args.tf_heads
    if d_model % heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by tf_heads ({heads}).")

    model = RGBFFTTemporalAttn(
        rgb_backbone=rgb_backbone,
        rgb_feat_dim=rgb_dim,
        d_model=d_model,
        fft_dim=args.fft_dim,
        transformer_layers=args.tf_layers,
        transformer_heads=args.tf_heads,
        dropout=args.dropout,
        fft_gate_init=args.fft_gate_init,
    )
    return model


# -------------------------
# Eval / checkpoints
# -------------------------

def save_checkpoint(path: str, model: nn.Module, optimizer: optim.Optimizer, epoch: int, best_val: float) -> None:
    ensure_dir(os.path.dirname(path))
    torch.save({
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "epoch": epoch,
        "best_val": best_val,
    }, path)

def load_checkpoint(path: str, model: nn.Module, map_location: str = "cpu") -> dict:
    ckpt = torch.load(path, map_location=map_location)

    # Backward-compatible load (old checkpoints may not have gate params)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)

    if missing:
        print("[Checkpoint] Missing keys (ok for old ckpts):")
        for k in missing:
            print("  -", k)
    if unexpected:
        print("[Checkpoint] Unexpected keys (ok):")
        for k in unexpected:
            print("  -", k)

    return ckpt

@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device, val_clips: int = 1) -> float:
    model.eval()

    if val_clips <= 1:
        correct = 0
        total = 0
        for x_rgb, x_fft, y in loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x_rgb, x_fft)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct += (preds == y).sum().item()
            total += y.numel()
        return correct / max(1, total)

    all_logits = []
    all_y = None

    for _ in range(val_clips):
        logits_list = []
        y_list = []
        for x_rgb, x_fft, y in loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)
            logits = model(x_rgb, x_fft)
            logits_list.append(logits.detach().cpu())
            if all_y is None:
                y_list.append(y.detach().cpu())
        all_logits.append(torch.cat(logits_list, dim=0))
        if all_y is None:
            all_y = torch.cat(y_list, dim=0)

    avg_logits = torch.stack(all_logits, dim=0).mean(dim=0)
    probs = torch.sigmoid(avg_logits)
    preds = (probs >= 0.5).float()
    y_true = all_y.float()
    return (preds == y_true).float().mean().item()


@torch.no_grad()
def evaluate_auc(model: nn.Module, loader: DataLoader, device: torch.device, val_clips: int = 1) -> float:
    model.eval()

    if val_clips <= 1:
        probs_all = []
        y_all = []
        for x_rgb, x_fft, y in loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)
            logits = model(x_rgb, x_fft)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            probs_all.append(probs)
            y_all.append(y.numpy())
        y_true = np.concatenate(y_all).astype(np.int64)
        y_prob = np.concatenate(probs_all).astype(np.float32)
        return float(roc_auc_score(y_true, y_prob))

    all_logits = []
    all_y = None

    for _ in range(val_clips):
        logits_list = []
        y_list = []
        for x_rgb, x_fft, y in loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)
            logits = model(x_rgb, x_fft)
            logits_list.append(logits.detach().cpu())
            if all_y is None:
                y_list.append(y.detach().cpu())
        all_logits.append(torch.cat(logits_list, dim=0))
        if all_y is None:
            all_y = torch.cat(y_list, dim=0)

    avg_logits = torch.stack(all_logits, dim=0).mean(dim=0)
    y_prob = torch.sigmoid(avg_logits).numpy().astype(np.float32)
    y_true = all_y.numpy().astype(np.int64)
    return float(roc_auc_score(y_true, y_prob))


@torch.no_grad()
def ensemble_accuracy(
    model_a: nn.Module,
    model_b: nn.Module,
    loader: DataLoader,
    device: torch.device,
    val_clips: int = 1,
) -> float:
    model_a.eval()
    model_b.eval()

    if val_clips <= 1:
        correct = 0
        total = 0
        for x_rgb, x_fft, y in loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits_a = model_a(x_rgb, x_fft)
            logits_b = model_b(x_rgb, x_fft)

            logits = (logits_a + logits_b) / 2.0
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct += (preds == y).sum().item()
            total += y.numel()
        return correct / max(1, total)

    all_logits_a = []
    all_logits_b = []
    all_y = None

    for _ in range(val_clips):
        la = []
        lb = []
        y_list = []
        for x_rgb, x_fft, y in loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)

            la.append(model_a(x_rgb, x_fft).detach().cpu())
            lb.append(model_b(x_rgb, x_fft).detach().cpu())
            if all_y is None:
                y_list.append(y.detach().cpu())

        all_logits_a.append(torch.cat(la, dim=0))
        all_logits_b.append(torch.cat(lb, dim=0))
        if all_y is None:
            all_y = torch.cat(y_list, dim=0)

    avg_a = torch.stack(all_logits_a, dim=0).mean(dim=0)
    avg_b = torch.stack(all_logits_b, dim=0).mean(dim=0)

    logits = (avg_a + avg_b) / 2.0
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).float()
    y_true = all_y.float()
    return (preds == y_true).float().mean().item()


# -------------------------
# (ADDED) Best-threshold helper for validate
# -------------------------

@torch.no_grad()
def collect_avg_logits_and_labels(model: nn.Module, loader: DataLoader, device: torch.device, val_clips: int = 1):
    """
    Returns:
      y_true: np.int64 [N]
      avg_logits: np.float32 [N]   (averaged over val_clips if >1)
    """
    model.eval()

    if val_clips <= 1:
        logits_all = []
        y_all = []
        for x_rgb, x_fft, y in loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)
            logits = model(x_rgb, x_fft).detach().cpu()
            logits_all.append(logits)
            y_all.append(y.detach().cpu())
        avg_logits = torch.cat(logits_all, dim=0).numpy().astype(np.float32)
        y_true = torch.cat(y_all, dim=0).numpy().astype(np.int64)
        return y_true, avg_logits

    all_logits = []
    all_y = None

    for _ in range(val_clips):
        clip_logits = []
        y_list = []
        for x_rgb, x_fft, y in loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)
            clip_logits.append(model(x_rgb, x_fft).detach().cpu())
            if all_y is None:
                y_list.append(y.detach().cpu())
        all_logits.append(torch.cat(clip_logits, dim=0))
        if all_y is None:
            all_y = torch.cat(y_list, dim=0)

    avg_logits = torch.stack(all_logits, dim=0).mean(dim=0).numpy().astype(np.float32)
    y_true = all_y.numpy().astype(np.int64)
    return y_true, avg_logits


def pick_best_threshold_by_f1(y_true: np.ndarray, y_prob: np.ndarray, steps: int = 1001):
    """
    Scan thresholds from 0..1 and pick the one that maximizes F1.
    Returns: best_thr, best_f1
    """
    thrs = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    best_thr = 0.5
    best_f1 = -1.0

    for t in thrs:
        pred = (y_prob >= float(t)).astype(np.int64)
        f1 = f1_score(y_true, pred)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_thr = float(t)

    return best_thr, best_f1


# -------------------------
# Train / Validate commands
# -------------------------

def set_fft_trainable(model: nn.Module, trainable: bool) -> None:
    # freeze/unfreeze FFT encoder + FFT projection
    for p in model.fft.parameters():
        p.requires_grad = trainable
    for p in model.proj_fft.parameters():
        p.requires_grad = trainable


def step_train(args) -> None:
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n=== TRAIN ===")
    print("Device:", device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")  # PyTorch 2.x

    val_random = args.val_clips > 1

    train_ds = FaceCacheRGBFFTDataset(
        csv_path=args.train_csv,
        cache_dir=args.cache_dir,
        frames=args.frames,
        img_size=args.img_size,
        train=True,
        random_sampling=True
    )
    val_ds = FaceCacheRGBFFTDataset(
        csv_path=args.val_csv,
        cache_dir=args.cache_dir,
        frames=args.frames,
        img_size=args.img_size,
        train=False,
        random_sampling=val_random
    )

    print(f"Train samples (cached): {len(train_ds)}")
    print(f"Val samples (cached):   {len(val_ds)}")
    if len(train_ds) == 0 or len(val_ds) == 0:
        print("ERROR: dataset is empty. Did you run cache_faces for these splits?")
        return

    # (C) DataLoader speedups: persistent workers + prefetch (only valid if workers > 0)
    dl_extra = {}
    if args.workers > 0:
        dl_extra = {
            "persistent_workers": True,
            "prefetch_factor": 2,
        }

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        **dl_extra
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        **dl_extra
    )

    model = build_model(args, pretrained=(not args.no_pretrained)).to(device)

    # (B) channels_last speedup for CNN backbones
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    # ---- (Calibration fix) pos_weight for BCEWithLogitsLoss ----
    # If pos_weight > 1, FAKE(1) mistakes are penalized more -> helps when model predicts too many REALs
    if args.pos_weight and args.pos_weight > 0:
        pw = float(args.pos_weight)
        print(f"[Loss] Using manual pos_weight={pw:.4f}")
    else:
        # auto: neg/pos from train split
        pos = sum(train_ds.labels)                 # count of FAKE(1)
        neg = len(train_ds.labels) - pos           # count of REAL(0)
        if pos <= 0:
            pw = 1.0
            print("[Loss] WARNING: No positive samples found. Using pos_weight=1.0")
        else:
            pw = float(neg) / float(pos)
            print(f"[Loss] Auto pos_weight=neg/pos = {neg}/{pos} = {pw:.4f}")

    pos_weight_tensor = torch.tensor([pw], device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    #criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val = -1.0
    ensure_dir(args.ckpt_dir)
    best_path = os.path.join(args.ckpt_dir, "best.pt")
    last_path = os.path.join(args.ckpt_dir, "last.pt")

    for epoch in range(1, args.epochs + 1):
        # optional FFT warmup: freeze FFT branch for first N epochs
        if args.fft_warmup_epochs > 0:
            fft_trainable = epoch > args.fft_warmup_epochs
            set_fft_trainable(model, fft_trainable)
            if epoch == 1:
                print(f"[Warmup] FFT branch frozen for first {args.fft_warmup_epochs} epoch(s).")

        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x_rgb, x_fft, y in pbar:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(x_rgb, x_fft)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{running_loss / max(1, (pbar.n + 1)):.4f}")

        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        val_acc = evaluate_accuracy(model, val_loader, device, val_clips=args.val_clips)
        print(f"Epoch {epoch}: val_accuracy={val_acc:.4f}  lr={lr_now:.6f}  (val_clips={args.val_clips})")

        save_checkpoint(last_path, model, optimizer, epoch, best_val)
        if val_acc > best_val:
            best_val = val_acc
            save_checkpoint(best_path, model, optimizer, epoch, best_val)
            print(f"  New best! Saved to {best_path}")

    print("Training done.")
    print("Best val accuracy:", best_val)
    print("=== DONE ===\n")


def step_validate(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n=== VALIDATE ===")
    print("Device:", device)
    print("Checkpoint:", args.ckpt)

    val_random = args.val_clips > 1

    val_ds = FaceCacheRGBFFTDataset(
        csv_path=args.val_csv,
        cache_dir=args.cache_dir,
        frames=args.frames,
        img_size=args.img_size,
        train=False,
        random_sampling=val_random
    )
    if len(val_ds) == 0:
        print("ERROR: val dataset is empty.")
        return

    dl_extra = {}
    if args.workers > 0:
        dl_extra = {
            "persistent_workers": True,
            "prefetch_factor": 2,
        }

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        **dl_extra
    )

    model = build_model(args, pretrained=False).to(device)
    load_checkpoint(args.ckpt, model, map_location=str(device))

    # debug: show probability stats for single-clip
    with torch.no_grad():
        all_probs = []
        all_y = []
        for x_rgb, x_fft, y in val_loader:
            x_rgb = x_rgb.to(device, non_blocking=True)
            x_fft = x_fft.to(device, non_blocking=True)
            logits = model(x_rgb, x_fft)
            probs = torch.sigmoid(logits).detach().cpu()
            all_probs.append(probs)
            all_y.append(y.cpu())
        probs_cat = torch.cat(all_probs)
        y_cat = torch.cat(all_y).float()
        mean_p = probs_cat.mean().item()
        pct_fake = (probs_cat >= 0.5).float().mean().item() * 100.0
        print(f"[Debug] mean P(fake)={mean_p:.4f}, %pred_fake@0.5={pct_fake:.1f}%")

    acc = evaluate_accuracy(model, val_loader, device, val_clips=args.val_clips)
    print(f"Validation accuracy: {acc:.4f}  (val_clips={args.val_clips})")

    if args.report_auc:
        auc = evaluate_auc(model, val_loader, device, val_clips=args.val_clips)
        print(f"Validation ROC-AUC:   {auc:.4f}  (val_clips={args.val_clips})")

    # -------------------------
    # (ADDED) Best-threshold reporting (by F1)
    # -------------------------
    if args.report_best_thr:
        y_true, avg_logits = collect_avg_logits_and_labels(model, val_loader, device, val_clips=args.val_clips)
        y_prob = 1.0 / (1.0 + np.exp(-avg_logits))  # sigmoid in numpy

        best_thr, best_f1 = pick_best_threshold_by_f1(y_true, y_prob, steps=1001)
        pred_best = (y_prob >= best_thr).astype(np.int64)
        acc_best = float((pred_best == y_true).mean())

        cm = confusion_matrix(y_true, pred_best)
        print(f"[BestThr] thr={best_thr:.3f}  best_F1={best_f1:.4f}  acc@best_thr={acc_best:.4f}  (val_clips={args.val_clips})")
        print("[BestThr] Confusion matrix (rows=true, cols=pred):")
        print(cm)
        print("[BestThr] Classification report:")
        print(classification_report(y_true, pred_best, target_names=["REAL(0)", "FAKE(1)"], digits=4))

    print("=== DONE ===\n")


def step_ensemble_validate(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n=== ENSEMBLE VALIDATE ===")
    print("Device:", device)
    print("ckpt_a:", args.ckpt_a)
    print("ckpt_b:", args.ckpt_b)

    val_random = args.val_clips > 1

    val_ds = FaceCacheRGBFFTDataset(
        csv_path=args.val_csv,
        cache_dir=args.cache_dir,
        frames=args.frames,
        img_size=args.img_size,
        train=False,
        random_sampling=val_random
    )
    if len(val_ds) == 0:
        print("ERROR: val dataset is empty.")
        return

    dl_extra = {}
    if args.workers > 0:
        dl_extra = {
            "persistent_workers": True,
            "prefetch_factor": 2,
        }

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        **dl_extra
    )

    class Obj: pass

    a = Obj()
    a.backbone = args.backbone_a
    a.no_pretrained = True
    a.tf_layers = args.tf_layers
    a.tf_heads = args.tf_heads
    a.dropout = args.dropout
    a.d_model = args.d_model
    a.fft_dim = args.fft_dim
    a.fft_gate_init = args.fft_gate_init

    model_a = build_model(a, pretrained=False).to(device)
    load_checkpoint(args.ckpt_a, model_a, map_location=str(device))

    b = Obj()
    b.backbone = args.backbone_b
    b.no_pretrained = True
    b.tf_layers = args.tf_layers
    b.tf_heads = args.tf_heads
    b.dropout = args.dropout
    b.d_model = args.d_model
    b.fft_dim = args.fft_dim
    b.fft_gate_init = args.fft_gate_init

    model_b = build_model(b, pretrained=False).to(device)
    load_checkpoint(args.ckpt_b, model_b, map_location=str(device))

    acc = ensemble_accuracy(model_a, model_b, val_loader, device, val_clips=args.val_clips)
    print(f"Ensemble accuracy: {acc:.4f}  (val_clips={args.val_clips})")

    if args.report_auc:
        # Average logits for AUC:
        y_true = []
        y_prob = []

        if args.val_clips <= 1:
            for x_rgb, x_fft, y in tqdm(val_loader, desc="Ensemble AUC"):
                x_rgb = x_rgb.to(device, non_blocking=True)
                x_fft = x_fft.to(device, non_blocking=True)
                la = model_a(x_rgb, x_fft)
                lb = model_b(x_rgb, x_fft)
                logits = (la + lb) / 2.0
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                y_prob.append(probs)
                y_true.append(y.numpy())
            y_true = np.concatenate(y_true).astype(np.int64)
            y_prob = np.concatenate(y_prob).astype(np.float32)
            auc = float(roc_auc_score(y_true, y_prob))
        else:
            all_la = []
            all_lb = []
            all_y = None
            for _ in range(args.val_clips):
                la_list = []
                lb_list = []
                y_list = []
                for x_rgb, x_fft, y in val_loader:
                    x_rgb = x_rgb.to(device, non_blocking=True)
                    x_fft = x_fft.to(device, non_blocking=True)
                    la_list.append(model_a(x_rgb, x_fft).detach().cpu())
                    lb_list.append(model_b(x_rgb, x_fft).detach().cpu())
                    if all_y is None:
                        y_list.append(y.detach().cpu())
                all_la.append(torch.cat(la_list, dim=0))
                all_lb.append(torch.cat(lb_list, dim=0))
                if all_y is None:
                    all_y = torch.cat(y_list, dim=0)

            avg_la = torch.stack(all_la, dim=0).mean(dim=0)
            avg_lb = torch.stack(all_lb, dim=0).mean(dim=0)
            avg_logits = (avg_la + avg_lb) / 2.0
            y_prob = torch.sigmoid(avg_logits).numpy().astype(np.float32)
            y_true = all_y.numpy().astype(np.int64)
            auc = float(roc_auc_score(y_true, y_prob))

        print(f"Ensemble ROC-AUC:  {auc:.4f}  (val_clips={args.val_clips})")

    print("=== DONE ===\n")


#DEBUG
def step_debug_overfit_one_batch(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n=== DEBUG OVERFIT ONE BATCH ===")
    print("Device:", device)

    ds = FaceCacheRGBFFTDataset(
        csv_path=args.train_csv,
        cache_dir=args.cache_dir,
        frames=args.frames,
        img_size=args.img_size,
        train=True,
        random_sampling=True
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = build_model(args, pretrained=(not args.no_pretrained)).to(device)
    model.train()

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Get ONE batch
    x_rgb, x_fft, y = next(iter(loader))
    x_rgb = x_rgb.to(device)
    x_fft = x_fft.to(device)
    y = y.to(device)

    print("Batch y mean:", y.float().mean().item(), "shape:", tuple(y.shape))

    # Train on SAME batch for N steps
    for step in range(1, args.debug_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_rgb, x_fft)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            probs = torch.sigmoid(logits)
            pred_fake_pct = (probs >= 0.5).float().mean().item() * 100.0

        if step in [1, 2, 5, 10, 20, 50, args.debug_steps]:
            print(f"step {step:03d}: loss={loss.item():.4f}  meanP={probs.mean().item():.4f}  %pred_fake={pred_fake_pct:.1f}%")

    print("=== DONE ===\n")


# -------------------------
# CLI
# -------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Deepfake Detection Pipeline (RGB+FFT + Gated Fusion + Ensemble)")

    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("env_check")
    s.set_defaults(func=step_env_check)

    s = sub.add_parser("build_index_folders")
    s.add_argument("--data_root", type=str, required=True)
    s.add_argument("--index_csv", type=str, default="index.csv")
    s.set_defaults(func=step_build_index_folders)

    s = sub.add_parser("clean_index")
    s.add_argument("--index_csv", type=str, required=True)
    s.add_argument("--clean_csv", type=str, default="index_clean.csv")
    s.add_argument("--min_frames", type=int, default=64)
    s.add_argument("--sample_k", type=int, default=10)
    s.set_defaults(func=step_clean_index)

    s = sub.add_parser("split")
    s.add_argument("--index_csv", type=str, required=True)
    s.add_argument("--splits_dir", type=str, default="splits")
    s.add_argument("--val_ratio", type=float, default=0.1)
    s.add_argument("--test_ratio", type=float, default=0.1)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=step_split)

    s = sub.add_parser("cache_faces")
    s.add_argument("--split_csv", type=str, required=True)
    s.add_argument("--cache_dir", type=str, default="cache_faces")
    s.add_argument("--frames_per_video", type=int, default=48)
    s.add_argument("--img_size", type=int, default=224)
    s.add_argument("--min_saved", type=int, default=16)
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--det_size", type=int, default=640)
    s.add_argument("--prefer_face", type=str, default="largest", choices=["largest", "center"])
    s.add_argument("--face_pad", type=float, default=0.35)
    s.add_argument("--min_area_ratio", type=float, default=0.02)
    s.set_defaults(func=step_cache_faces)

    # train
    s = sub.add_parser("train")
    s.add_argument("--train_csv", type=str, required=True)
    s.add_argument("--val_csv", type=str, required=True)
    s.add_argument("--cache_dir", type=str, default="cache_faces")
    s.add_argument("--ckpt_dir", type=str, default="checkpoints")

    s.add_argument("--backbone", type=str, default="efficientnet_b2",
                   help="efficientnet_b0/b1/b2 or convnext_tiny")
    s.add_argument("--no_pretrained", action="store_true")

    s.add_argument("--tf_layers", type=int, default=2)
    s.add_argument("--tf_heads", type=int, default=8)
    s.add_argument("--dropout", type=float, default=0.35)

    s.add_argument("--d_model", type=int, default=768)
    s.add_argument("--fft_dim", type=int, default=256)

    # NEW
    s.add_argument("--fft_gate_init", type=float, default=-2.5,
                   help="Initial gate bias for FFT fusion (more negative => less FFT initially).")
    s.add_argument("--fft_warmup_epochs", type=int, default=1,
                   help="Freeze FFT encoder+proj for first N epochs (0 disables).")

    s.add_argument("--frames", type=int, default=16)
    s.add_argument("--img_size", type=int, default=224)
    s.add_argument("--batch_size", type=int, default=6)
    s.add_argument("--epochs", type=int, default=15)
    s.add_argument("--lr", type=float, default=2e-4)
    s.add_argument("--weight_decay", type=float, default=0.02)
    s.add_argument("--no_amp", action="store_true", help="Disable mixed precision (AMP).")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--val_clips", type=int, default=1)
    s.add_argument("--compile", action="store_true", help="Use torch.compile for speed (PyTorch 2.x).")
    s.add_argument("--pos_weight", type=float, default=0.0,
               help="BCE pos_weight for FAKE(1). 0 => auto (neg/pos from train split).")
    s.set_defaults(func=step_train)

    # validate
    s = sub.add_parser("validate")
    s.add_argument("--val_csv", type=str, required=True)
    s.add_argument("--cache_dir", type=str, default="cache_faces")
    s.add_argument("--ckpt", type=str, required=True)

    s.add_argument("--backbone", type=str, default="efficientnet_b2")
    s.add_argument("--tf_layers", type=int, default=2)
    s.add_argument("--tf_heads", type=int, default=8)
    s.add_argument("--dropout", type=float, default=0.35)
    s.add_argument("--d_model", type=int, default=768)
    s.add_argument("--fft_dim", type=int, default=256)
    s.add_argument("--fft_gate_init", type=float, default=-2.5)

    s.add_argument("--frames", type=int, default=16)
    s.add_argument("--img_size", type=int, default=224)
    s.add_argument("--batch_size", type=int, default=6)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--val_clips", type=int, default=9)
    s.add_argument("--report_auc", action="store_true")
    s.add_argument("--report_best_thr", action="store_true", help="Report best threshold by F1 on validation set.")  # <-- ADDED
    s.set_defaults(func=step_validate)

    # ensemble validate
    s = sub.add_parser("ensemble_validate")
    s.add_argument("--val_csv", type=str, required=True)
    s.add_argument("--cache_dir", type=str, default="cache_faces")

    s.add_argument("--ckpt_a", type=str, required=True)
    s.add_argument("--ckpt_b", type=str, required=True)
    s.add_argument("--backbone_a", type=str, default="efficientnet_b2")
    s.add_argument("--backbone_b", type=str, default="convnext_tiny")

    s.add_argument("--tf_layers", type=int, default=2)
    s.add_argument("--tf_heads", type=int, default=8)
    s.add_argument("--dropout", type=float, default=0.35)
    s.add_argument("--d_model", type=int, default=768)
    s.add_argument("--fft_dim", type=int, default=256)
    s.add_argument("--fft_gate_init", type=float, default=-2.5)

    s.add_argument("--frames", type=int, default=16)
    s.add_argument("--img_size", type=int, default=224)
    s.add_argument("--batch_size", type=int, default=6)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--val_clips", type=int, default=9)
    s.add_argument("--report_auc", action="store_true")
    s.set_defaults(func=step_ensemble_validate)

    s = sub.add_parser("debug_overfit_one_batch")
    s.add_argument("--train_csv", type=str, required=True)
    s.add_argument("--cache_dir", type=str, default="cache_faces")
    s.add_argument("--backbone", type=str, default="convnext_tiny")
    s.add_argument("--no_pretrained", action="store_true")
    s.add_argument("--tf_layers", type=int, default=2)
    s.add_argument("--tf_heads", type=int, default=8)
    s.add_argument("--dropout", type=float, default=0.35)
    s.add_argument("--d_model", type=int, default=768)
    s.add_argument("--fft_dim", type=int, default=256)
    s.add_argument("--frames", type=int, default=16)
    s.add_argument("--img_size", type=int, default=224)
    s.add_argument("--batch_size", type=int, default=4)
    s.add_argument("--lr", type=float, default=2e-4)
    s.add_argument("--weight_decay", type=float, default=0.02)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--debug_steps", type=int, default=50)
    s.add_argument("--fft_gate_init", type=float, default=-10.0)
    s.set_defaults(func=step_debug_overfit_one_batch)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()