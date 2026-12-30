"""Train an accurate, CPU-fast pothole classifier from real YOLO-annotated pothole data.

Uses OpenCV HOG + color/texture/edge statistics (zero TensorFlow DLL dependency) and a
regularized 2-layer NumPy MLP trained with Adam on:
  - Class 1 (Pothole): Exact annotated pothole bounding-box crops (+ horizontal flips)
  - Class 0 (Non-Pothole): Non-overlapping road/background crops + uniform/indoor negatives

Saves weights + feature standardization stats to `exact_pothole_model.npz`.
Does NOT modify or replace the original `sample.h5`.
"""

import glob
import os
import time

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset_exact", "dataset")
MODEL_OUT = os.path.join(BASE_DIR, "exact_pothole_model.npz")

PATCH_SIZE = 64
RNG = np.random.default_rng(42)

# Spatial gradient-orientation descriptor: 4x4 grid x 8 orientation bins = 128 features
_GRID = 4
_BINS = 8


def _compute_spatial_hog(gray: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)  # unsigned [0, pi)
    bin_idx = np.clip((ang / np.pi * _BINS).astype(np.int32), 0, _BINS - 1)
    cell_h = PATCH_SIZE // _GRID
    cell_w = PATCH_SIZE // _GRID
    feats = np.empty(_GRID * _GRID * _BINS, dtype=np.float32)
    k = 0
    for r in range(_GRID):
        r0, r1 = r * cell_h, (r + 1) * cell_h
        for c in range(_GRID):
            c0, c1 = c * cell_w, (c + 1) * cell_w
            hist = np.bincount(bin_idx[r0:r1, c0:c1].ravel(), weights=mag[r0:r1, c0:c1].ravel(), minlength=_BINS)
            norm = np.sqrt(float(np.dot(hist, hist)) + 1e-6)
            feats[k:k + _BINS] = hist / norm
            k += _BINS
    return feats


def extract_features(bgr_img: np.ndarray) -> np.ndarray:
    """Extract compact, illumination-robust shape + texture + color features from a BGR patch."""
    patch = cv2.resize(bgr_img, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

    # 1. Local contrast, gradients & Laplacian sharpness (potholes have high internal roughness vs smooth asphalt)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    hog_feat = _compute_spatial_hog(gray, gx, gy)

    # Center vs border contrast (pothole interior vs surrounding road)
    c = gray[16:48, 16:48].astype(np.float32)
    border_mask = np.ones((PATCH_SIZE, PATCH_SIZE), dtype=bool)
    border_mask[16:48, 16:48] = False
    b = gray[border_mask].astype(np.float32)

    stats = np.array([
        gray.mean() / 255.0,
        gray.std() / 128.0,
        float(np.percentile(gray, 10)) / 255.0,
        float(np.percentile(gray, 50)) / 255.0,
        float(np.percentile(gray, 90)) / 255.0,
        (c.mean() - b.mean()) / 128.0,
        (c.std() - b.std()) / 64.0,
        float(np.abs(lap).mean()) / 64.0,
        float(lap.std()) / 64.0,
        float(gmag.mean()) / 128.0,
        float(gmag.std()) / 128.0,
        hsv[:, :, 1].mean() / 255.0,
        hsv[:, :, 1].std() / 128.0,
        hsv[:, :, 2].mean() / 255.0,
        hsv[:, :, 2].std() / 128.0,
    ], dtype=np.float32)

    # 3. 16-bin normalized grayscale histogram + 8-bin saturation histogram
    g_hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).reshape(-1)
    g_hist = g_hist / max(float(g_hist.sum()), 1.0)
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).reshape(-1)
    s_hist = s_hist / max(float(s_hist.sum()), 1.0)

    return np.concatenate([hog_feat, stats, g_hist.astype(np.float32), s_hist.astype(np.float32)])


def load_yolo_boxes(txt_path: str, img_w: int, img_h: int) -> list[tuple[int, int, int, int]]:
    boxes = []
    if not os.path.isfile(txt_path):
        return boxes
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = int((cx - bw / 2.0) * img_w)
            y1 = int((cy - bh / 2.0) * img_h)
            x2 = int((cx + bw / 2.0) * img_w)
            y2 = int((cy + bh / 2.0) * img_h)
            boxes.append((max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)))
    return boxes


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def build_split(split: str, max_pos: int, max_neg_road: int, include_indoor_synth: bool = False):
    img_paths = sorted(glob.glob(os.path.join(DATASET_DIR, split, "*.jpg")))
    RNG.shuffle(img_paths)

    pos_feats = []
    neg_feats = []

    for ip in img_paths:
        if len(pos_feats) >= max_pos and len(neg_feats) >= max_neg_road:
            break
        tp = os.path.splitext(ip)[0] + ".txt"
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = load_yolo_boxes(tp, w, h)
        if not boxes:
            continue

        # Positive pothole crops (with 12% context margin around exact YOLO box)
        if len(pos_feats) < max_pos:
            for (x1, y1, x2, y2) in boxes:
                bw, bh = x2 - x1, y2 - y1
                if bw < 24 or bh < 24:
                    continue
                pad_x, pad_y = int(0.12 * bw), int(0.12 * bh)
                px1, py1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                px2, py2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
                crop = img[py1:py2, px1:px2]
                if crop.size == 0:
                    continue
                pos_feats.append(extract_features(crop))
                if split == "train" and len(pos_feats) < max_pos:
                    pos_feats.append(extract_features(cv2.flip(crop, 1)))
                if len(pos_feats) >= max_pos:
                    break

        # Negative non-pothole road/background crops (zero overlap with pothole boxes)
        if len(neg_feats) < max_neg_road:
            tries = 0
            got = 0
            while tries < 20 and got < 3 and len(neg_feats) < max_neg_road:
                tries += 1
                size = int(RNG.integers(max(48, int(min(h, w) * 0.16)), max(56, int(min(h, w) * 0.42))))
                if size >= min(h, w):
                    continue
                nx1 = int(RNG.integers(0, w - size))
                ny1 = int(RNG.integers(0, h - size))
                cand = (nx1, ny1, nx1 + size, ny1 + size)
                if all(iou(cand, b) == 0.0 for b in boxes):
                    neg_feats.append(extract_features(img[ny1:ny1 + size, nx1:nx1 + size]))
                    got += 1

    # Add synthetic indoor/non-road negatives (plain walls, dark rooms, gradients, skin-tone patches)
    if include_indoor_synth:
        n_synth = 450 if split == "train" else 120
        for i in range(n_synth):
            kind = i % 4
            if kind == 0:
                # Uniform bright/gray/dark walls & blank screens
                val = int(RNG.integers(10, 245))
                s = np.full((PATCH_SIZE, PATCH_SIZE, 3), val, dtype=np.uint8)
                noise = RNG.integers(-8, 9, size=s.shape, dtype=np.int16)
                s = np.clip(s.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            elif kind == 1:
                # Smooth linear gradients (walls, ceilings, windows)
                c1 = RNG.integers(30, 220, size=3)
                c2 = RNG.integers(30, 220, size=3)
                t = np.linspace(0, 1, PATCH_SIZE, dtype=np.float32)[:, None, None]
                s = np.clip(c1 * (1 - t) + c2 * t, 0, 255).astype(np.uint8)
                s = np.repeat(s, PATCH_SIZE, axis=1)
                if i % 2 == 0:
                    s = np.transpose(s, (1, 0, 2))
            elif kind == 2:
                # Warm skin-tone / indoor portrait tones
                b = int(RNG.integers(60, 130))
                g = int(RNG.integers(85, 165))
                r = int(RNG.integers(120, 215))
                s = np.full((PATCH_SIZE, PATCH_SIZE, 3), (b, g, r), dtype=np.uint8)
                noise = RNG.integers(-12, 13, size=s.shape, dtype=np.int16)
                s = np.clip(s.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            else:
                # Straight indoor window/frame lines (high contrast rectangular edges)
                s = np.full((PATCH_SIZE, PATCH_SIZE, 3), int(RNG.integers(150, 225)), dtype=np.uint8)
                lw = int(RNG.integers(3, 9))
                col = (int(RNG.integers(30, 80)),) * 3
                cv2.rectangle(s, (6, 6), (PATCH_SIZE - 6, PATCH_SIZE - 6), col, lw)
                cv2.line(s, (PATCH_SIZE // 2, 0), (PATCH_SIZE // 2, PATCH_SIZE), col, lw)
            neg_feats.append(extract_features(s))

    X = np.vstack([np.asarray(neg_feats, dtype=np.float32), np.asarray(pos_feats, dtype=np.float32)])
    y = np.concatenate([
        np.zeros(len(neg_feats), dtype=np.int32),
        np.ones(len(pos_feats), dtype=np.int32),
    ])
    perm = RNG.permutation(len(y))
    return X[perm], y[perm], len(neg_feats), len(pos_feats)


def relu(x):
    return np.maximum(x, 0.0)


def sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def train_mlp(X_tr, y_tr, X_val, y_val, hidden=96, epochs=45, batch_size=128, lr=0.0025, l2=1e-3):
    n, d = X_tr.shape
    w1 = RNG.normal(0.0, np.sqrt(2.0 / d), size=(d, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = RNG.normal(0.0, np.sqrt(2.0 / hidden), size=(hidden, 1)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)

    params = [w1, b1, w2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    for ep in range(1, epochs + 1):
        perm = RNG.permutation(n)
        Xs, ys = X_tr[perm], y_tr[perm].astype(np.float32).reshape(-1, 1)
        ep_lr = lr * (0.5 * (1.0 + np.cos(np.pi * (ep - 1) / epochs)))

        for i in range(0, n, batch_size):
            xb = Xs[i:i + batch_size]
            yb = ys[i:i + batch_size]
            bsz = float(len(xb))

            z1 = xb @ w1 + b1
            a1 = relu(z1)
            z2 = a1 @ w2 + b2
            p = sigmoid(z2)

            dz2 = (p - yb) / bsz
            dw2 = a1.T @ dz2 + l2 * w2
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ w2.T
            dz1 = da1 * (z1 > 0.0)
            dw1 = xb.T @ dz1 + l2 * w1
            db1 = dz1.sum(axis=0)

            step += 1
            for idx, (param, grad) in enumerate(zip(params, [dw1, db1, dw2, db2])):
                m[idx] = beta1 * m[idx] + (1.0 - beta1) * grad
                v[idx] = beta2 * v[idx] + (1.0 - beta2) * (grad * grad)
                m_hat = m[idx] / (1.0 - beta1 ** step)
                v_hat = v[idx] / (1.0 - beta2 ** step)
                param -= ep_lr * m_hat / (np.sqrt(v_hat) + eps)

        if ep in (1, 10, 20, 30, epochs):
            p_val = sigmoid(relu(X_val @ w1 + b1) @ w2 + b2).reshape(-1)
            pred_val = (p_val >= 0.5).astype(np.int32)
            acc = float((pred_val == y_val).mean()) * 100.0
            print(f"Epoch {ep:2d}/{epochs} | val_acc={acc:.2f}%")

    return w1, b1, w2, b2


def evaluate(w1, b1, w2, b2, X, y, threshold=0.5):
    probs = sigmoid(relu(X @ w1 + b1) @ w2 + b2).reshape(-1)
    preds = (probs >= threshold).astype(np.int32)
    tp = int(((preds == 1) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(1, len(y))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    return acc, prec, rec, f1, (tn, fp, fn, tp)


def main():
    t0 = time.perf_counter()
    print("Building feature datasets from real YOLO pothole annotations...")
    X_tr, y_tr, n_neg_tr, n_pos_tr = build_split("train", max_pos=3200, max_neg_road=2750, include_indoor_synth=True)
    X_te, y_te, n_neg_te, n_pos_te = build_split("test", max_pos=850, max_neg_road=750, include_indoor_synth=True)
    print(f"Train: {len(y_tr)} samples (neg={n_neg_tr}, pos={n_pos_tr}), dim={X_tr.shape[1]}")
    print(f"Test : {len(y_te)} samples (neg={n_neg_te}, pos={n_pos_te})")

    mean = X_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(X_tr.std(axis=0), 1e-4).astype(np.float32)
    X_tr_n = (X_tr - mean) / std
    X_te_n = (X_te - mean) / std

    print("Training regularized MLP classifier...")
    w1, b1, w2, b2 = train_mlp(X_tr_n, y_tr, X_te_n, y_te, hidden=96, epochs=45, batch_size=128, lr=0.0025, l2=1e-3)

    for thr in (0.50, 0.65):
        acc, prec, rec, f1, (tn, fp, fn, tp) = evaluate(w1, b1, w2, b2, X_te_n, y_te, threshold=thr)
        print(f"Unseen Test (thr={thr:.2f}): acc={acc*100:.2f}% prec={prec*100:.2f}% rec={rec*100:.2f}% f1={f1*100:.2f}% | TN={tn} FP={fp} FN={fn} TP={tp}")

    np.savez_compressed(
        MODEL_OUT,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        mean=mean,
        std=std,
        patch_size=np.array([PATCH_SIZE], dtype=np.int32),
        threshold=np.array([0.65], dtype=np.float32),
    )
    print(f"Saved trained model to {MODEL_OUT} ({os.path.getsize(MODEL_OUT)/1024:.1f} KB) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
