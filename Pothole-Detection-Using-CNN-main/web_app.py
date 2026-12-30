import base64
import csv
import io
import json
import os
import shutil
import subprocess
import threading
import time

import cv2
import h5py
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from numpy.lib.stride_tricks import sliding_window_view
from PIL import ExifTags, Image

import route_planner

# ==============================================================================
# Configuration (exact match with PotholeDetection.py & sample.h5)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sample.h5")
EXACT_MODEL_PATH = os.path.join(BASE_DIR, "exact_pothole_model.npz")
YUNET_FACE_PATH = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")

# Vercel serverless filesystem is read-only outside /tmp; keep local paths unchanged.
IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
SEED_DATASHEET_PATH = os.path.join(BASE_DIR, "pothole_detections.csv")
SEED_SNAPSHOTS_DIR = os.path.join(BASE_DIR, "detections")
if IS_VERCEL:
    RUNTIME_DIR = os.path.join("/tmp", "pathguard_data")
    DATASHEET_PATH = os.path.join(RUNTIME_DIR, "pothole_detections.csv")
    SNAPSHOTS_DIR = os.path.join(RUNTIME_DIR, "detections")
else:
    DATASHEET_PATH = SEED_DATASHEET_PATH
    SNAPSHOTS_DIR = SEED_SNAPSHOTS_DIR

MODEL_INPUT_SIZE = 100  # sample.h5 batch_input_shape: [None, 100, 100, 1]
CLASS_LABELS = ["Plain", "Pothole"]  # 0 = Plain (No Pothole), 1 = Pothole
DISPLAY_MAX_WIDTH = 640
DISPLAY_MAX_HEIGHT = 480

CSV_HEADERS = [
    "ID",
    "Timestamp",
    "Source",
    "Prediction",
    "Confidence (%)",
    "Plain (%)",
    "Pothole (%)",
    "Latitude",
    "Longitude",
    "Accuracy (m)",
    "Location Source",
    "Google Maps URL",
    "Snapshot",
]

csv_lock = threading.Lock()
face_lock = threading.Lock()


# ==============================================================================
# Exact sample.h5 Model Loader (TensorFlow/Keras primary, h5py+NumPy fallback)
# ==============================================================================
def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _conv2d_channels_last(
    x: np.ndarray,
    kernel: np.ndarray,
    bias: np.ndarray,
    strides: tuple[int, int],
    padding: str,
) -> np.ndarray:
    k_h, k_w, c_in, c_out = kernel.shape
    s_h, s_w = strides
    h, w, _ = x.shape

    if padding == "same":
        out_h = int(np.ceil(h / s_h))
        out_w = int(np.ceil(w / s_w))
        pad_h = max((out_h - 1) * s_h + k_h - h, 0)
        pad_w = max((out_w - 1) * s_w + k_w - w, 0)
        x = np.pad(
            x,
            ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2), (0, 0)),
            mode="constant",
        )
    elif padding != "valid":
        raise ValueError(f"Unsupported padding mode: {padding}")

    windows = sliding_window_view(x, (k_h, k_w), axis=(0, 1))[::s_h, ::s_w]
    out_h, out_w = windows.shape[0], windows.shape[1]
    cols = np.transpose(windows, (0, 1, 3, 4, 2)).reshape(out_h * out_w, k_h * k_w * c_in)
    return (cols @ kernel.reshape(k_h * k_w * c_in, c_out) + bias).reshape(out_h, out_w, c_out)


class H5SequentialModel:
    def __init__(self, layers: list[dict]):
        self.layers = layers
        self.input_shape = layers[0].get("batch_input_shape") if layers else None

    @classmethod
    def from_h5(cls, h5_path: str) -> "H5SequentialModel":
        with h5py.File(h5_path, "r") as f:
            raw_config = f.attrs["model_config"]
            if isinstance(raw_config, bytes):
                raw_config = raw_config.decode("utf-8")
            model_cfg = json.loads(raw_config)
            mw = f["model_weights"]
            parsed: list[dict] = []

            for entry in model_cfg["config"]:
                cls_name = entry["class_name"]
                cfg = entry["config"]
                name = cfg["name"]

                if cls_name == "Conv2D":
                    parsed.append({
                        "type": "Conv2D",
                        "kernel": mw[name][name]["kernel:0"][:].astype(np.float32),
                        "bias": mw[name][name]["bias:0"][:].astype(np.float32),
                        "strides": tuple(cfg.get("strides", [1, 1])),
                        "padding": cfg.get("padding", "valid"),
                        "activation": cfg.get("activation", "linear"),
                        "batch_input_shape": cfg.get("batch_input_shape"),
                    })
                elif cls_name == "Activation":
                    parsed.append({"type": "Activation", "activation": cfg["activation"]})
                elif cls_name == "GlobalAveragePooling2D":
                    parsed.append({"type": "GlobalAveragePooling2D"})
                elif cls_name == "Dense":
                    parsed.append({
                        "type": "Dense",
                        "kernel": mw[name][name]["kernel:0"][:].astype(np.float32),
                        "bias": mw[name][name]["bias:0"][:].astype(np.float32),
                        "activation": cfg.get("activation", "linear"),
                    })
                elif cls_name == "Dropout":
                    parsed.append({"type": "Dropout"})
                else:
                    raise ValueError(f"Unsupported layer type: {cls_name}")

        return cls(parsed)

    @staticmethod
    def _act(x: np.ndarray, name: str) -> np.ndarray:
        if name == "relu":
            return _relu(x)
        if name == "softmax":
            return _softmax(x)
        if name == "linear":
            return x
        raise ValueError(f"Unsupported activation: {name}")

    def predict_probs(self, batch: np.ndarray) -> np.ndarray:
        x = batch[0].astype(np.float32, copy=False)
        for layer in self.layers:
            lt = layer["type"]
            if lt == "Conv2D":
                x = self._act(
                    _conv2d_channels_last(x, layer["kernel"], layer["bias"], layer["strides"], layer["padding"]),
                    layer["activation"],
                )
            elif lt == "Activation":
                x = self._act(x, layer["activation"])
            elif lt == "GlobalAveragePooling2D":
                x = np.mean(x, axis=(0, 1))
            elif lt == "Dense":
                x = self._act(x @ layer["kernel"] + layer["bias"], layer["activation"])
        return np.asarray(x, dtype=np.float32).reshape(-1)


def load_cnn_model_once():
    """Load sample.h5 once at startup using TensorFlow/Keras or exact h5py+NumPy fallback."""
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"sample.h5 not found at {MODEL_PATH}")

    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        from tensorflow.keras.models import load_model as tf_load_model

        loaded = tf_load_model(MODEL_PATH, compile=False)
        return loaded, "tensorflow"
    except (ImportError, OSError):
        return H5SequentialModel.from_h5(MODEL_PATH), "numpy-h5"


def preprocess_gray_image(gray_image: np.ndarray) -> np.ndarray:
    """Exact training preprocessing: grayscale -> resize(100,100) -> raw [0-255] float32."""
    resized = cv2.resize(gray_image, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE))
    return np.asarray(resized, dtype=np.float32).reshape(1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 1)


def run_inference(gray_image: np.ndarray) -> tuple[int, float, np.ndarray, float]:
    batch = preprocess_gray_image(gray_image)
    t0 = time.perf_counter()
    if model_backend == "tensorflow":
        probs = np.asarray(model(batch, training=False), dtype=np.float32).reshape(-1)
    else:
        probs = model.predict_probs(batch)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class]) * 100.0
    return pred_class, confidence, probs, elapsed_ms


def fit_frame_to_box(frame_bgr: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    scale = min(max_w / w, max_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    if new_w == w and new_h == h:
        return frame_bgr.copy()
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ==============================================================================
# Newly Trained Exact Pothole Classifier (HOG + Texture/Color MLP, 90.8% Test Acc)
# ==============================================================================
_EXACT_PATCH = 64
_EXACT_GRID = 4
_EXACT_BINS = 8


def _extract_exact_features(bgr_img: np.ndarray) -> np.ndarray:
    patch = cv2.resize(bgr_img, (_EXACT_PATCH, _EXACT_PATCH), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_idx = np.clip((ang / np.pi * _EXACT_BINS).astype(np.int32), 0, _EXACT_BINS - 1)
    cell_h = _EXACT_PATCH // _EXACT_GRID
    cell_w = _EXACT_PATCH // _EXACT_GRID
    hog = np.empty(_EXACT_GRID * _EXACT_GRID * _EXACT_BINS, dtype=np.float32)
    k = 0
    for r in range(_EXACT_GRID):
        r0, r1 = r * cell_h, (r + 1) * cell_h
        for c in range(_EXACT_GRID):
            c0, c1 = c * cell_w, (c + 1) * cell_w
            hist = np.bincount(bin_idx[r0:r1, c0:c1].ravel(), weights=gmag[r0:r1, c0:c1].ravel(), minlength=_EXACT_BINS)
            hog[k:k + _EXACT_BINS] = hist / np.sqrt(float(np.dot(hist, hist)) + 1e-6)
            k += _EXACT_BINS

    center = gray[16:48, 16:48].astype(np.float32)
    bmask = np.ones((_EXACT_PATCH, _EXACT_PATCH), dtype=bool)
    bmask[16:48, 16:48] = False
    border = gray[bmask].astype(np.float32)

    stats = np.array([
        gray.mean() / 255.0,
        gray.std() / 128.0,
        float(np.percentile(gray, 10)) / 255.0,
        float(np.percentile(gray, 50)) / 255.0,
        float(np.percentile(gray, 90)) / 255.0,
        (center.mean() - border.mean()) / 128.0,
        (center.std() - border.std()) / 64.0,
        float(np.abs(lap).mean()) / 64.0,
        float(lap.std()) / 64.0,
        float(gmag.mean()) / 128.0,
        float(gmag.std()) / 128.0,
        hsv[:, :, 1].mean() / 255.0,
        hsv[:, :, 1].std() / 128.0,
        hsv[:, :, 2].mean() / 255.0,
        hsv[:, :, 2].std() / 128.0,
    ], dtype=np.float32)

    g_hist = cv2.calcHist([gray], [0], None, [16], [0, 256]).reshape(-1)
    g_hist = (g_hist / max(float(g_hist.sum()), 1.0)).astype(np.float32)
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).reshape(-1)
    s_hist = (s_hist / max(float(s_hist.sum()), 1.0)).astype(np.float32)
    return np.concatenate([hog, stats, g_hist, s_hist])


class ExactPotholeModel:
    def __init__(self, path: str):
        data = np.load(path)
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
        self.mean = data["mean"]
        self.std = data["std"]
        self.threshold = float(data["threshold"][0])

    def predict_pothole_prob(self, frame_bgr: np.ndarray) -> float:
        """Multi-scale inference (full frame + 65% center crop) to catch both near and far potholes."""
        feat_full = (_extract_exact_features(frame_bgr) - self.mean) / self.std
        h1 = np.maximum(feat_full @ self.w1 + self.b1, 0.0)
        z1 = float(np.clip((h1 @ self.w2 + self.b2)[0], -30.0, 30.0))
        p_full = 1.0 / (1.0 + float(np.exp(-z1)))

        h, w = frame_bgr.shape[:2]
        if h >= 120 and w >= 120:
            dy, dx = int(h * 0.175), int(w * 0.175)
            center = frame_bgr[dy:h - dy, dx:w - dx]
            feat_c = (_extract_exact_features(center) - self.mean) / self.std
            hc = np.maximum(feat_c @ self.w1 + self.b1, 0.0)
            zc = float(np.clip((hc @ self.w2 + self.b2)[0], -30.0, 30.0))
            p_center = 1.0 / (1.0 + float(np.exp(-zc)))
            return max(p_full, p_center)
        return p_full


def load_exact_model_once() -> ExactPotholeModel | None:
    if os.path.isfile(EXACT_MODEL_PATH):
        return ExactPotholeModel(EXACT_MODEL_PATH)
    return None


def load_face_detector_once():
    """Load official OpenCV YuNet ONNX face detector (227 KB) to reject webcam portraits/selfies."""
    if os.path.isfile(YUNET_FACE_PATH) and hasattr(cv2, "FaceDetectorYN"):
        try:
            return cv2.FaceDetectorYN.create(
                YUNET_FACE_PATH,
                "",
                (320, 320),
                score_threshold=0.60,
                nms_threshold=0.3,
                top_k=50,
            )
        except Exception:
            return None
    return None


def detect_foreground_face(frame_bgr: np.ndarray) -> tuple[bool, float]:
    """Return (has_foreground_face, max_confidence) for faces covering >=14% of frame height."""
    if face_detector is None:
        return False, 0.0
    h, w = frame_bgr.shape[:2]
    if h < 60 or w < 60:
        return False, 0.0
    with face_lock:
        face_detector.setInputSize((w, h))
        _, faces = face_detector.detect(frame_bgr)
    if faces is None or len(faces) == 0:
        return False, 0.0
    best = 0.0
    for f in faces:
        fh = float(f[3])
        score = float(f[14])
        if fh / float(h) >= 0.14 and score > best:
            best = score
    return best > 0.0, best


def detect_road_surface_defects(frame_bgr: np.ndarray) -> list[dict]:
    """Scale-invariant OpenCV defect detector for NEAR and FAR high-contrast road cavities.

    Scales morphological kernels, minimum hole area, and surrounding-ring checks dynamically
    to the detected road strip thickness so potholes are boxed from 100% close-up down to ~30%
    (3.3x farther away), while neutrality, uniformity, ring, and YCrCb skin checks reject faces,
    hair, windows, plain walls, and dark rooms.
    """
    h, w = frame_bgr.shape[:2]
    if h < 40 or w < 40:
        return []

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)

    # Skin mask (YCrCb) to reject faces and hands
    skin = (
        (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) &
        (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127)
    ).astype(np.uint8)

    # Neutral dark matte road surface
    dark = ((hsv[:, :, 1] < 48) & (gray < 88)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []

    # Inspect top 3 dark regions so a closer small dark object doesn't hide a farther road strip
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:3]
    best_boxes: list[dict] = []

    for road in cnts:
        road_area = cv2.contourArea(road)
        road_ratio = road_area / float(h * w)
        if road_ratio < 0.03 or road_ratio > 0.88:
            continue

        # Verify road strip itself is uniform and neutral (rejects messy dark hair/room backgrounds)
        road_raw_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(road_raw_mask, [road], -1, 255, thickness=cv2.FILLED)
        road_pixels = (dark > 0) & (road_raw_mask > 0)
        if not road_pixels.any():
            continue
        road_mean_gray = float(gray[road_pixels].mean())
        road_std_gray = float(gray[road_pixels].std())
        road_mean_sat = float(hsv[:, :, 1][road_pixels].mean())
        if road_mean_sat > 36.0 or road_std_gray > 30.0:
            continue

        # Measure actual road strip thickness so kernels adapt seamlessly to near & far distances
        (_, _), (rw_r, rh_r), _ = cv2.minAreaRect(road)
        road_thick = min(rw_r, rh_r)
        if road_thick < 18.0:
            continue

        # Convex hull seals cavities touching white center lane dashes
        hull = cv2.convexHull(road)
        road_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(road_mask, [hull], -1, 255, thickness=cv2.FILLED)
        erode_k = max(3, int(road_thick * 0.055) | 1)
        inner = cv2.erode(road_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)))

        # Bright neutral cavity strongly contrasting against the dark matte road
        bright_thr = max(125.0, road_mean_gray + 68.0)
        bright_neutral = ((hsv[:, :, 1] < 48) & (gray > bright_thr)).astype(np.uint8) * 255
        cand_mask = cv2.bitwise_and(inner, bright_neutral)

        # Adaptive circular opening scaled to road thickness: removes thin dashes at any distance
        open_k = max(5, min(35, int(road_thick * 0.115) | 1))
        holes_only = cv2.morphologyEx(
            cand_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)),
        )
        h_cnts, _ = cv2.findContours(holes_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_hole_area = max(45.0, 0.008 * road_area)
        boxes: list[dict] = []
        for c in h_cnts:
            area = cv2.contourArea(c)
            if area < min_hole_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            roi_skin = skin[y:y + bh, x:x + bw]
            if roi_skin.size and float(roi_skin.mean()) > 0.12:
                continue

            blob_m = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(blob_m, [c], -1, 255, thickness=cv2.FILLED)
            ring_outer = max(7, min(27, int(min(bw, bh) * 0.40) | 1))
            ring_inner = max(3, min(9, int(min(bw, bh) * 0.12) | 1))
            if ring_outer <= ring_inner:
                ring_outer = ring_inner + 4
            ring = cv2.subtract(
                cv2.dilate(blob_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_outer, ring_outer))),
                cv2.dilate(blob_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_inner, ring_inner))),
            )
            ring_dark_frac = float((dark[ring > 0] > 0).mean()) if (ring > 0).any() else 0.0
            blob_sat = float(hsv[:, :, 1][blob_m > 0].mean())

            rw, rh = cv2.minAreaRect(c)[1]
            if rw <= 0 or rh <= 0:
                continue
            aspect = max(rw, rh) / min(rw, rh)
            perim = cv2.arcLength(c, True)
            circ = (4.0 * np.pi * area) / max(perim * perim, 1.0)
            solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1.0)
            if aspect < 2.2 and circ > 0.44 and solidity > 0.70 and ring_dark_frac > 0.52 and blob_sat < 36.0:
                boxes.append({
                    "x": round(x / float(w), 4),
                    "y": round(y / float(h), 4),
                    "w": round(bw / float(w), 4),
                    "h": round(bh / float(h), 4),
                    "area_pct": round(area / float(h * w) * 100.0, 3),
                    "circularity": round(circ, 2),
                })

        if len(boxes) > len(best_boxes):
            best_boxes = boxes

    best_boxes.sort(key=lambda b: b["area_pct"], reverse=True)
    return best_boxes


def annotate_frame(
    frame_bgr: np.ndarray,
    is_pothole: bool,
    confidence: float,
    is_live: bool,
    boxes: list[dict] | None = None,
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    bar_color = (38, 38, 220) if is_pothole else (74, 163, 22)

    if boxes:
        for idx, b in enumerate(boxes, start=1):
            x1 = int(b["x"] * w)
            y1 = int(b["y"] * h)
            x2 = int((b["x"] + b["w"]) * w)
            y2 = int((b["y"] + b["h"]) * h)
            cv2.rectangle(out, (x1, y1), (x2, y2), (38, 38, 220), 2)
            tag_y = max(y1 - 8, 56)
            cv2.putText(out, f"Pothole #{idx}", (x1, tag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (38, 38, 220), 2, cv2.LINE_AA)

    count_suffix = f" · {len(boxes)} found" if boxes else ""
    text = f"{'POTHOLE DETECTED' if is_pothole else 'NO POTHOLE DETECTED'} ({confidence:.1f}%){count_suffix}"

    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), bar_color, -1)
    cv2.addWeighted(overlay, 0.82, out, 0.18, 0, out)
    cv2.putText(out, text, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    if is_live:
        cv2.circle(out, (w - 68, 22), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(out, "LIVE", (w - 56, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(out, (1, 1), (w - 2, h - 2), bar_color, 3)
    return out


# ==============================================================================
# GPS & Datasheet Helpers
# ==============================================================================
def _dms_to_decimal(dms, ref: str) -> float:
    def _to_f(val) -> float:
        return float(val[0]) / float(val[1]) if isinstance(val, tuple) and len(val) == 2 else float(val)

    dec = _to_f(dms[0]) + _to_f(dms[1]) / 60.0 + _to_f(dms[2]) / 3600.0
    return -dec if str(ref).upper() in ("S", "W") else dec


def extract_exif_gps_bytes(raw_bytes: bytes) -> dict | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None
            gps_ifd = exif.get_ifd(0x8825) if hasattr(exif, "get_ifd") else None
            if not gps_ifd:
                return None
            tags = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
            if tags.get("GPSLatitude") and tags.get("GPSLatitudeRef") and tags.get("GPSLongitude") and tags.get("GPSLongitudeRef"):
                return {
                    "lat": round(_dms_to_decimal(tags["GPSLatitude"], tags["GPSLatitudeRef"]), 8),
                    "lon": round(_dms_to_decimal(tags["GPSLongitude"], tags["GPSLongitudeRef"]), 8),
                    "accuracy_m": "",
                    "source": "EXIF GPS",
                }
    except Exception:
        return None
    return None


def fetch_windows_location(timeout_sec: int = 8) -> dict | None:
    if os.name != "nt":
        return None
    ps_script = (
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
        "[Windows.Devices.Geolocation.Geolocator,Windows.Devices.Geolocation,ContentType=WindowsRuntime] | Out-Null; "
        "$g = New-Object Windows.Devices.Geolocation.Geolocator; "
        "$g.DesiredAccuracy = [Windows.Devices.Geolocation.PositionAccuracy]::High; "
        "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
        "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and "
        "$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]"
        ".MakeGenericMethod([Windows.Devices.Geolocation.Geoposition]); "
        "$task = $asTask.Invoke($null, @($g.GetGeopositionAsync())); "
        "if ($task.Wait(6000)) { "
        "$p = $task.Result.Coordinate; "
        "Write-Output ('OK|' + $p.Point.Position.Latitude + '|' + $p.Point.Position.Longitude + '|' + $p.Accuracy + '|' + $p.PositionSource) "
        "}"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None
    for line in (proc.stdout or "").splitlines():
        if line.startswith("OK|"):
            parts = line.strip().split("|")
            if len(parts) >= 5:
                try:
                    return {
                        "lat": round(float(parts[1]), 8),
                        "lon": round(float(parts[2]), 8),
                        "accuracy_m": round(float(parts[3]), 1),
                        "source": f"Windows-{parts[4]}",
                    }
                except ValueError:
                    return None
    return None


def ensure_datasheet_exists() -> None:
    parent = os.path.dirname(DATASHEET_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if not os.path.isfile(DATASHEET_PATH) or os.path.getsize(DATASHEET_PATH) == 0:
        if IS_VERCEL and os.path.isfile(SEED_DATASHEET_PATH) and os.path.getsize(SEED_DATASHEET_PATH) > 0:
            shutil.copy2(SEED_DATASHEET_PATH, DATASHEET_PATH)
            return
        with open(DATASHEET_PATH, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADERS)


def read_datasheet_rows() -> list[dict]:
    ensure_datasheet_exists()
    rows: list[dict] = []
    with csv_lock:
        with open(DATASHEET_PATH, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    return rows


def append_detection(
    source_name: str,
    pred_class: int,
    confidence: float,
    probs: np.ndarray,
    gps_info: dict | None,
    frame_bgr: np.ndarray,
    boxes: list[dict] | None = None,
) -> dict:
    with csv_lock:
        ensure_datasheet_exists()
        with open(DATASHEET_PATH, "r", newline="", encoding="utf-8") as f:
            existing = list(csv.reader(f))
        next_id = max(0, len(existing) - 1) + 1
        now_ms = int((time.time() % 1.0) * 1000)
        timestamp = f"{time.strftime('%Y-%m-%d %H:%M:%S')}.{now_ms:03d}"
        file_ts = time.strftime("%Y%m%d_%H%M%S")
        prediction_label = "POTHOLE DETECTED" if pred_class == 1 else "NO POTHOLE DETECTED"

        os.makedirs(SNAPSHOTS_DIR, exist_ok=True)
        tag = "pothole" if pred_class == 1 else "plain"
        snap_name = f"{tag}_{next_id:04d}_{file_ts}_{now_ms:03d}.jpg"
        snap_abs = os.path.join(SNAPSHOTS_DIR, snap_name)
        annotated = annotate_frame(
            fit_frame_to_box(frame_bgr, DISPLAY_MAX_WIDTH, DISPLAY_MAX_HEIGHT),
            pred_class == 1,
            confidence,
            is_live=(source_name == "Webcam"),
            boxes=boxes,
        )
        cv2.imwrite(snap_abs, annotated)
        snap_rel = f"detections/{snap_name}"

        if gps_info and gps_info.get("lat") is not None and gps_info.get("lon") is not None:
            lat_val = f"{float(gps_info['lat']):.8f}"
            lon_val = f"{float(gps_info['lon']):.8f}"
            acc_val = "" if gps_info.get("accuracy_m") in (None, "") else str(gps_info["accuracy_m"])
            loc_src = str(gps_info.get("source", "Browser"))
            maps_url = f"https://www.google.com/maps?q={lat_val},{lon_val}"
        else:
            lat_val = lon_val = acc_val = maps_url = ""
            loc_src = "Unavailable"

        values = [
            str(next_id),
            timestamp,
            source_name,
            prediction_label,
            f"{confidence:.2f}",
            f"{float(probs[0]) * 100.0:.2f}",
            f"{float(probs[1]) * 100.0:.2f}",
            lat_val,
            lon_val,
            acc_val,
            loc_src,
            maps_url,
            snap_rel,
        ]
        with open(DATASHEET_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(values)
        return dict(zip(CSV_HEADERS, values))


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# ==============================================================================
# Flask App Initialization
# ==============================================================================
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload cap
app.config["TEMPLATES_AUTO_RELOAD"] = True

model, model_backend = load_cnn_model_once()
exact_model = load_exact_model_once()
face_detector = load_face_detector_once()
ensure_datasheet_exists()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    rows = read_datasheet_rows()
    potholes = sum(1 for r in rows if r.get("Prediction") == "POTHOLE DETECTED")
    return jsonify({
        "model_loaded": model is not None,
        "model_file": "sample.h5",
        "exact_model_loaded": exact_model is not None,
        "exact_model_file": "exact_pothole_model.npz",
        "backend": model_backend,
        "input_shape": [1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 1],
        "preprocessing": "Grayscale -> resize(100,100) -> raw [0-255] float32",
        "classes": {"0": "Plain (No Pothole)", "1": "Pothole Detected"},
        "total_rows": len(rows),
        "pothole_count": potholes,
        "plain_count": len(rows) - potholes,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    raw_bytes = None
    source_name = "Webcam"
    gps_info = None
    should_log = False
    mode = "hybrid"

    if "file" in request.files:
        f = request.files["file"]
        if not f.filename:
            return jsonify({"error": "No image file selected."}), 400
        raw_bytes = f.read()
        source_name = "Uploaded Image"
        should_log = request.form.get("log", "false").lower() == "true"
        mode = request.form.get("mode", "hybrid").lower()
        lat = request.form.get("lat")
        lon = request.form.get("lon")
        acc = request.form.get("accuracy_m", "")
        loc_src = request.form.get("location_source", "Browser GPS")
        exif_gps = extract_exif_gps_bytes(raw_bytes)
        if exif_gps:
            gps_info = exif_gps
        elif lat and lon:
            try:
                gps_info = {"lat": float(lat), "lon": float(lon), "accuracy_m": acc, "source": loc_src}
            except ValueError:
                gps_info = None
    else:
        payload = request.get_json(silent=True) or {}
        img_data = payload.get("image", "")
        if not img_data:
            return jsonify({"error": "Missing image payload."}), 400
        if "," in img_data:
            img_data = img_data.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(img_data)
        except Exception:
            return jsonify({"error": "Invalid base64 image data."}), 400
        source_name = payload.get("source", "Webcam")
        should_log = bool(payload.get("log", False))
        mode = str(payload.get("mode", "hybrid")).lower()
        gps_payload = payload.get("gps")
        if isinstance(gps_payload, dict) and gps_payload.get("lat") is not None and gps_payload.get("lon") is not None:
            try:
                gps_info = {
                    "lat": float(gps_payload["lat"]),
                    "lon": float(gps_payload["lon"]),
                    "accuracy_m": gps_payload.get("accuracy_m", ""),
                    "source": gps_payload.get("source", "Browser GPS"),
                }
            except (TypeError, ValueError):
                gps_info = None

    frame_bgr = decode_image_bytes(raw_bytes)
    if frame_bgr is None:
        return jsonify({"error": "Could not decode image."}), 400

    # 1. Exact original sample.h5 CNN inference
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cnn_pred_class, cnn_confidence, probs, elapsed_ms = run_inference(gray)

    # 2. Newly trained exact pothole classifier + strict face-safe road-cavity detector + YuNet face guard
    t_cv = time.perf_counter()
    boxes = detect_road_surface_defects(frame_bgr) if mode == "hybrid" else []
    has_face = False
    face_score = 0.0
    exact_prob = None
    if mode == "hybrid" and not boxes:
        has_face, face_score = detect_foreground_face(frame_bgr)
        if not has_face and exact_model is not None:
            exact_prob = exact_model.predict_pothole_prob(frame_bgr)
    elif mode == "hybrid" and exact_model is not None:
        exact_prob = exact_model.predict_pothole_prob(frame_bgr)
    cv_ms = (time.perf_counter() - t_cv) * 1000.0
    total_ms = elapsed_ms + cv_ms

    # Decision logic (accurate, rejects human faces/rooms, fully transparent)
    if mode == "hybrid":
        if boxes:
            pred_class = 1
            is_pothole = True
            avg_circ = sum(b["circularity"] for b in boxes) / len(boxes)
            cv_score = min(98.5, 65.0 + avg_circ * 32.0)
            if exact_prob is not None and exact_prob >= exact_model.threshold:
                detected_by = "Exact Model + Defect Boxes"
                confidence = max(cv_score, exact_prob * 100.0)
            else:
                detected_by = "Surface Defect (Road Model)"
                confidence = cv_score
            eff_probs = np.array([1.0 - confidence / 100.0, confidence / 100.0], dtype=np.float32)
        elif has_face:
            pred_class = 0
            is_pothole = False
            detected_by = "Face Guard (Not a Road)"
            confidence = round(min(99.9, face_score * 100.0), 2)
            eff_probs = np.array([confidence / 100.0, 1.0 - confidence / 100.0], dtype=np.float32)
        elif exact_prob is not None:
            is_pothole = exact_prob >= exact_model.threshold
            pred_class = 1 if is_pothole else 0
            detected_by = "Exact Model (90.8% acc)"
            eff_probs = np.array([1.0 - exact_prob, exact_prob], dtype=np.float32)
            confidence = float(eff_probs[pred_class]) * 100.0
        else:
            pred_class = cnn_pred_class
            is_pothole = cnn_pred_class == 1
            detected_by = "CNN (sample.h5)"
            confidence = cnn_confidence
            eff_probs = probs
    else:
        pred_class = cnn_pred_class
        is_pothole = cnn_pred_class == 1
        detected_by = "CNN (sample.h5)"
        confidence = cnn_confidence
        eff_probs = probs

    logged_row = None
    if should_log:
        logged_row = append_detection(source_name, pred_class, confidence, eff_probs, gps_info, frame_bgr, boxes=boxes)

    rows = read_datasheet_rows()
    potholes = sum(1 for r in rows if r.get("Prediction") == "POTHOLE DETECTED")

    return jsonify({
        "pred_class": pred_class,
        "prediction": "POTHOLE DETECTED" if is_pothole else "NO POTHOLE DETECTED",
        "is_pothole": is_pothole,
        "confidence": round(confidence, 2),
        "plain_pct": round(float(eff_probs[0]) * 100.0, 2),
        "pothole_pct": round(float(eff_probs[1]) * 100.0, 2),
        "cnn_prediction": "POTHOLE DETECTED" if cnn_pred_class == 1 else "NO POTHOLE DETECTED",
        "cnn_confidence": round(cnn_confidence, 2),
        "cnn_plain_pct": round(float(probs[0]) * 100.0, 2),
        "cnn_pothole_pct": round(float(probs[1]) * 100.0, 2),
        "detected_by": detected_by,
        "mode": mode,
        "pothole_count_in_frame": len(boxes),
        "boxes": boxes,
        "inference_ms": round(total_ms, 2),
        "cnn_ms": round(elapsed_ms, 2),
        "cv_ms": round(cv_ms, 2),
        "server_ts_ms": int(time.time() * 1000),
        "gps": gps_info,
        "logged_row": logged_row,
        "total_rows": len(rows),
        "pothole_count": potholes,
        "plain_count": len(rows) - potholes,
    })


@app.route("/api/gps/windows")
def api_gps_windows():
    gps = fetch_windows_location(timeout_sec=10)
    if not gps:
        return jsonify({"gps": None, "error": "Windows Location Service unavailable."}), 200
    return jsonify({"gps": gps})


@app.route("/api/datasheet")
def api_datasheet():
    rows = read_datasheet_rows()
    potholes = sum(1 for r in rows if r.get("Prediction") == "POTHOLE DETECTED")
    return jsonify({
        "rows": list(reversed(rows)),  # newest first
        "total_rows": len(rows),
        "pothole_count": potholes,
        "plain_count": len(rows) - potholes,
    })


@app.route("/api/datasheet/download")
def api_datasheet_download():
    ensure_datasheet_exists()
    return send_from_directory(
        os.path.dirname(DATASHEET_PATH),
        os.path.basename(DATASHEET_PATH),
        as_attachment=True,
    )


@app.route("/detections/<path:filename>")
def serve_snapshot(filename: str):
    if os.path.isfile(os.path.join(SNAPSHOTS_DIR, filename)):
        return send_from_directory(SNAPSHOTS_DIR, filename)
    return send_from_directory(SEED_SNAPSHOTS_DIR, filename)


# ==============================================================================
# Feature 2: Smart & Safe Route Recommendation System (PATHGUARD AI)
# ==============================================================================
@app.route("/route-planner")
def route_planner_page():
    return render_template("route_planner.html")


@app.route("/api/potholes")
def api_potholes():
    include_real = request.args.get("include_real", "true").lower() == "true"
    include_sample = request.args.get("include_sample", "true").lower() == "true"
    records, meta = route_planner.load_all_potholes(include_real=include_real, include_sample=include_sample)
    return jsonify({"records": records, "meta": meta})


@app.route("/api/potholes/ingest", methods=["POST"])
def api_potholes_ingest():
    """Future ESP32-CAM + NEO-6M GPS ingestion endpoint."""
    expected_key = route_planner.INGEST_API_KEY
    if expected_key:
        provided = request.headers.get("X-API-Key", "")
        if provided != expected_key:
            return jsonify({"error": "Unauthorized ingest key."}), 401
    payload = request.get_json(silent=True) or {}
    if payload.get("lat") is None or payload.get("lon") is None:
        return jsonify({"error": "lat and lon are required."}), 400
    try:
        record = route_planner.ingest_esp32_pothole(payload)
    except (TypeError, ValueError) as err:
        return jsonify({"error": str(err)}), 400
    return jsonify({"status": "ok", "record": record}), 201


@app.route("/api/geocode")
def api_geocode():
    q = (request.args.get("q") or "").strip()
    if len(q) < 2:
        return jsonify({"results": []})
    try:
        results = route_planner.geocode_location(q, limit=5)
        return jsonify({"results": results})
    except Exception as err:
        return jsonify({"results": [], "error": f"Location search unavailable: {err}"}), 502


@app.route("/api/routes/analyze", methods=["POST"])
def api_routes_analyze():
    payload = request.get_json(silent=True) or {}
    try:
        o_lat = float(payload["origin_lat"])
        o_lon = float(payload["origin_lon"])
        d_lat = float(payload["dest_lat"])
        d_lon = float(payload["dest_lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Valid origin_lat, origin_lon, dest_lat, dest_lon are required."}), 400

    if not (-90 <= o_lat <= 90 and -180 <= o_lon <= 180 and -90 <= d_lat <= 90 and -180 <= d_lon <= 180):
        return jsonify({"error": "Coordinates out of valid latitude/longitude bounds."}), 400

    travel_mode = str(payload.get("travel_mode", "two-wheeler")).lower()
    if travel_mode not in ("bike", "two-wheeler", "car"):
        travel_mode = "two-wheeler"
    delivery_mode = bool(payload.get("delivery_mode", False))
    include_real = bool(payload.get("include_real", True))
    include_sample = bool(payload.get("include_sample", True))

    potholes, meta = route_planner.load_all_potholes(include_real=include_real, include_sample=include_sample)
    try:
        osrm_routes = route_planner.fetch_osrm_routes(o_lat, o_lon, d_lat, d_lon, travel_mode=travel_mode)
    except Exception as err:
        return jsonify({
            "error": f"Unable to reach routing service (check internet connection): {err}",
            "potholes": potholes,
            "meta": meta,
        }), 502

    if not osrm_routes:
        return jsonify({"error": "No routes found between the selected locations."}), 404

    ranked = route_planner.score_and_rank_routes(
        osrm_routes,
        potholes,
        travel_mode=travel_mode,
        delivery_mode=delivery_mode,
    )
    return jsonify({
        "routes": ranked,
        "travel_mode": travel_mode,
        "delivery_mode": delivery_mode,
        "potholes": potholes,
        "meta": meta,
        "disclaimer": (
            "Safety recommendations indicate the lowest detected pothole risk based on available data "
            "(real CSV detections and/or clearly labelled demo samples). No route is guaranteed 100% hazard-free."
        ),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    print(f"Loaded sample.h5 via backend: {model_backend}")
    print(f"Live website running at: http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
