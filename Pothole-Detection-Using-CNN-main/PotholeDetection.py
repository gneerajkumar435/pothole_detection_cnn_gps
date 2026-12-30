import atexit
import csv
import json
import os
import subprocess
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

import cv2
import h5py
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import ExifTags, Image, ImageTk

# ==============================================================================
# Verified model & preprocessing configuration (from main.py, Predictor.py,
# PotholeDetection.py, and sample.h5 model_config)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sample.h5")
DATASHEET_PATH = os.path.join(BASE_DIR, "pothole_detections.csv")
SNAPSHOTS_DIR = os.path.join(BASE_DIR, "detections")

MODEL_INPUT_SIZE = 100  # sample.h5 batch_input_shape: [None, 100, 100, 1]
CLASS_LABELS = ["Plain", "Pothole"]  # 0 = Plain (No Pothole), 1 = Pothole

# Real-time performance tuning
CAMERA_INDEX = 0
FRAME_INTERVAL_MS = 30          # Tkinter after() interval (~33 FPS UI refresh)
INFERENCE_EVERY_N_FRAMES = 5    # Run CNN every 5th frame to keep UI smooth
DISPLAY_MAX_WIDTH = 640
DISPLAY_MAX_HEIGHT = 480
MAX_CONSECUTIVE_READ_FAILURES = 15

# GPS & Datasheet logging settings
GPS_REFRESH_INTERVAL_SEC = 15.0
AUTO_LOG_COOLDOWN_SEC = 5.0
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

# UI Color Palette
COLOR_BG = "#0f172a"            # Slate 900
COLOR_PANEL = "#1e293b"         # Slate 800
COLOR_CARD = "#263348"          # Slate 750
COLOR_BORDER_IDLE = "#475569"   # Slate 600
COLOR_TEXT = "#f8fafc"          # Slate 50
COLOR_MUTED = "#94a3b8"         # Slate 400
COLOR_POTHOLE = "#dc2626"       # Red 600
COLOR_POTHOLE_BG = "#450a0a"    # Red 950
COLOR_CLEAR = "#16a34a"         # Green 600
COLOR_CLEAR_BG = "#052e16"      # Green 950
COLOR_WARN = "#d97706"          # Amber 600
COLOR_WARN_BG = "#451a03"       # Amber 950
COLOR_BTN_PRIMARY = "#2563eb"   # Blue 600
COLOR_BTN_START = "#16a34a"     # Green 600
COLOR_BTN_STOP = "#dc2626"      # Red 600
COLOR_BTN_NEUTRAL = "#334155"   # Slate 700


# ==============================================================================
# Exact sample.h5 Loader (TensorFlow/Keras primary, h5py+NumPy fallback)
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
    """Exact float32 2D cross-correlation matching Keras/TF Conv2D (channels_last)."""
    # x: (H, W, C_in), kernel: (kH, kW, C_in, C_out)
    k_h, k_w, c_in, c_out = kernel.shape
    s_h, s_w = strides
    h, w, _ = x.shape

    if padding == "same":
        out_h = int(np.ceil(h / s_h))
        out_w = int(np.ceil(w / s_w))
        pad_h = max((out_h - 1) * s_h + k_h - h, 0)
        pad_w = max((out_w - 1) * s_w + k_w - w, 0)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        x = np.pad(x, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="constant")
    elif padding != "valid":
        raise ValueError(f"Unsupported padding mode in sample.h5: {padding}")

    windows = sliding_window_view(x, (k_h, k_w), axis=(0, 1))[::s_h, ::s_w]
    out_h, out_w = windows.shape[0], windows.shape[1]
    cols = np.transpose(windows, (0, 1, 3, 4, 2)).reshape(out_h * out_w, k_h * k_w * c_in)
    result = cols @ kernel.reshape(k_h * k_w * c_in, c_out) + bias
    return result.reshape(out_h, out_w, c_out)


class H5SequentialModel:
    """Executes the exact saved Keras 2.2.2 Sequential architecture and weights from sample.h5."""

    def __init__(self, layers: list[dict]):
        self.layers = layers
        self.input_shape = layers[0].get("batch_input_shape") if layers else None

    @classmethod
    def from_h5(cls, h5_path: str) -> "H5SequentialModel":
        if not os.path.isfile(h5_path):
            raise FileNotFoundError(f"Model file not found: {h5_path}")

        with h5py.File(h5_path, "r") as f:
            raw_config = f.attrs["model_config"]
            if isinstance(raw_config, bytes):
                raw_config = raw_config.decode("utf-8")
            model_cfg = json.loads(raw_config)
            if model_cfg.get("class_name") != "Sequential":
                raise ValueError(f"Expected Sequential model in {h5_path}, got {model_cfg.get('class_name')}")

            mw = f["model_weights"]
            parsed_layers: list[dict] = []

            for entry in model_cfg["config"]:
                cls_name = entry["class_name"]
                cfg = entry["config"]
                name = cfg["name"]

                if cls_name == "Conv2D":
                    if cfg.get("data_format", "channels_last") != "channels_last":
                        raise ValueError(f"Unsupported data_format in {name}")
                    kernel = mw[name][name]["kernel:0"][:].astype(np.float32)
                    bias = mw[name][name]["bias:0"][:].astype(np.float32)
                    parsed_layers.append({
                        "type": "Conv2D",
                        "name": name,
                        "kernel": kernel,
                        "bias": bias,
                        "strides": tuple(cfg.get("strides", [1, 1])),
                        "padding": cfg.get("padding", "valid"),
                        "activation": cfg.get("activation", "linear"),
                        "batch_input_shape": cfg.get("batch_input_shape"),
                    })
                elif cls_name == "Activation":
                    parsed_layers.append({
                        "type": "Activation",
                        "name": name,
                        "activation": cfg["activation"],
                    })
                elif cls_name == "GlobalAveragePooling2D":
                    parsed_layers.append({
                        "type": "GlobalAveragePooling2D",
                        "name": name,
                    })
                elif cls_name == "Dense":
                    kernel = mw[name][name]["kernel:0"][:].astype(np.float32)
                    bias = mw[name][name]["bias:0"][:].astype(np.float32)
                    parsed_layers.append({
                        "type": "Dense",
                        "name": name,
                        "kernel": kernel,
                        "bias": bias,
                        "activation": cfg.get("activation", "linear"),
                    })
                elif cls_name == "Dropout":
                    # No-op during inference (training=False)
                    parsed_layers.append({
                        "type": "Dropout",
                        "name": name,
                    })
                else:
                    raise ValueError(f"Unsupported layer type in sample.h5: {cls_name}")

        return cls(parsed_layers)

    def _apply_activation(self, x: np.ndarray, activation: str) -> np.ndarray:
        if activation == "relu":
            return _relu(x)
        if activation == "softmax":
            return _softmax(x)
        if activation == "linear":
            return x
        raise ValueError(f"Unsupported activation in sample.h5: {activation}")

    def predict_probs(self, batch: np.ndarray) -> np.ndarray:
        """Runs inference on a batch of shape (1, 100, 100, 1) and returns probabilities (2,)."""
        x = batch[0].astype(np.float32, copy=False)
        for layer in self.layers:
            ltype = layer["type"]
            if ltype == "Conv2D":
                x = _conv2d_channels_last(
                    x, layer["kernel"], layer["bias"], layer["strides"], layer["padding"]
                )
                x = self._apply_activation(x, layer["activation"])
            elif ltype == "Activation":
                x = self._apply_activation(x, layer["activation"])
            elif ltype == "GlobalAveragePooling2D":
                x = np.mean(x, axis=(0, 1))
            elif ltype == "Dense":
                x = x @ layer["kernel"] + layer["bias"]
                x = self._apply_activation(x, layer["activation"])
            elif ltype == "Dropout":
                pass
        return np.asarray(x, dtype=np.float32).reshape(-1)


def preprocess_gray_image(gray_image: np.ndarray) -> np.ndarray:
    """Exact training preprocessing: grayscale -> resize(100,100) -> reshape(1,100,100,1).

    IMPORTANT: No /255 normalization is applied because main.py, Predictor.py,
    and PotholeDetection.py feed raw 0-255 pixel intensities to sample.h5.
    """
    resized = cv2.resize(gray_image, (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE))
    batch = np.asarray(resized, dtype=np.float32).reshape(1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 1)
    return batch


def run_inference(model_obj, backend_name: str, gray_image: np.ndarray) -> tuple[int, float, np.ndarray]:
    """Returns (predicted_class, confidence_pct, probs[plain, pothole])."""
    batch = preprocess_gray_image(gray_image)
    if backend_name == "tensorflow":
        # Direct call is faster than model.predict() for single-frame real-time inference
        probs = np.asarray(model_obj(batch, training=False), dtype=np.float32).reshape(-1)
    else:
        probs = model_obj.predict_probs(batch)
    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class]) * 100.0
    return pred_class, confidence, probs


def fit_frame_to_box(frame_bgr: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """Resize BGR frame preserving aspect ratio to fit within (max_w, max_h)."""
    h, w = frame_bgr.shape[:2]
    scale = min(max_w / w, max_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    if new_w == w and new_h == h:
        return frame_bgr.copy()
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def annotate_frame(
    frame_bgr: np.ndarray,
    is_pothole: bool | None,
    confidence: float,
    is_live: bool = False,
) -> np.ndarray:
    """Draws clear visual detection banner and indicator onto a BGR frame copy."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    if is_pothole is True:
        bar_color = (38, 38, 220)   # Red in BGR
        status_text = f"POTHOLE DETECTED ({confidence:.1f}%)"
    elif is_pothole is False:
        bar_color = (74, 163, 22)   # Green in BGR
        status_text = f"NO POTHOLE DETECTED ({confidence:.1f}%)"
    else:
        bar_color = (71, 65, 51)    # Slate in BGR
        status_text = "ANALYZING..."

    # Semi-transparent top banner
    overlay = out.copy()
    banner_h = 44
    cv2.rectangle(overlay, (0, 0), (w, banner_h), bar_color, -1)
    cv2.addWeighted(overlay, 0.82, out, 0.18, 0, out)

    cv2.putText(
        out,
        status_text,
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if is_live:
        cv2.circle(out, (w - 68, 22), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            out,
            "LIVE",
            (w - 56, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Subtle outer border matching detection status
    if is_pothole is not None:
        cv2.rectangle(out, (1, 1), (w - 2, h - 2), bar_color, 3)

    return out


# ==============================================================================
# GPS Location & CSV Datasheet Helpers
# ==============================================================================
def _dms_to_decimal(dms, ref: str) -> float:
    """Convert EXIF GPS degrees/minutes/seconds tuple to decimal degrees."""
    def _to_float(val) -> float:
        if isinstance(val, tuple) and len(val) == 2:
            return float(val[0]) / float(val[1])
        return float(val)

    deg = _to_float(dms[0])
    minutes = _to_float(dms[1])
    seconds = _to_float(dms[2])
    decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
    if str(ref).upper() in ("S", "W"):
        decimal = -decimal
    return decimal


def extract_exif_gps(image_path: str) -> dict | None:
    """Extract embedded GPS coordinates from an uploaded photo's EXIF data, if present."""
    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            if not exif:
                return None
            gps_ifd = exif.get_ifd(0x8825) if hasattr(exif, "get_ifd") else None
            if not gps_ifd:
                return None
            gps_tags = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
            lat_dms = gps_tags.get("GPSLatitude")
            lat_ref = gps_tags.get("GPSLatitudeRef")
            lon_dms = gps_tags.get("GPSLongitude")
            lon_ref = gps_tags.get("GPSLongitudeRef")
            if lat_dms and lat_ref and lon_dms and lon_ref:
                lat = _dms_to_decimal(lat_dms, lat_ref)
                lon = _dms_to_decimal(lon_dms, lon_ref)
                return {
                    "lat": round(lat, 8),
                    "lon": round(lon, 8),
                    "accuracy_m": "",
                    "source": "EXIF GPS",
                }
    except Exception:
        return None
    return None


def fetch_windows_location(timeout_sec: int = 8) -> dict | None:
    """Query Windows Location Service (WinRT Geolocator) for live coordinates."""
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
        "} else { Write-Output ('TIMEOUT|' + $g.LocationStatus) }"
    )

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=creationflags,
        )
    except Exception:
        return None

    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if line.startswith("OK|"):
            parts = line.split("|")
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


def ensure_datasheet_exists(csv_path: str = DATASHEET_PATH) -> None:
    """Create the CSV datasheet with headers if it does not already exist."""
    if not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADERS)


def count_datasheet_rows(csv_path: str = DATASHEET_PATH) -> int:
    """Return the number of logged data rows (excluding header)."""
    if not os.path.isfile(csv_path):
        return 0
    try:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        return max(0, len(rows) - 1)
    except Exception:
        return 0


def append_detection_to_datasheet(
    source_name: str,
    pred_class: int,
    confidence: float,
    probs: np.ndarray,
    gps_info: dict | None,
    snapshot_frame_bgr: np.ndarray | None = None,
    csv_path: str = DATASHEET_PATH,
) -> tuple[int, str]:
    """Append one detection record with GPS coordinates and optional snapshot to CSV."""
    ensure_datasheet_exists(csv_path)
    next_id = count_datasheet_rows(csv_path) + 1
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    file_ts = time.strftime("%Y%m%d_%H%M%S")
    prediction_label = "POTHOLE DETECTED" if pred_class == 1 else "NO POTHOLE DETECTED"

    snapshot_rel = ""
    if snapshot_frame_bgr is not None:
        os.makedirs(SNAPSHOTS_DIR, exist_ok=True)
        tag = "pothole" if pred_class == 1 else "plain"
        filename = f"{tag}_{next_id:04d}_{file_ts}.jpg"
        snapshot_abs = os.path.join(SNAPSHOTS_DIR, filename)
        annotated_snap = annotate_frame(
            fit_frame_to_box(snapshot_frame_bgr, DISPLAY_MAX_WIDTH, DISPLAY_MAX_HEIGHT),
            pred_class == 1,
            confidence,
            is_live=(source_name == "Webcam"),
        )
        if cv2.imwrite(snapshot_abs, annotated_snap):
            snapshot_rel = os.path.join("detections", filename)

    if gps_info and gps_info.get("lat") is not None and gps_info.get("lon") is not None:
        lat_val = f"{gps_info['lat']:.8f}"
        lon_val = f"{gps_info['lon']:.8f}"
        acc_val = "" if gps_info.get("accuracy_m") in (None, "") else f"{gps_info['accuracy_m']}"
        loc_src = gps_info.get("source", "Unknown")
        maps_url = f"https://www.google.com/maps?q={lat_val},{lon_val}"
    else:
        lat_val = ""
        lon_val = ""
        acc_val = ""
        loc_src = "Unavailable"
        maps_url = ""

    row = [
        next_id,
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
        snapshot_rel,
    ]
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)
    return next_id, snapshot_rel


# ==============================================================================
# Application State
# ==============================================================================
model = None
model_backend = ""
cap = None
camera_running = False
after_id = None
frame_count = 0
consecutive_read_failures = 0

last_pred_class = None
last_confidence = 0.0
last_probs = np.array([0.5, 0.5], dtype=np.float32)
last_fps_time = 0.0
fps_frame_counter = 0
current_fps = 0.0
last_inference_ms = 0.0

# GPS & Datasheet State
current_gps: dict | None = None
manual_gps_override = False
gps_fetch_in_progress = False
last_gps_refresh_time = 0.0
last_auto_log_time = 0.0
last_annotated_source_frame: np.ndarray | None = None
last_detection_source_name = ""
last_detection_gps: dict | None = None
logged_count = count_datasheet_rows(DATASHEET_PATH)


def _release_camera_handle() -> None:
    """Safety net called on app exit / atexit to always free the webcam."""
    global cap
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
        cap = None


atexit.register(_release_camera_handle)


# ==============================================================================
# Tkinter GUI Setup
# ==============================================================================
main = tk.Tk()
main.title("Pothole Detection System using CNN — Real-Time Webcam & GPS")
main.geometry("1120x780")
main.minsize(980, 720)
main.configure(bg=COLOR_BG)


def log_message(msg: str) -> None:
    timestamp = time.strftime("%H:%M:%S")
    text.config(state=tk.NORMAL)
    text.insert(tk.END, f"[{timestamp}] {msg}\n")
    text.see(tk.END)
    text.config(state=tk.DISABLED)


def update_status_banner(
    title_text: str,
    detail_text: str,
    bg_color: str,
    border_color: str,
    probs: np.ndarray | None = None,
) -> None:
    status_banner.config(bg=bg_color, highlightbackground=border_color)
    status_title_label.config(text=title_text, bg=bg_color)
    status_detail_label.config(text=detail_text, bg=bg_color)
    video_container.config(highlightbackground=border_color)
    draw_confidence_bar(probs)


def draw_confidence_bar(probs: np.ndarray | None) -> None:
    prob_canvas.delete("all")
    width = prob_canvas.winfo_width()
    if width < 50:
        width = 640
    height = 20

    if probs is None:
        prob_canvas.create_rectangle(0, 0, width, height, fill=COLOR_CARD, outline="")
        prob_canvas.create_text(
            width // 2,
            height // 2,
            text="Awaiting prediction...",
            fill=COLOR_MUTED,
            font=("Segoe UI", 9),
        )
        return

    plain_p = float(np.clip(probs[0], 0.0, 1.0))
    pothole_p = float(np.clip(probs[1], 0.0, 1.0))
    split_x = int(width * plain_p)

    # Left segment: Plain (green), Right segment: Pothole (red)
    if split_x > 0:
        prob_canvas.create_rectangle(0, 0, split_x, height, fill=COLOR_CLEAR, outline="")
    if split_x < width:
        prob_canvas.create_rectangle(split_x, 0, width, height, fill=COLOR_POTHOLE, outline="")

    prob_canvas.create_text(
        10,
        height // 2,
        anchor=tk.W,
        text=f"Plain: {plain_p * 100:.1f}%",
        fill="#ffffff",
        font=("Segoe UI", 8, "bold"),
    )
    prob_canvas.create_text(
        width - 10,
        height // 2,
        anchor=tk.E,
        text=f"Pothole: {pothole_p * 100:.1f}%",
        fill="#ffffff",
        font=("Segoe UI", 8, "bold"),
    )


def display_bgr_frame(frame_bgr: np.ndarray) -> None:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(rgb)
    img_tk = ImageTk.PhotoImage(image=img_pil)
    video_label.config(image=img_tk, text="")
    video_label.imgtk = img_tk  # Keep strong reference to prevent GC blanking


def set_camera_indicator(text_value: str, fg_color: str) -> None:
    cam_indicator_label.config(text=text_value, fg=fg_color)


def update_gps_ui() -> None:
    if current_gps and current_gps.get("lat") is not None:
        lat = current_gps["lat"]
        lon = current_gps["lon"]
        acc = current_gps.get("accuracy_m")
        src = current_gps.get("source", "")
        acc_str = f" ±{acc:.0f}m" if isinstance(acc, (int, float)) else ""
        gps_status_label.config(
            text=f"● {lat:.6f}, {lon:.6f}\n   {src}{acc_str}",
            fg="#4ade80",
        )
    elif gps_fetch_in_progress:
        gps_status_label.config(text="● Locating via Windows GPS...", fg="#facc15")
    else:
        gps_status_label.config(text="○ GPS: Unavailable", fg=COLOR_MUTED)
    logged_count_label.config(text=f"Logged rows: {logged_count}  (CSV)")


def request_gps_refresh(force: bool = False) -> None:
    """Refresh GPS coordinates in a background thread so the Tkinter UI stays responsive."""
    global gps_fetch_in_progress, last_gps_refresh_time, manual_gps_override

    if force:
        manual_gps_override = False
    elif manual_gps_override:
        return

    if gps_fetch_in_progress:
        return

    gps_fetch_in_progress = True
    last_gps_refresh_time = time.perf_counter()
    update_gps_ui()

    def _worker() -> None:
        result = fetch_windows_location()
        try:
            main.after(0, lambda: _on_gps_result(result))
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def _on_gps_result(result: dict | None) -> None:
    global gps_fetch_in_progress, current_gps
    gps_fetch_in_progress = False
    if manual_gps_override:
        update_gps_ui()
        return

    if result:
        # Don't downgrade a good Wi-Fi/Satellite fix to a coarse IP fallback (e.g. 50 km)
        if (
            current_gps is not None
            and "IPAddress" in str(result.get("source", ""))
            and "IPAddress" not in str(current_gps.get("source", ""))
        ):
            log_message(
                f"Ignored coarse GPS fallback ({result['source']} ±{result['accuracy_m']}m); "
                f"keeping {current_gps['source']} fix."
            )
            update_gps_ui()
            return

        current_gps = result
        log_message(
            f"GPS updated: {result['lat']:.6f}, {result['lon']:.6f} "
            f"(±{result['accuracy_m']}m, {result['source']})"
        )
    else:
        if current_gps is None:
            log_message("GPS unavailable from Windows Location Service. You can set coordinates manually.")
    update_gps_ui()


def set_manual_gps() -> None:
    """Prompt user for exact latitude,longitude (e.g. copied from Google Maps)."""
    global current_gps, manual_gps_override
    default_val = ""
    if current_gps and current_gps.get("lat") is not None:
        default_val = f"{current_gps['lat']:.6f}, {current_gps['lon']:.6f}"

    raw = simpledialog.askstring(
        "Set Manual GPS Coordinates",
        "Enter exact coordinates as: latitude, longitude\n(Example: 12.722640, 78.359917)\n\n"
        "Tip: Right-click the spot in Google Maps on your phone/PC to copy exact coordinates.",
        initialvalue=default_val,
        parent=main,
    )
    if raw is None or not raw.strip():
        return

    try:
        parts = [p.strip() for p in raw.replace(";", ",").split(",")]
        if len(parts) != 2:
            raise ValueError("Expected two numbers separated by a comma.")
        lat = float(parts[0])
        lon = float(parts[1])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise ValueError("Latitude must be in [-90, 90] and longitude in [-180, 180].")
    except ValueError as err:
        messagebox.showerror("Invalid Coordinates", f"Could not parse coordinates:\n{err}")
        return

    current_gps = {
        "lat": round(lat, 8),
        "lon": round(lon, 8),
        "accuracy_m": "",
        "source": "Manual",
    }
    manual_gps_override = True
    update_gps_ui()
    log_message(f"Manual GPS set: {lat:.6f}, {lon:.6f}")


def log_current_detection(is_auto: bool = False) -> None:
    """Save the latest detection + GPS coordinates + snapshot to pothole_detections.csv."""
    global logged_count, last_auto_log_time

    if last_pred_class is None:
        if not is_auto:
            messagebox.showinfo(
                "No Detection Yet",
                "Start the camera or upload a test image before logging a detection.",
            )
        return

    gps_to_use = last_detection_gps if last_detection_source_name == "Uploaded Image" and last_detection_gps else current_gps
    try:
        row_id, snap_path = append_detection_to_datasheet(
            source_name=last_detection_source_name or "Webcam",
            pred_class=last_pred_class,
            confidence=last_confidence,
            probs=last_probs,
            gps_info=gps_to_use,
            snapshot_frame_bgr=last_annotated_source_frame,
        )
    except Exception as err:
        if not is_auto:
            messagebox.showerror("Datasheet Error", f"Failed to write to CSV datasheet:\n{err}")
        log_message(f"DATASHEET ERROR: {err}")
        return

    logged_count = count_datasheet_rows(DATASHEET_PATH)
    last_auto_log_time = time.perf_counter()
    update_gps_ui()

    coord_text = (
        f"{gps_to_use['lat']:.6f}, {gps_to_use['lon']:.6f} ({gps_to_use['source']})"
        if gps_to_use and gps_to_use.get("lat") is not None
        else "No GPS"
    )
    tag = "POTHOLE" if last_pred_class == 1 else "NO POTHOLE"
    prefix = "Auto-logged" if is_auto else "Logged"
    log_message(f"{prefix} #{row_id}: {tag} ({last_confidence:.1f}%) | {coord_text} | {snap_path}")


def open_datasheet() -> None:
    """Open pothole_detections.csv in Excel or the system default CSV viewer."""
    ensure_datasheet_exists(DATASHEET_PATH)
    try:
        if os.name == "nt":
            os.startfile(DATASHEET_PATH)
        else:
            subprocess.Popen(["xdg-open", DATASHEET_PATH])
        log_message(f"Opened datasheet: {DATASHEET_PATH}")
    except Exception as err:
        messagebox.showerror("Open Datasheet Error", f"Could not open {DATASHEET_PATH}:\n{err}")


def load_cnn_model(force_message: bool = False) -> bool:
    """Loads sample.h5 once and caches it. Never reloads unnecessarily."""
    global model, model_backend

    if model is not None:
        if force_message:
            log_message(f"CNN model already loaded ({model_backend}) — reusing cached instance.")
        return True

    if not os.path.isfile(MODEL_PATH):
        err = f"Model file not found at:\n{MODEL_PATH}"
        log_message(f"ERROR: {err}")
        model_status_label.config(text="● Model: Missing sample.h5", fg="#f87171")
        messagebox.showerror("Model Not Found", err)
        return False

    log_message(f"Loading existing CNN model: {os.path.basename(MODEL_PATH)} ...")
    main.update_idletasks()

    # 1. Primary path: TensorFlow/Keras
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        from tensorflow.keras.models import load_model as tf_load_model

        model = tf_load_model(MODEL_PATH, compile=False)
        model_backend = "tensorflow"
        model_status_label.config(text="● Model: Loaded (TensorFlow/Keras)", fg="#4ade80")
        log_message("CNN model loaded via TensorFlow/Keras (compile=False).")
        log_message(f"Input: ({MODEL_INPUT_SIZE}, {MODEL_INPUT_SIZE}, 1) grayscale raw [0-255] | Classes: 0=Plain, 1=Pothole")
        return True
    except (ImportError, OSError) as tf_err:
        reason = str(tf_err).splitlines()[0]
        log_message(f"TensorFlow unavailable ({reason}). Falling back to exact h5py+NumPy runtime for sample.h5...")

    # 2. Fallback path: Exact sample.h5 weights & Sequential graph via h5py + NumPy
    try:
        model = H5SequentialModel.from_h5(MODEL_PATH)
        model_backend = "numpy-h5"
        model_status_label.config(text="● Model: Loaded (sample.h5 · NumPy)", fg="#4ade80")
        log_message("Exact sample.h5 architecture & weights loaded via h5py + NumPy.")
        log_message(f"Input: ({MODEL_INPUT_SIZE}, {MODEL_INPUT_SIZE}, 1) grayscale raw [0-255] | Classes: 0=Plain, 1=Pothole")
        return True
    except Exception as err:
        log_message(f"ERROR loading sample.h5: {err}")
        model_status_label.config(text="● Model: Load failed", fg="#f87171")
        messagebox.showerror("Model Load Error", f"Failed to load sample.h5:\n\n{err}")
        return False


def upload_dataset() -> None:
    folder = filedialog.askdirectory(initialdir=BASE_DIR, title="Select Pothole Dataset Folder")
    if not folder:
        return
    name = os.path.basename(folder)
    dataset_label.config(text=f"Dataset: {name}")
    log_message(f"Dataset folder selected: {folder}")


def load_model_button_action() -> None:
    load_cnn_model(force_message=True)


def classify_uploaded_image() -> None:
    """Preserves original image-upload detection feature using the exact same preprocessing & model."""
    if not load_cnn_model():
        return

    initial_dir = os.path.join(BASE_DIR, "sampleImages")
    if not os.path.isdir(initial_dir):
        initial_dir = BASE_DIR

    filename = filedialog.askopenfilename(
        initialdir=initial_dir,
        title="Select Test Image for Pothole Detection",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("All files", "*.*"),
        ],
    )
    if not filename:
        return

    # Stop live webcam feed so the uploaded image stays clearly visible
    if camera_running:
        stop_camera(silent=True)
        log_message("Paused live webcam to display uploaded image result.")

    gray_img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
    color_img = cv2.imread(filename, cv2.IMREAD_COLOR)
    if gray_img is None or color_img is None:
        err = f"Could not read the selected image:\n{filename}"
        log_message(f"ERROR: {err}")
        messagebox.showerror("Image Read Error", err)
        return

    global last_pred_class, last_confidence, last_probs
    global last_annotated_source_frame, last_detection_source_name, last_detection_gps

    t0 = time.perf_counter()
    pred_class, confidence, probs = run_inference(model, model_backend, gray_img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    is_pothole = pred_class == 1

    # Prefer exact EXIF GPS embedded in uploaded photo; fallback to active GPS
    exif_gps = extract_exif_gps(filename)
    img_gps = exif_gps if exif_gps is not None else current_gps

    last_pred_class = pred_class
    last_confidence = confidence
    last_probs = probs
    last_annotated_source_frame = color_img.copy()
    last_detection_source_name = "Uploaded Image"
    last_detection_gps = img_gps

    gps_note = (
        f"GPS: {img_gps['lat']:.6f}, {img_gps['lon']:.6f} ({img_gps['source']})"
        if img_gps and img_gps.get("lat") is not None
        else "GPS: Unavailable"
    )

    if is_pothole:
        update_status_banner(
            "⚠  POTHOLE DETECTED",
            f"Image: {os.path.basename(filename)}  |  Confidence: {confidence:.1f}%  |  {gps_note}",
            COLOR_POTHOLE_BG,
            COLOR_POTHOLE,
            probs,
        )
        log_message(f"Uploaded '{os.path.basename(filename)}' -> POTHOLE DETECTED ({confidence:.1f}%, {elapsed_ms:.1f} ms) | {gps_note}")
    else:
        update_status_banner(
            "✓  NO POTHOLE DETECTED",
            f"Image: {os.path.basename(filename)}  |  Confidence: {confidence:.1f}%  |  {gps_note}",
            COLOR_CLEAR_BG,
            COLOR_CLEAR,
            probs,
        )
        log_message(f"Uploaded '{os.path.basename(filename)}' -> NO POTHOLE DETECTED ({confidence:.1f}%, {elapsed_ms:.1f} ms) | {gps_note}")

    if is_pothole and auto_log_var.get():
        log_current_detection(is_auto=True)

    display_img = fit_frame_to_box(color_img, DISPLAY_MAX_WIDTH, DISPLAY_MAX_HEIGHT)
    annotated = annotate_frame(display_img, is_pothole, confidence, is_live=False)
    display_bgr_frame(annotated)


def _open_camera_capture() -> cv2.VideoCapture:
    """Opens laptop webcam via VideoCapture(0) with graceful Windows DSHOW fallback."""
    capture = cv2.VideoCapture(CAMERA_INDEX)
    if capture is not None and capture.isOpened():
        return capture

    if capture is not None:
        capture.release()

    # Fallback on Windows if default MSMF backend fails to open index 0
    if os.name == "nt":
        capture = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    return capture


def start_camera() -> None:
    global cap, camera_running, frame_count, consecutive_read_failures
    global last_pred_class, last_confidence, last_probs
    global last_fps_time, fps_frame_counter, current_fps

    if camera_running:
        return

    if not load_cnn_model():
        return

    set_camera_indicator("● OPENING...", "#facc15")
    update_status_banner(
        "INITIALIZING CAMERA...",
        "Opening webcam VideoCapture(0)...",
        COLOR_CARD,
        COLOR_BORDER_IDLE,
        None,
    )
    main.update_idletasks()

    try:
        cap = _open_camera_capture()
    except Exception as err:
        cap = None
        msg = (
            f"Failed to access webcam (VideoCapture({CAMERA_INDEX})):\n{err}\n\n"
            "Troubleshooting:\n"
            "• Confirm your webcam is connected and enabled.\n"
            "• Close other apps using the camera (Zoom, Teams, Camera).\n"
            "• Check Windows Settings → Privacy & security → Camera."
        )
        log_message(f"CAMERA ERROR: {err}")
        set_camera_indicator("● ERROR", "#f87171")
        update_status_banner("CAMERA ERROR", "Could not initialize webcam.", COLOR_WARN_BG, COLOR_WARN, None)
        messagebox.showerror("Camera Access Error", msg)
        return

    if cap is None or not cap.isOpened():
        _release_camera_handle()
        msg = (
            f"Unable to open webcam (VideoCapture({CAMERA_INDEX})).\n\n"
            "Troubleshooting:\n"
            "• Confirm your webcam is connected and not disabled.\n"
            "• Close other apps using the camera (Zoom, Teams, Browser).\n"
            "• Check Windows Settings → Privacy & security → Camera."
        )
        log_message(f"CAMERA ERROR: VideoCapture({CAMERA_INDEX}) could not be opened.")
        set_camera_indicator("● ERROR", "#f87171")
        update_status_banner(
            "CAMERA ACCESS DENIED / UNAVAILABLE",
            f"VideoCapture({CAMERA_INDEX}) failed to open. Check permissions and connections.",
            COLOR_WARN_BG,
            COLOR_WARN,
            None,
        )
        messagebox.showerror("Camera Access Error", msg)
        return

    camera_running = True
    frame_count = 0
    consecutive_read_failures = 0
    last_pred_class = None
    last_confidence = 0.0
    last_probs = np.array([0.5, 0.5], dtype=np.float32)
    last_fps_time = time.perf_counter()
    fps_frame_counter = 0
    current_fps = 0.0

    start_cam_btn.config(state=tk.DISABLED)
    stop_cam_btn.config(state=tk.NORMAL)
    set_camera_indicator("● LIVE", "#4ade80")
    log_message(f"Webcam started (VideoCapture({CAMERA_INDEX})). Inference every {INFERENCE_EVERY_N_FRAMES} frames.")

    update_webcam_frame()


def stop_camera(silent: bool = False, error_message: str | None = None) -> None:
    global camera_running, after_id

    if after_id is not None:
        try:
            main.after_cancel(after_id)
        except Exception:
            pass
        after_id = None

    was_running = camera_running or cap is not None
    camera_running = False
    _release_camera_handle()

    start_cam_btn.config(state=tk.NORMAL)
    stop_cam_btn.config(state=tk.DISABLED)

    if error_message:
        set_camera_indicator("● ERROR", "#f87171")
        update_status_banner("CAMERA ERROR", error_message, COLOR_WARN_BG, COLOR_WARN, None)
        fps_label.config(text="FPS: --  |  Inference: --")
        log_message(f"CAMERA STOPPED (ERROR): {error_message}")
        messagebox.showerror("Camera Stream Error", error_message)
    elif not silent:
        set_camera_indicator("○ OFF", COLOR_MUTED)
        update_status_banner(
            "CAMERA STOPPED",
            'Click "Start Camera" for live detection or upload a test image.',
            COLOR_CARD,
            COLOR_BORDER_IDLE,
            None,
        )
        fps_label.config(text="FPS: --  |  Inference: --")
        video_label.config(
            image="",
            text='Camera feed stopped.\n\nClick "Start Camera" or "Upload Test Image & Detect Pothole".',
        )
        video_label.imgtk = None
        if was_running:
            log_message("Webcam stopped and released cleanly.")


def update_webcam_frame() -> None:
    """Tkinter after()-driven live capture + throttled CNN inference loop."""
    global after_id, frame_count, consecutive_read_failures
    global last_pred_class, last_confidence, last_probs
    global last_fps_time, fps_frame_counter, current_fps, last_inference_ms
    global last_annotated_source_frame, last_detection_source_name, last_detection_gps

    if not camera_running or cap is None:
        return

    try:
        ret, frame = cap.read()
    except Exception as err:
        stop_camera(error_message=f"Error reading from webcam: {err}")
        return

    if not ret or frame is None:
        consecutive_read_failures += 1
        if consecutive_read_failures >= MAX_CONSECUTIVE_READ_FAILURES:
            stop_camera(
                error_message="Lost webcam feed after multiple failed frame reads. Camera has been released."
            )
            return
        after_id = main.after(FRAME_INTERVAL_MS, update_webcam_frame)
        return

    consecutive_read_failures = 0
    frame_count += 1
    fps_frame_counter += 1
    last_annotated_source_frame = frame
    last_detection_source_name = "Webcam"
    last_detection_gps = current_gps

    # Periodically refresh live Windows GPS while camera is active (non-blocking)
    now = time.perf_counter()
    if not manual_gps_override and (now - last_gps_refresh_time) >= GPS_REFRESH_INTERVAL_SEC:
        request_gps_refresh(force=False)

    # Run CNN inference on first frame and then every Nth frame to prevent UI lag
    if frame_count == 1 or (frame_count % INFERENCE_EVERY_N_FRAMES == 0):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        pred_class, confidence, probs = run_inference(model, model_backend, gray)
        last_inference_ms = (time.perf_counter() - t0) * 1000.0
        last_pred_class = pred_class
        last_confidence = confidence
        last_probs = probs

        gps_brief = (
            f"GPS: {current_gps['lat']:.5f}, {current_gps['lon']:.5f}"
            if current_gps and current_gps.get("lat") is not None
            else "GPS: --"
        )

        if pred_class == 1:
            update_status_banner(
                "⚠  POTHOLE DETECTED",
                f"Live Webcam  |  Confidence: {confidence:.1f}%  |  {gps_brief}",
                COLOR_POTHOLE_BG,
                COLOR_POTHOLE,
                probs,
            )
            if auto_log_var.get() and (time.perf_counter() - last_auto_log_time) >= AUTO_LOG_COOLDOWN_SEC:
                log_current_detection(is_auto=True)
        else:
            update_status_banner(
                "✓  NO POTHOLE DETECTED",
                f"Live Webcam  |  Confidence: {confidence:.1f}%  |  {gps_brief}",
                COLOR_CLEAR_BG,
                COLOR_CLEAR,
                probs,
            )

    # Calculate rolling FPS every ~0.5s
    now = time.perf_counter()
    dt = now - last_fps_time
    if dt >= 0.5:
        current_fps = fps_frame_counter / dt
        fps_frame_counter = 0
        last_fps_time = now
        fps_label.config(
            text=f"FPS: {current_fps:.1f}  |  Inference: {last_inference_ms:.1f} ms (1/{INFERENCE_EVERY_N_FRAMES} frames)"
        )

    is_pothole = None if last_pred_class is None else (last_pred_class == 1)
    display_frame = fit_frame_to_box(frame, DISPLAY_MAX_WIDTH, DISPLAY_MAX_HEIGHT)
    annotated = annotate_frame(display_frame, is_pothole, last_confidence, is_live=True)
    display_bgr_frame(annotated)

    # Schedule next UI update without blocking Tkinter event loop
    after_id = main.after(FRAME_INTERVAL_MS, update_webcam_frame)


def close() -> None:
    stop_camera(silent=True)
    main.destroy()


main.protocol("WM_DELETE_WINDOW", close)

# ==============================================================================
# Build Layout
# ==============================================================================
# Header
header = tk.Frame(main, bg=COLOR_PANEL, height=64)
header.pack(fill=tk.X, side=tk.TOP)
header.pack_propagate(False)

tk.Label(
    header,
    text="Pothole Detection System using CNN",
    bg=COLOR_PANEL,
    fg=COLOR_TEXT,
    font=("Segoe UI", 17, "bold"),
).pack(anchor=tk.W, padx=20, pady=(8, 0))

tk.Label(
    header,
    text="Approach A: Real-Time Webcam & Image Classification  ·  Model: sample.h5 (100×100 Grayscale, Raw 0–255)",
    bg=COLOR_PANEL,
    fg=COLOR_MUTED,
    font=("Segoe UI", 9),
).pack(anchor=tk.W, padx=20, pady=(0, 6))

# Main Content Area
content = tk.Frame(main, bg=COLOR_BG)
content.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

# Left Sidebar Controls
sidebar = tk.Frame(content, bg=COLOR_PANEL, width=290)
sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 14))
sidebar.pack_propagate(False)

# Model Info Card
model_card = tk.Frame(sidebar, bg=COLOR_CARD, padx=10, pady=7)
model_card.pack(fill=tk.X, padx=14, pady=(10, 6))

tk.Label(
    model_card,
    text="MODEL & CAMERA STATUS",
    bg=COLOR_CARD,
    fg=COLOR_MUTED,
    font=("Segoe UI", 8, "bold"),
).pack(anchor=tk.W)

model_status_label = tk.Label(
    model_card,
    text="● Model: Initializing...",
    bg=COLOR_CARD,
    fg="#facc15",
    font=("Segoe UI", 9, "bold"),
)
model_status_label.pack(anchor=tk.W, pady=(6, 2))

cam_row = tk.Frame(model_card, bg=COLOR_CARD)
cam_row.pack(fill=tk.X, pady=(2, 2))
tk.Label(cam_row, text="Webcam:", bg=COLOR_CARD, fg=COLOR_TEXT, font=("Segoe UI", 9)).pack(side=tk.LEFT)
cam_indicator_label = tk.Label(
    cam_row,
    text="○ OFF",
    bg=COLOR_CARD,
    fg=COLOR_MUTED,
    font=("Segoe UI", 9, "bold"),
)
cam_indicator_label.pack(side=tk.LEFT, padx=(6, 0))

tk.Label(
    model_card,
    text="Class 0: Plain (No Pothole)\nClass 1: Pothole Detected",
    bg=COLOR_CARD,
    fg=COLOR_MUTED,
    font=("Segoe UI", 8),
    justify=tk.LEFT,
).pack(anchor=tk.W, pady=(6, 0))

# Webcam Controls Section
tk.Label(
    sidebar,
    text="REAL-TIME WEBCAM",
    bg=COLOR_PANEL,
    fg=COLOR_MUTED,
    font=("Segoe UI", 8, "bold"),
).pack(anchor=tk.W, padx=14, pady=(8, 4))

start_cam_btn = tk.Button(
    sidebar,
    text="▶  Start Camera",
    command=start_camera,
    bg=COLOR_BTN_START,
    fg="#ffffff",
    activebackground="#15803d",
    activeforeground="#ffffff",
    relief=tk.FLAT,
    font=("Segoe UI", 10, "bold"),
    pady=6,
    cursor="hand2",
)
start_cam_btn.pack(fill=tk.X, padx=14, pady=2)

stop_cam_btn = tk.Button(
    sidebar,
    text="■  Stop Camera",
    command=stop_camera,
    bg=COLOR_BTN_STOP,
    fg="#ffffff",
    activebackground="#b91c1c",
    activeforeground="#ffffff",
    disabledforeground="#fca5a5",
    relief=tk.FLAT,
    font=("Segoe UI", 10, "bold"),
    pady=6,
    state=tk.DISABLED,
    cursor="hand2",
)
stop_cam_btn.pack(fill=tk.X, padx=14, pady=2)

# Divider
tk.Frame(sidebar, bg=COLOR_BORDER_IDLE, height=1).pack(fill=tk.X, padx=14, pady=8)

# GPS & Datasheet Section
tk.Label(
    sidebar,
    text="GPS & DATASHEET LOGGING",
    bg=COLOR_PANEL,
    fg=COLOR_MUTED,
    font=("Segoe UI", 8, "bold"),
).pack(anchor=tk.W, padx=14, pady=(0, 3))

gps_card = tk.Frame(sidebar, bg=COLOR_CARD, padx=10, pady=7)
gps_card.pack(fill=tk.X, padx=14, pady=(0, 5))

gps_status_label = tk.Label(
    gps_card,
    text="● Locating via Windows GPS...",
    bg=COLOR_CARD,
    fg="#facc15",
    font=("Segoe UI", 8, "bold"),
    justify=tk.LEFT,
)
gps_status_label.pack(anchor=tk.W)

logged_count_label = tk.Label(
    gps_card,
    text=f"Logged rows: {logged_count}  (CSV)",
    bg=COLOR_CARD,
    fg=COLOR_MUTED,
    font=("Segoe UI", 8),
)
logged_count_label.pack(anchor=tk.W, pady=(2, 0))

gps_btn_row = tk.Frame(sidebar, bg=COLOR_PANEL)
gps_btn_row.pack(fill=tk.X, padx=14, pady=2)

tk.Button(
    gps_btn_row,
    text="Refresh GPS",
    command=lambda: request_gps_refresh(force=True),
    bg=COLOR_BTN_NEUTRAL,
    fg=COLOR_TEXT,
    activebackground="#475569",
    activeforeground=COLOR_TEXT,
    relief=tk.FLAT,
    font=("Segoe UI", 8, "bold"),
    pady=5,
    cursor="hand2",
).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))

tk.Button(
    gps_btn_row,
    text="Manual GPS",
    command=set_manual_gps,
    bg=COLOR_BTN_NEUTRAL,
    fg=COLOR_TEXT,
    activebackground="#475569",
    activeforeground=COLOR_TEXT,
    relief=tk.FLAT,
    font=("Segoe UI", 8, "bold"),
    pady=5,
    cursor="hand2",
).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

auto_log_var = tk.BooleanVar(value=False)
tk.Checkbutton(
    sidebar,
    text="Auto-log potholes (5s cooldown)",
    variable=auto_log_var,
    bg=COLOR_PANEL,
    fg=COLOR_TEXT,
    selectcolor=COLOR_CARD,
    activebackground=COLOR_PANEL,
    activeforeground=COLOR_TEXT,
    font=("Segoe UI", 8),
).pack(anchor=tk.W, padx=14, pady=(2, 2))

log_btn_row = tk.Frame(sidebar, bg=COLOR_PANEL)
log_btn_row.pack(fill=tk.X, padx=14, pady=2)

tk.Button(
    log_btn_row,
    text="Log Detection",
    command=lambda: log_current_detection(is_auto=False),
    bg="#0d9488",
    fg="#ffffff",
    activebackground="#0f766e",
    activeforeground="#ffffff",
    relief=tk.FLAT,
    font=("Segoe UI", 8, "bold"),
    pady=6,
    cursor="hand2",
).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))

tk.Button(
    log_btn_row,
    text="Open Datasheet",
    command=open_datasheet,
    bg="#4f46e5",
    fg="#ffffff",
    activebackground="#4338ca",
    activeforeground="#ffffff",
    relief=tk.FLAT,
    font=("Segoe UI", 8, "bold"),
    pady=6,
    cursor="hand2",
).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

# Divider
tk.Frame(sidebar, bg=COLOR_BORDER_IDLE, height=1).pack(fill=tk.X, padx=14, pady=8)

# Original Features Section
tk.Label(
    sidebar,
    text="IMAGE & MODEL TOOLS",
    bg=COLOR_PANEL,
    fg=COLOR_MUTED,
    font=("Segoe UI", 8, "bold"),
).pack(anchor=tk.W, padx=14, pady=(0, 3))

upload_img_btn = tk.Button(
    sidebar,
    text="Upload Test Image & Detect",
    command=classify_uploaded_image,
    bg=COLOR_BTN_PRIMARY,
    fg="#ffffff",
    activebackground="#1d4ed8",
    activeforeground="#ffffff",
    relief=tk.FLAT,
    font=("Segoe UI", 9, "bold"),
    pady=5,
    cursor="hand2",
)
upload_img_btn.pack(fill=tk.X, padx=14, pady=2)

load_model_btn = tk.Button(
    sidebar,
    text="Load CNN Model (sample.h5)",
    command=load_model_button_action,
    bg=COLOR_BTN_NEUTRAL,
    fg=COLOR_TEXT,
    activebackground="#475569",
    activeforeground=COLOR_TEXT,
    relief=tk.FLAT,
    font=("Segoe UI", 9, "bold"),
    pady=4,
    cursor="hand2",
)
load_model_btn.pack(fill=tk.X, padx=14, pady=2)

upload_ds_btn = tk.Button(
    sidebar,
    text="Upload Pothole Dataset",
    command=upload_dataset,
    bg=COLOR_BTN_NEUTRAL,
    fg=COLOR_TEXT,
    activebackground="#475569",
    activeforeground=COLOR_TEXT,
    relief=tk.FLAT,
    font=("Segoe UI", 9, "bold"),
    pady=4,
    cursor="hand2",
)
upload_ds_btn.pack(fill=tk.X, padx=14, pady=2)

dataset_label = tk.Label(
    sidebar,
    text="Dataset: (none selected)",
    bg=COLOR_PANEL,
    fg=COLOR_MUTED,
    font=("Segoe UI", 8),
    wraplength=255,
    justify=tk.LEFT,
)
dataset_label.pack(anchor=tk.W, padx=14, pady=(2, 2))

fps_label = tk.Label(
    sidebar,
    text="FPS: --  |  Inference: --",
    bg=COLOR_PANEL,
    fg=COLOR_MUTED,
    font=("Segoe UI", 8),
)
fps_label.pack(anchor=tk.W, padx=14, pady=(0, 2))

exit_btn = tk.Button(
    sidebar,
    text="Exit",
    command=close,
    bg="#334155",
    fg="#f8fafc",
    activebackground="#475569",
    activeforeground="#ffffff",
    relief=tk.FLAT,
    font=("Segoe UI", 9, "bold"),
    pady=5,
    cursor="hand2",
)
exit_btn.pack(side=tk.BOTTOM, fill=tk.X, padx=14, pady=10)

# Right Display Area
right_panel = tk.Frame(content, bg=COLOR_BG)
right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

# Prominent Detection Status Banner
status_banner = tk.Frame(
    right_panel,
    bg=COLOR_CARD,
    highlightthickness=2,
    highlightbackground=COLOR_BORDER_IDLE,
    padx=16,
    pady=10,
)
status_banner.pack(fill=tk.X, pady=(0, 6))

status_title_label = tk.Label(
    status_banner,
    text="READY",
    bg=COLOR_CARD,
    fg="#ffffff",
    font=("Segoe UI", 16, "bold"),
)
status_title_label.pack(anchor=tk.W)

status_detail_label = tk.Label(
    status_banner,
    text='Click "Start Camera" for live webcam detection or upload a test image.',
    bg=COLOR_CARD,
    fg="#e2e8f0",
    font=("Segoe UI", 9),
)
status_detail_label.pack(anchor=tk.W, pady=(2, 0))

# Confidence Bar
prob_canvas = tk.Canvas(right_panel, height=20, bg=COLOR_CARD, highlightthickness=0)
prob_canvas.pack(fill=tk.X, pady=(0, 8))
prob_canvas.bind("<Configure>", lambda _e: draw_confidence_bar(last_probs if last_pred_class is not None else None))

# Video / Image Feed Container
video_container = tk.Frame(
    right_panel,
    bg="#020617",
    highlightthickness=3,
    highlightbackground=COLOR_BORDER_IDLE,
)
video_container.pack(fill=tk.BOTH, expand=True)

video_label = tk.Label(
    video_container,
    bg="#020617",
    fg=COLOR_MUTED,
    text='No active camera feed.\n\nClick "Start Camera" or "Upload Test Image & Detect".',
    font=("Segoe UI", 12),
    justify=tk.CENTER,
)
video_label.pack(fill=tk.BOTH, expand=True)

# Bottom Activity Log
log_frame = tk.Frame(right_panel, bg=COLOR_PANEL)
log_frame.pack(fill=tk.X, pady=(10, 0))

tk.Label(
    log_frame,
    text="ACTIVITY LOG",
    bg=COLOR_PANEL,
    fg=COLOR_MUTED,
    font=("Segoe UI", 8, "bold"),
).pack(anchor=tk.W, padx=8, pady=(4, 2))

log_inner = tk.Frame(log_frame, bg=COLOR_PANEL)
log_inner.pack(fill=tk.X, padx=8, pady=(0, 6))

text = tk.Text(
    log_inner,
    height=6,
    bg="#0f172a",
    fg="#cbd5e1",
    insertbackground="#ffffff",
    font=("Consolas", 9),
    relief=tk.FLAT,
    state=tk.DISABLED,
)
scrollbar = tk.Scrollbar(log_inner, command=text.yview)
text.configure(yscrollcommand=scrollbar.set)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

# Auto-load sample.h5 once shortly after window renders so startup feels instant
log_message("Application started.")
draw_confidence_bar(None)
ensure_datasheet_exists(DATASHEET_PATH)
update_gps_ui()
main.after(150, load_cnn_model)
main.after(300, lambda: request_gps_refresh(force=False))

main.mainloop()
