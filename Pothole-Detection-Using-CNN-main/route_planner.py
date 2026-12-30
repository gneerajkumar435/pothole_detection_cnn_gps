"""Smart & Safe Route Recommendation Engine for PATHGUARD AI.

Integrates cleanly with the existing Flask `web_app.py` without modifying any
CNN detection logic. Reads:
  1. Real pothole detections from `pothole_detections.csv` (clustered to remove
     stationary duplicates, excluding coarse >2 km IP-fallback entries).
  2. Clearly labelled demonstration points from `data/sample_potholes.json`.
  3. Future ESP32-CAM + NEO-6M GPS detections stored in `data/esp32_potholes.json`
     via `POST /api/potholes/ingest`.
"""

import csv
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
_TMP_CSV = os.path.join("/tmp", "pathguard_data", "pothole_detections.csv")
CSV_PATH = _TMP_CSV if (IS_VERCEL and os.path.isfile(_TMP_CSV)) else os.path.join(BASE_DIR, "pothole_detections.csv")
SAMPLE_DATA_PATH = os.path.join(BASE_DIR, "data", "sample_potholes.json")
ESP32_DATA_PATH = (
    os.path.join("/tmp", "pathguard_data", "esp32_potholes.json")
    if IS_VERCEL
    else os.path.join(BASE_DIR, "data", "esp32_potholes.json")
)

# Configurable external endpoints & keys (kept outside source code)
OSRM_BASE_URL = os.environ.get("OSRM_BASE_URL", "https://router.project-osrm.org").rstrip("/")
NOMINATIM_URL = os.environ.get("NOMINATIM_URL", "https://nominatim.openstreetmap.org").rstrip("/")
INGEST_API_KEY = os.environ.get("PATHGUARD_INGEST_KEY", "")

SEVERITY_WEIGHTS = {"low": 1.0, "medium": 2.0, "high": 3.0}
EARTH_RADIUS_M = 6371000.0
esp32_lock = threading.Lock()


# ==============================================================================
# Geospatial Math Helpers (pure Python — zero extra dependencies)
# ==============================================================================
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points in meters."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def point_to_segment_distance_m(
    plat: float,
    plon: float,
    alat: float,
    alon: float,
    blat: float,
    blon: float,
) -> float:
    """Approximate shortest distance in meters from point P to segment AB using local equirectangular projection."""
    ref_lat = math.radians((alat + blat) * 0.5)
    cos_lat = math.cos(ref_lat)
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * max(cos_lat, 1e-6)

    px, py = (plon - alon) * m_per_deg_lon, (plat - alat) * m_per_deg_lat
    bx, by = (blon - alon) * m_per_deg_lon, (blat - alat) * m_per_deg_lat
    seg_len_sq = bx * bx + by * by
    if seg_len_sq <= 1e-9:
        return math.hypot(px, py)
    t = max(0.0, min(1.0, (px * bx + py * by) / seg_len_sq))
    cx, cy = t * bx, t * by
    return math.hypot(px - cx, py - cy)


def min_distance_to_polyline_m(lat: float, lon: float, coords_latlon: list[list[float]]) -> float:
    """Minimum distance in meters from a point to a route polyline [[lat, lon], ...]."""
    if not coords_latlon:
        return float("inf")
    if len(coords_latlon) == 1:
        return haversine_m(lat, lon, coords_latlon[0][0], coords_latlon[0][1])

    best = float("inf")
    # Fast bounding-box pre-skip for long routes
    for i in range(len(coords_latlon) - 1):
        a = coords_latlon[i]
        b = coords_latlon[i + 1]
        if abs(lat - a[0]) > 0.02 and abs(lat - b[0]) > 0.02:
            continue
        if abs(lon - a[1]) > 0.02 and abs(lon - b[1]) > 0.02:
            continue
        d = point_to_segment_distance_m(lat, lon, a[0], a[1], b[0], b[1])
        if d < best:
            best = d
    return best


def infer_severity(confidence_pct: float) -> str:
    if confidence_pct >= 88.0:
        return "high"
    if confidence_pct >= 72.0:
        return "medium"
    return "low"


# ==============================================================================
# Unified Pothole Data Loaders (Real CSV + Sample Demo + Future ESP32-CAM)
# ==============================================================================
def load_real_csv_potholes(csv_path: str | None = None, cluster_radius_m: float = 35.0) -> list[dict]:
    """Load real pothole detections from pothole_detections.csv with GPS filtering & clustering."""
    if csv_path is None:
        csv_path = _TMP_CSV if (IS_VERCEL and os.path.isfile(_TMP_CSV)) else CSV_PATH
    if not os.path.isfile(csv_path):
        return []

    raw_points: list[dict] = []
    try:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("Prediction") != "POTHOLE DETECTED":
                    continue
                lat_s = (row.get("Latitude") or "").strip()
                lon_s = (row.get("Longitude") or "").strip()
                if not lat_s or not lon_s:
                    continue
                loc_src = (row.get("Location Source") or "").strip()
                acc_s = (row.get("Accuracy (m)") or "").strip()
                try:
                    lat, lon = float(lat_s), float(lon_s)
                    conf = float(row.get("Confidence (%)") or 0.0)
                    acc_m = float(acc_s) if acc_s else None
                except ValueError:
                    continue

                # Skip coarse IP-address fallbacks (>2 km error) unsuitable for road matching
                if "IPAddress" in loc_src or (acc_m is not None and acc_m > 2000.0):
                    continue
                if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                    continue

                raw_points.append({
                    "id": f"CSV-{row.get('ID', '')}",
                    "lat": lat,
                    "lon": lon,
                    "confidence": conf,
                    "accuracy_m": acc_m,
                    "location_source": loc_src or "CSV",
                    "timestamp": row.get("Timestamp", ""),
                    "snapshot": (row.get("Snapshot") or "").replace("\\", "/"),
                })
    except Exception:
        return []

    # Cluster nearby stationary detections (e.g. repeated webcam logs at one desk)
    clusters: list[dict] = []
    for pt in raw_points:
        matched = None
        for cl in clusters:
            if haversine_m(pt["lat"], pt["lon"], cl["lat"], cl["lon"]) <= cluster_radius_m:
                matched = cl
                break
        if matched is None:
            clusters.append({
                "id": pt["id"],
                "lat": pt["lat"],
                "lon": pt["lon"],
                "max_conf": pt["confidence"],
                "sum_conf": pt["confidence"],
                "detection_count": 1,
                "accuracy_m": pt["accuracy_m"],
                "location_source": pt["location_source"],
                "timestamp": pt["timestamp"],
                "snapshot": pt["snapshot"],
            })
        else:
            n = matched["detection_count"] + 1
            matched["lat"] = (matched["lat"] * matched["detection_count"] + pt["lat"]) / n
            matched["lon"] = (matched["lon"] * matched["detection_count"] + pt["lon"]) / n
            matched["detection_count"] = n
            matched["sum_conf"] += pt["confidence"]
            matched["max_conf"] = max(matched["max_conf"], pt["confidence"])
            if pt["snapshot"]:
                matched["snapshot"] = pt["snapshot"]
            if pt["timestamp"]:
                matched["timestamp"] = pt["timestamp"]

    records: list[dict] = []
    for cl in clusters:
        avg_conf = round(cl["sum_conf"] / cl["detection_count"], 2)
        records.append({
            "id": cl["id"],
            "lat": round(cl["lat"], 7),
            "lon": round(cl["lon"], 7),
            "severity": infer_severity(cl["max_conf"]),
            "confidence": avg_conf,
            "detection_count": cl["detection_count"],
            "accuracy_m": cl["accuracy_m"],
            "location_source": cl["location_source"],
            "device_id": "pathguard-webcam",
            "data_source": "real",
            "is_sample": False,
            "timestamp": cl["timestamp"],
            "snapshot": cl["snapshot"],
            "description": f"Real CSV detection ({cl['detection_count']} log(s), avg {avg_conf:.1f}%)",
        })
    return records


def load_sample_potholes(sample_path: str = SAMPLE_DATA_PATH) -> tuple[list[dict], dict | None]:
    if not os.path.isfile(sample_path):
        return [], None
    try:
        with open(sample_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        records = payload.get("records", [])
        demo_scenario = payload.get("demo_scenario")
        for r in records:
            r["data_source"] = "sample"
            r["is_sample"] = True
        return records, demo_scenario
    except Exception:
        return [], None


def load_esp32_potholes(esp_path: str = ESP32_DATA_PATH) -> list[dict]:
    if not os.path.isfile(esp_path):
        return []
    try:
        with esp32_lock:
            with open(esp_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        return payload.get("records", []) if isinstance(payload, dict) else []
    except Exception:
        return []


def ingest_esp32_pothole(data: dict, esp_path: str = ESP32_DATA_PATH) -> dict:
    """Validate and persist a future ESP32-CAM + NEO-6M GPS pothole detection."""
    lat = float(data["lat"])
    lon = float(data["lon"])
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError("Latitude/longitude out of valid range.")
    conf = float(data.get("confidence", 85.0))
    severity = str(data.get("severity") or infer_severity(conf)).lower()
    if severity not in SEVERITY_WEIGHTS:
        severity = infer_severity(conf)

    os.makedirs(os.path.dirname(esp_path), exist_ok=True)
    with esp32_lock:
        existing: list[dict] = []
        if os.path.isfile(esp_path):
            try:
                with open(esp_path, "r", encoding="utf-8") as f:
                    existing = json.load(f).get("records", [])
            except Exception:
                existing = []

        rec = {
            "id": f"ESP32-{len(existing) + 1:04d}",
            "lat": round(lat, 7),
            "lon": round(lon, 7),
            "severity": severity,
            "confidence": round(conf, 2),
            "accuracy_m": float(data.get("accuracy_m", 3.5)),
            "location_source": str(data.get("location_source", "ESP32-NEO6M-GPS")),
            "device_id": str(data.get("device_id", "esp32-cam-01")),
            "data_source": "esp32",
            "is_sample": False,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "snapshot": str(data.get("snapshot", "")),
            "description": f"ESP32-CAM detection ({severity} severity, {conf:.1f}%)",
        }
        existing.append(rec)
        with open(esp_path, "w", encoding="utf-8") as f:
            json.dump({"schema_version": 1, "records": existing}, f, indent=2)
    return rec


def load_all_potholes(include_real: bool = True, include_sample: bool = True) -> tuple[list[dict], dict]:
    real = load_real_csv_potholes() if include_real else []
    esp32 = load_esp32_potholes() if include_real else []
    sample, demo_scenario = load_sample_potholes() if include_sample else ([], None)
    combined = real + esp32 + sample
    meta = {
        "real_count": len(real),
        "esp32_count": len(esp32),
        "sample_count": len(sample),
        "total_count": len(combined),
        "demo_scenario": demo_scenario,
    }
    return combined, meta


# ==============================================================================
# External OpenStreetMap Geocoding & OSRM Routing Helpers
# ==============================================================================
def _http_get_json(url: str, timeout: int = 10) -> dict | list:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "PATHGUARD-AI-Pothole-Route-Planner/1.0 (student-demo)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def geocode_location(query: str, limit: int = 5) -> list[dict]:
    """Search places via OpenStreetMap Nominatim with graceful error propagation."""
    q = query.strip()
    if not q:
        return []
    params = urllib.parse.urlencode({"q": q, "format": "jsonv2", "limit": limit, "addressdetails": 1})
    url = f"{NOMINATIM_URL}/search?{params}"
    data = _http_get_json(url, timeout=8)
    results: list[dict] = []
    for item in data:
        results.append({
            "display_name": item.get("display_name", ""),
            "lat": float(item["lat"]),
            "lon": float(item["lon"]),
            "type": item.get("type", ""),
        })
    return results


def fetch_osrm_routes(
    origin_lat: float,
    origin_lon: float,
    dest_lat: float,
    dest_lon: float,
    travel_mode: str = "two-wheeler",
) -> list[dict]:
    """Fetch alternative routes from OSRM. Returns empty list only on genuine no-route."""
    # Public OSRM supports 'driving', 'bike', 'foot'; two-wheeler uses driving road network
    # with adjusted speed estimate and stricter pothole risk multiplier.
    profile = "bike" if travel_mode == "bicycle" else "driving"
    coords = f"{origin_lon},{origin_lat};{dest_lon},{dest_lat}"
    url = f"{OSRM_BASE_URL}/route/v1/{profile}/{coords}?alternatives=3&overview=full&geometries=geojson&steps=false"
    data = _http_get_json(url, timeout=12)
    if data.get("code") != "Ok":
        raise RuntimeError(data.get("message") or f"Routing error: {data.get('code')}")

    routes = data.get("routes", [])
    # Normalize GeoJSON [lon, lat] -> Leaflet [lat, lon]
    normalized: list[dict] = []
    for idx, r in enumerate(routes):
        latlon = [[float(c[1]), float(c[0])] for c in r["geometry"]["coordinates"]]
        dist_km = float(r["distance"]) / 1000.0
        raw_min = float(r["duration"]) / 60.0
        # Adjust ETA realistically for Indian urban two-wheelers vs cars
        if travel_mode == "two-wheeler":
            dur_min = raw_min * 0.92
        elif travel_mode == "bike":
            dur_min = max(raw_min * 1.05, dist_km / 22.0 * 60.0)
        else:
            dur_min = raw_min
        normalized.append({
            "route_index": idx,
            "coordinates": latlon,
            "distance_km": round(dist_km, 2),
            "duration_min": round(dur_min, 1),
        })
    return normalized


# ==============================================================================
# Pothole Risk Scoring & Safe Route Recommendation
# ==============================================================================
def score_and_rank_routes(
    routes: list[dict],
    potholes: list[dict],
    travel_mode: str = "two-wheeler",
    delivery_mode: bool = False,
) -> list[dict]:
    """Match potholes along each route corridor, compute risk levels, and recommend the lowest-risk option."""
    if not routes:
        return []

    corridor_m = 60.0 if travel_mode == "car" else 50.0
    mode_multiplier = 1.25 if travel_mode in ("bike", "two-wheeler") else 1.0

    analyzed: list[dict] = []
    for r in routes:
        matched: list[dict] = []
        severity_counts = {"low": 0, "medium": 0, "high": 0}
        weighted_sum = 0.0

        for ph in potholes:
            dist_m = min_distance_to_polyline_m(ph["lat"], ph["lon"], r["coordinates"])
            if dist_m <= corridor_m:
                sev = ph.get("severity", "medium")
                if sev not in SEVERITY_WEIGHTS:
                    sev = "medium"
                severity_counts[sev] += 1
                weighted_sum += SEVERITY_WEIGHTS[sev]
                matched.append({
                    **ph,
                    "distance_from_route_m": round(dist_m, 1),
                })

        dist_km = max(r["distance_km"], 0.1)
        density_per_km = weighted_sum / dist_km
        # Normalized risk score (0 = no detected potholes along corridor, 100 = very high risk)
        raw_risk = (weighted_sum * 8.0 + density_per_km * 18.0) * mode_multiplier
        risk_score = round(min(100.0, raw_risk), 1)

        if risk_score >= 55.0 or severity_counts["high"] >= 2:
            risk_level = "High Risk"
        elif risk_score >= 22.0 or len(matched) >= 2:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"

        sample_hits = sum(1 for m in matched if m.get("is_sample"))
        real_hits = len(matched) - sample_hits

        analyzed.append({
            **r,
            "pothole_count": len(matched),
            "real_pothole_hits": real_hits,
            "sample_pothole_hits": sample_hits,
            "severity_counts": severity_counts,
            "weighted_severity": round(weighted_sum, 1),
            "risk_score": risk_score,
            "risk_level": risk_level,
            "matched_potholes": matched,
        })

    # Composite recommendation score (lower is better)
    max_dist = max(r["distance_km"] for r in analyzed) or 1.0
    max_dur = max(r["duration_min"] for r in analyzed) or 1.0
    max_risk = max(r["risk_score"] for r in analyzed) or 1.0

    # Delivery Rider Mode prioritizes pothole avoidance more strongly for safety & parcel stability
    w_risk, w_time, w_dist = (0.68, 0.20, 0.12) if delivery_mode else (0.48, 0.30, 0.22)

    for r in analyzed:
        norm_risk = r["risk_score"] / max_risk if max_risk > 0 else 0.0
        norm_time = r["duration_min"] / max_dur
        norm_dist = r["distance_km"] / max_dist
        r["composite_score"] = round(w_risk * norm_risk + w_time * norm_time + w_dist * norm_dist, 4)

    analyzed.sort(key=lambda x: (x["composite_score"], x["risk_score"], x["duration_min"]))

    for rank, r in enumerate(analyzed):
        r["rank"] = rank + 1
        r["is_recommended"] = rank == 0
        if rank == 0:
            if r["pothole_count"] == 0:
                r["recommendation"] = "Lowest detected pothole risk based on available data (no recorded potholes along this corridor)."
            else:
                r["recommendation"] = (
                    f"Lowest detected pothole risk based on available data "
                    f"({r['pothole_count']} recorded pothole(s) along route — ride carefully)."
                )
        else:
            delta = round(r["risk_score"] - analyzed[0]["risk_score"], 1)
            r["recommendation"] = (
                f"Alternative route — {delta:+.1f} higher risk score than the recommended route "
                f"based on available data."
            )
    return analyzed
