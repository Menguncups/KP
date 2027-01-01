"""PalmEye API — Monitoring berkala kesehatan pohon sawit dari foto drone (PTPN IV Regional III)."""

from __future__ import annotations

import csv
import io
import json
import re
import threading
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import ExifTags, Image

from modules import (
    CanopyDetector,
    CrownSegmenter,
    WeedEvaluator,
    build_replanting_assessment,
    compute_period_delta,
    generate_kde_heatmap_and_replanting,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best.pt"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_DIR = BASE_DIR / "data"
HISTORY_FILE = DATA_DIR / "history.json"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

for folder in (MODELS_DIR, UPLOADS_DIR, OUTPUTS_DIR, DATA_DIR):
    folder.mkdir(parents=True, exist_ok=True)

_history_lock = threading.Lock()

# Inisialisasi 3 modul KCV secara terpisah agar mudah dikembangkan per anggota tim.
canopy_detector = CanopyDetector(MODEL_PATH)
crown_segmenter = CrownSegmenter()
weed_evaluator = WeedEvaluator()


def _load_history() -> list[dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        raw = HISTORY_FILE.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_history(records: list[dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = HISTORY_FILE.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(HISTORY_FILE)


def _sanitize_filename(filename: str) -> str:
    stem = Path(filename or "image").stem
    suffix = Path(filename or "image.jpg").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        suffix = ".jpg"
    clean_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-") or "image"
    return f"{clean_stem[:60]}{suffix}"


def _rational_to_float(value: Any) -> float:
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        return float(num) / float(den) if den else 0.0
    return float(value)


def _dms_to_decimal(dms: Any, ref: str | None) -> float | None:
    try:
        if not dms or len(dms) != 3:
            return None
        degrees = _rational_to_float(dms[0])
        minutes = _rational_to_float(dms[1])
        seconds = _rational_to_float(dms[2])
        decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
        if ref and str(ref).strip().upper() in ("S", "W"):
            decimal = -decimal
        return round(decimal, 7)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def extract_gps_exif(image_path: Path) -> dict[str, float | None]:
    """Ekstrak koordinat GPS (latitude/longitude) dari metadata EXIF jika tersedia."""
    try:
        with Image.open(image_path) as img:
            gps_raw: dict[Any, Any] | None = None

            # Cara utama Pillow modern (IFD GPSInfo = 34853)
            try:
                exif = img.getexif()
                if exif:
                    gps_ifd = exif.get_ifd(34853)
                    if gps_ifd:
                        gps_raw = dict(gps_ifd)
            except Exception:
                gps_raw = None

            # Fallback untuk format EXIF JPEG lama
            if not gps_raw and hasattr(img, "_getexif"):
                legacy_exif = img._getexif()
                if legacy_exif:
                    for tag_id, value in legacy_exif.items():
                        if ExifTags.TAGS.get(tag_id) == "GPSInfo" and isinstance(value, dict):
                            gps_raw = value
                            break

            if not gps_raw:
                return {"lat": None, "lon": None}

            gps_data = {
                ExifTags.GPSTAGS.get(k, k): v
                for k, v in gps_raw.items()
            }

            lat = _dms_to_decimal(
                gps_data.get("GPSLatitude"),
                gps_data.get("GPSLatitudeRef"),
            )
            lon = _dms_to_decimal(
                gps_data.get("GPSLongitude"),
                gps_data.get("GPSLongitudeRef"),
            )
            return {"lat": lat, "lon": lon}
    except Exception:
        return {"lat": None, "lon": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    canopy_detector.load()
    yield


app = FastAPI(
    title="PalmEye Web API",
    description="API monitoring berkala kesehatan pohon sawit berbasis foto drone (PTPN IV Regional III).",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS terbuka untuk memudahkan akses langsung dari frontend/index.html tanpa build step.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Cek status API, ketersediaan model YOLO11, dan kesiapan 3 modul KCV."""
    return {
        "status": "ok",
        "model_loaded": canopy_detector.is_loaded,
        "model_path": str(MODEL_PATH),
        "classes": list(canopy_detector.class_names.values()),
        "color_map": canopy_detector.get_color_map(),
        "error": canopy_detector.load_error,
        "modules": [
            {
                "module": "canopy_detection",
                "title": "Deteksi & Klasifikasi Kesehatan Kanopi (YOLO11)",
                "ready": canopy_detector.is_loaded,
                "state": "active" if canopy_detector.is_loaded else "model_missing",
            },
            crown_segmenter.status(),
            weed_evaluator.status(),
        ],
    }


@app.post("/api/analyze")
async def analyze_batch(
    afdeling: str = Form(...),
    blok: str = Form(...),
    periode: str = Form(...),
    conf: float = Form(0.25),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    """Analisis batch foto drone, ekstrak GPS EXIF, simpan output bbox, dan catat ke history.json."""
    if not canopy_detector.is_loaded:
        # Coba reload sekali jika pengguna baru saja menyalin models/best.pt tanpa restart.
        canopy_detector.load()

    if not canopy_detector.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                canopy_detector.load_error
                or f"Model YOLO11 belum tersedia di '{MODEL_PATH}'."
            ),
        )

    afdeling_clean = afdeling.strip()
    blok_clean = blok.strip()
    periode_clean = periode.strip()

    if not afdeling_clean or not blok_clean or not periode_clean:
        raise HTTPException(
            status_code=400,
            detail="Field 'afdeling', 'blok', dan 'periode' wajib diisi.",
        )

    if not (0.01 <= conf <= 1.0):
        raise HTTPException(
            status_code=400,
            detail="Nilai confidence ('conf') harus di antara 0.01 dan 1.0.",
        )

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Unggah minimal 1 file gambar drone.",
        )

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    batch_counts: Counter[str] = Counter()
    items: list[dict[str, Any]] = []

    for idx, upload in enumerate(files, start=1):
        original_name = upload.filename or f"foto_{idx}.jpg"
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Format file '{original_name}' tidak didukung. "
                    f"Gunakan salah satu: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
                ),
            )

        safe_name = _sanitize_filename(original_name)
        stored_name = f"{batch_id}_{idx:02d}_{safe_name}"
        upload_path = UPLOADS_DIR / stored_name

        content = await upload.read()
        if not content:
            raise HTTPException(
                status_code=400,
                detail=f"File '{original_name}' kosong.",
            )
        upload_path.write_bytes(content)

        output_name = f"{Path(stored_name).stem}_bbox.jpg"
        output_path = OUTPUTS_DIR / output_name
        heatmap_name = f"{Path(stored_name).stem}_heatmap.jpg"
        heatmap_path = OUTPUTS_DIR / heatmap_name

        gps = extract_gps_exif(upload_path)
        try:
            pred = canopy_detector.predict_image(
                image_path=upload_path,
                output_path=output_path,
                conf=conf,
            )
            spatial = generate_kde_heatmap_and_replanting(
                image_path=upload_path,
                heatmap_output_path=heatmap_path,
                detections=pred["detections"],
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Gagal memproses '{original_name}': {exc}",
            ) from exc

        for cls_name, count in pred["counts_per_class"].items():
            batch_counts[cls_name] += count

        items.append(
            {
                "filename": original_name,
                "stored_filename": stored_name,
                "output_filename": output_name,
                "output_url": f"/outputs/{output_name}",
                "heatmap_filename": heatmap_name,
                "heatmap_url": f"/outputs/{heatmap_name}",
                "gps": gps,
                "counts_per_class": pred["counts_per_class"],
                "total_detections": pred["total_detections"],
                "palm_count": spatial["palm_count"],
                "replanting": spatial["replanting"],
            }
        )

    total_palms = sum(int(item.get("palm_count", 0)) for item in items)
    avg_empty_ratio = (
        sum(float(item["replanting"]["empty_area_ratio"]) for item in items) / len(items)
        if items
        else 100.0
    )
    batch_replanting = build_replanting_assessment(avg_empty_ratio, total_palms)

    record: dict[str, Any] = {
        "id": batch_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "afdeling": afdeling_clean,
        "blok": blok_clean,
        "periode": periode_clean,
        "conf": round(float(conf), 3),
        "image_count": len(items),
        "total_detections": int(sum(batch_counts.values())),
        "total_palms": total_palms,
        "total_per_class": dict(batch_counts),
        "replanting": batch_replanting,
        "gps_count": sum(
            1 for item in items if item["gps"]["lat"] is not None and item["gps"]["lon"] is not None
        ),
        "items": items,
    }

    with _history_lock:
        history = _load_history()
        record["delta_vs_previous"] = compute_period_delta(record, history)
        history.append(record)
        _save_history(history)

    return record


@app.get("/api/history")
def get_history(
    afdeling: str | None = Query(default=None),
    blok: str | None = Query(default=None),
    periode: str | None = Query(default=None),
) -> dict[str, Any]:
    """Kembalikan riwayat analisis periode (terbaru di atas)."""
    with _history_lock:
        history = _load_history()

    filtered = history
    if afdeling:
        needle = afdeling.strip().lower()
        filtered = [r for r in filtered if needle in str(r.get("afdeling", "")).lower()]
    if blok:
        needle = blok.strip().lower()
        filtered = [r for r in filtered if needle in str(r.get("blok", "")).lower()]
    if periode:
        needle = periode.strip().lower()
        filtered = [r for r in filtered if needle in str(r.get("periode", "")).lower()]

    ordered = list(reversed(filtered))
    return {
        "count": len(ordered),
        "history": ordered,
    }


@app.get("/api/export-csv")
def export_csv() -> StreamingResponse:
    """Generate dan unduh CSV rekap per periode / afdeling / blok / kelas."""
    with _history_lock:
        history = _load_history()

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "id_batch",
            "waktu_analisis_utc",
            "periode",
            "afdeling",
            "blok",
            "confidence",
            "jumlah_foto",
            "kelas",
            "jumlah_deteksi_kelas",
            "total_deteksi_batch",
            "gps_terdeteksi",
        ]
    )

    for rec in history:
        per_class = rec.get("total_per_class") or {}
        if per_class:
            for cls_name, count in sorted(per_class.items()):
                writer.writerow(
                    [
                        rec.get("id", ""),
                        rec.get("timestamp", ""),
                        rec.get("periode", ""),
                        rec.get("afdeling", ""),
                        rec.get("blok", ""),
                        rec.get("conf", ""),
                        rec.get("image_count", 0),
                        cls_name,
                        count,
                        rec.get("total_detections", 0),
                        rec.get("gps_count", 0),
                    ]
                )
        else:
            writer.writerow(
                [
                    rec.get("id", ""),
                    rec.get("timestamp", ""),
                    rec.get("periode", ""),
                    rec.get("afdeling", ""),
                    rec.get("blok", ""),
                    rec.get("conf", ""),
                    rec.get("image_count", 0),
                    "-",
                    0,
                    rec.get("total_detections", 0),
                    rec.get("gps_count", 0),
                ]
            )

    buffer.seek(0)
    filename = f"palmeye_rekap_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
