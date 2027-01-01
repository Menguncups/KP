"""Modul analitik spasial: Peta Kepadatan (KDE Heatmap) & Analisis Replanting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


# Kelas yang bukan pohon sawit (dikecualikan dari kepadatan & sensus pohon bila ada).
NON_PALM_CLASSES = {"grass", "gulma", "weed", "empty", "kosong"}


def _is_palm_class(label: str) -> bool:
    return str(label).strip().lower() not in NON_PALM_CLASSES


def _density_to_rgb(norm_map: np.ndarray) -> np.ndarray:
    """Konversi peta kepadatan [0..1] ke colormap biru -> hijau -> kuning -> merah pekat."""
    d = np.clip(norm_map, 0.0, 1.0)
    r = np.zeros_like(d)
    g = np.zeros_like(d)
    b = np.zeros_like(d)

    # 0.00 - 0.35: biru tua -> cyan
    m1 = d < 0.35
    t1 = d[m1] / 0.35
    r[m1] = 0.08 * (1.0 - t1)
    g[m1] = 0.18 + 0.62 * t1
    b[m1] = 0.45 + 0.40 * t1

    # 0.35 - 0.65: cyan -> kuning hangat
    m2 = (d >= 0.35) & (d < 0.65)
    t2 = (d[m2] - 0.35) / 0.30
    r[m2] = 0.96 * t2
    g[m2] = 0.80 + 0.12 * t2
    b[m2] = 0.85 * (1.0 - t2)

    # 0.65 - 1.00: kuning -> merah pekat
    m3 = d >= 0.65
    t3 = (d[m3] - 0.65) / 0.35
    r[m3] = 0.96 - 0.16 * t3
    g[m3] = 0.92 * (1.0 - t3)
    b[m3] = 0.06 * (1.0 - t3)

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _compute_kde_grid(
    centers: list[tuple[float, float]],
    img_w: int,
    img_h: int,
    grid_max_side: int = 192,
) -> np.ndarray:
    """Hitung estimasi kepadatan kernel Gaussian (KDE) pada grid kerja ringan."""
    if img_w <= 0 or img_h <= 0:
        return np.zeros((1, 1), dtype=np.float32)

    scale = grid_max_side / float(max(img_w, img_h))
    gw = max(16, int(round(img_w * scale)))
    gh = max(16, int(round(img_h * scale)))

    if not centers:
        return np.zeros((gh, gw), dtype=np.float32)

    # Bandwidth otomatis berbasis ukuran grid & jumlah titik agar pola kepadatan terbaca jelas.
    sigma = max(6.0, min(gw, gh) * 0.085)
    inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)

    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    density = np.zeros((gh, gw), dtype=np.float32)

    for cx, cy in centers:
        gx = float(cx) * (gw / float(img_w))
        gy = float(cy) * (gh / float(img_h))
        dx = xx - gx
        dy = yy - gy
        density += np.exp(-(dx * dx + dy * dy) * inv_two_sigma2)

    max_val = float(density.max())
    if max_val > 0.0:
        density /= max_val
    return density


def build_replanting_assessment(empty_ratio_pct: float, palm_count: int) -> dict[str, Any]:
    """Tentukan status & pesan peringatan dinamis untuk kebutuhan replanting/sisipan."""
    ratio = round(max(0.0, min(100.0, float(empty_ratio_pct))), 1)
    occupied = round(100.0 - ratio, 1)

    if palm_count == 0:
        return {
            "empty_area_ratio": 100.0,
            "occupied_area_ratio": 0.0,
            "severity": "critical",
            "needs_replanting": True,
            "label": "Prioritas replanting",
            "message": "Tidak ada pohon sawit terdeteksi pada area ini. Periksa gambar atau lakukan verifikasi lapangan untuk penanaman ulang.",
        }

    if ratio >= 35.0:
        return {
            "empty_area_ratio": ratio,
            "occupied_area_ratio": occupied,
            "severity": "critical",
            "needs_replanting": True,
            "label": "Prioritas replanting",
            "message": f"Indikasi lahan kosong luas ({ratio}%). Disarankan evaluasi lapangan untuk penanaman ulang.",
        }

    if ratio >= 20.0:
        return {
            "empty_area_ratio": ratio,
            "occupied_area_ratio": occupied,
            "severity": "warning",
            "needs_replanting": True,
            "label": "Perlu sisipan",
            "message": f"Rasio area kosong mencapai {ratio}%. Pertimbangkan penanaman sisipan pada titik renggang.",
        }

    return {
        "empty_area_ratio": ratio,
        "occupied_area_ratio": occupied,
        "severity": "normal",
        "needs_replanting": False,
        "label": "Kerapatan baik",
        "message": f"Sebaran pohon relatif merata dengan area kosong rendah ({ratio}%).",
    }


def generate_kde_heatmap_and_replanting(
    image_path: Path,
    heatmap_output_path: Path,
    detections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Buat gambar KDE heatmap kepadatan sawit dan hitung rasio area kosong untuk replanting."""
    with Image.open(image_path) as src_img:
        base_rgb = src_img.convert("RGB")
        img_w, img_h = base_rgb.size

    palm_centers: list[tuple[float, float]] = []
    for det in detections:
        if not _is_palm_class(det.get("class_name", "")):
            continue
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        palm_centers.append(((float(x1) + float(x2)) * 0.5, (float(y1) + float(y2)) * 0.5))

    density_grid = _compute_kde_grid(palm_centers, img_w, img_h)

    # Rasio area kosong: proporsi sel grid dengan kepadatan kernel sangat rendah (< 18% puncak).
    if palm_centers:
        empty_mask = density_grid < 0.18
        empty_ratio_pct = float(empty_mask.mean()) * 100.0
    else:
        empty_ratio_pct = 100.0

    # Render heatmap berwarna di atas foto asli yang sedikit diredupkan agar konteks lapangan tetap terbaca.
    base_arr = np.asarray(base_rgb, dtype=np.float32)
    dimmed = base_arr * 0.52

    heat_small_rgb = _density_to_rgb(density_grid)
    heat_rgb = np.asarray(
        Image.fromarray(heat_small_rgb).resize((img_w, img_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    alpha_small = np.clip(density_grid * 0.88, 0.0, 0.78)
    alpha = np.asarray(
        Image.fromarray((alpha_small * 255.0).astype(np.uint8)).resize(
            (img_w, img_h), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0

    alpha_3 = alpha[..., np.newaxis]
    blended = dimmed * (1.0 - alpha_3) + heat_rgb * alpha_3
    out_arr = np.clip(blended, 0, 255).astype(np.uint8)

    heatmap_output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_arr).save(heatmap_output_path, quality=90)

    replanting = build_replanting_assessment(empty_ratio_pct, len(palm_centers))
    return {
        "palm_count": len(palm_centers),
        "replanting": replanting,
    }
