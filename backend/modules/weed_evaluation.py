"""Modul 3 KCV: Segmentasi gulma & evaluasi selisih skor antar-periode.

Bagian segmentasi gulma disiapkan sebagai stub untuk anggota tim KCV ketiga.
Fungsi `compute_period_delta` sudah aktif sebagai utilitas ringan untuk menghitung
selisih jumlah deteksi antar-periode pada Afdeling & Blok yang sama.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class WeedEvaluator:
    """Stub antarmuka untuk segmentasi tutupan gulma dan skor evaluasi lapangan."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.is_loaded = False

    def status(self) -> dict[str, Any]:
        return {
            "module": "weed_evaluation",
            "title": "Segmentasi Gulma & Evaluasi Selisih Antar-Periode",
            "ready": False,
            "state": "planned",
            "delta_helper_active": True,
        }

    def analyze_weeds(self, image_path: Path, output_path: Path | None = None) -> dict[str, Any]:
        """Placeholder metode segmentasi gulma."""
        raise NotImplementedError(
            "Modul segmentasi gulma belum diimplementasikan."
        )


def compute_period_delta(
    current_record: dict[str, Any],
    history: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Bandingkan total & jumlah per kelas terhadap record sebelumnya di Afdeling & Blok sama."""
    afdeling = str(current_record.get("afdeling", "")).strip().lower()
    blok = str(current_record.get("blok", "")).strip().lower()

    previous = None
    for item in reversed(history):
        if item.get("id") == current_record.get("id"):
            continue
        if (
            str(item.get("afdeling", "")).strip().lower() == afdeling
            and str(item.get("blok", "")).strip().lower() == blok
        ):
            previous = item
            break

    if previous is None:
        return None

    prev_total = int(previous.get("total_detections", 0))
    curr_total = int(current_record.get("total_detections", 0))

    prev_counts = previous.get("total_per_class", {}) or {}
    curr_counts = current_record.get("total_per_class", {}) or {}
    all_classes = sorted(set(prev_counts.keys()) | set(curr_counts.keys()))

    delta_per_class = {
        cls: int(curr_counts.get(cls, 0)) - int(prev_counts.get(cls, 0))
        for cls in all_classes
    }

    return {
        "previous_periode": previous.get("periode"),
        "previous_id": previous.get("id"),
        "delta_total": curr_total - prev_total,
        "delta_per_class": delta_per_class,
    }
