"""Modul 2 KCV: Segmentasi tajuk / pokok kosong & sisipan (placeholder modular).

Modul ini disiapkan untuk pengembangan anggota tim KCV kedua.
Integrasikan model segmentasi (mis. YOLO11-seg / UNet / SAM) di class `CrownSegmenter`
dan hubungkan ke endpoint baru atau pipeline `POST /api/analyze` tanpa mengubah modul 1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class CrownSegmenter:
    """Stub antarmuka untuk segmentasi tajuk serta identifikasi pokok kosong & sisipan."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.is_loaded = False

    def status(self) -> dict[str, Any]:
        return {
            "module": "crown_segmentation",
            "title": "Segmentasi Tajuk / Pokok Kosong & Sisipan",
            "ready": False,
            "state": "planned",
        }

    def analyze(self, image_path: Path, output_path: Path | None = None) -> dict[str, Any]:
        """Placeholder metode inferensi segmentasi tajuk."""
        raise NotImplementedError(
            "Modul segmentasi tajuk / pokok kosong & sisipan belum diimplementasikan."
        )
