"""Paket modul KCV (Komputer Vision) PalmEye.

Pembagian 3 modul:
1. canopy_detection   : Deteksi & klasifikasi kesehatan kanopi (YOLO11 bbox) - AKTIF
2. crown_segmentation : Segmentasi tajuk / pokok kosong & sisipan - STUB
3. weed_evaluation    : Segmentasi gulma & evaluasi selisih skor antar-periode - STUB + helper delta
"""

from .canopy_detection import CanopyDetector
from .crown_segmentation import CrownSegmenter
from .spatial_analytics import build_replanting_assessment, generate_kde_heatmap_and_replanting
from .weed_evaluation import WeedEvaluator, compute_period_delta

__all__ = [
    "CanopyDetector",
    "CrownSegmenter",
    "WeedEvaluator",
    "compute_period_delta",
    "build_replanting_assessment",
    "generate_kde_heatmap_and_replanting",
]
