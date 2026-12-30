"""Modul 1 KCV: Deteksi & klasifikasi kesehatan kanopi sawit (YOLO11 bounding box)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image


class CanopyDetector:
    """Wrapper ringan untuk memuat model YOLO11 dan menjalankan inferensi kanopi."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self.model: Any = None
        self.load_error: str | None = None
        self.class_names: dict[int, str] = {}

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> bool:
        """Muat bobot YOLO11 dari `models/best.pt`.

        Tidak melempar exception agar API tetap hidup dan `/health` dapat
        melaporkan status `model_loaded: false` dengan pesan error yang jelas.
        """
        if not self.model_path.exists():
            self.model = None
            self.load_error = (
                f"Model YOLO11 tidak ditemukan di '{self.model_path}'. "
                "Salin file model Anda ke 'backend/models/best.pt' lalu restart server."
            )
            return False

        try:
            from ultralytics import YOLO  # lazy import agar startup ringan jika belum terpasang

            self.model = YOLO(str(self.model_path))
            names = getattr(self.model, "names", {})
            if isinstance(names, list):
                self.class_names = {idx: str(name) for idx, name in enumerate(names)}
            elif isinstance(names, dict):
                self.class_names = {int(k): str(v) for k, v in names.items()}
            else:
                self.class_names = {}
            self.load_error = None
            return True
        except Exception as exc:  # pragma: no cover - runtime dependency errors
            self.model = None
            self.load_error = f"Gagal memuat model '{self.model_path.name}': {exc}"
            return False

    def predict_image(
        self,
        image_path: Path,
        output_path: Path,
        conf: float = 0.25,
    ) -> dict[str, Any]:
        """Jalankan deteksi pada satu foto drone dan simpan hasil anotasi bounding box."""
        if not self.is_loaded:
            raise RuntimeError(
                self.load_error
                or f"Model belum dimuat dari '{self.model_path}'."
            )

        results = self.model.predict(
            source=str(image_path),
            conf=conf,
            verbose=False,
        )
        result = results[0]

        # Plot bounding box (Ultralytics mengembalikan numpy BGR array)
        plotted_bgr = result.plot()
        plotted_rgb = plotted_bgr[:, :, ::-1]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(plotted_rgb).save(output_path, quality=90)

        counts: Counter[str] = Counter()
        detections: list[dict[str, Any]] = []
        boxes = getattr(result, "boxes", None)
        names = getattr(result, "names", self.class_names) or {}

        if boxes is not None and len(boxes) > 0:
            cls_list = boxes.cls.tolist()
            conf_list = boxes.conf.tolist()
            xyxy_list = boxes.xyxy.tolist()
            for cls_id_raw, score, coords in zip(cls_list, conf_list, xyxy_list):
                cls_id = int(cls_id_raw)
                label = str(
                    names[cls_id]
                    if isinstance(names, (list, tuple)) and cls_id < len(names)
                    else names.get(cls_id, f"class_{cls_id}")
                )
                counts[label] += 1
                detections.append(
                    {
                        "class_name": label,
                        "confidence": round(float(score), 4),
                        "bbox": [round(float(v), 1) for v in coords],
                    }
                )

        return {
            "counts_per_class": dict(counts),
            "total_detections": int(sum(counts.values())),
            "detections": detections,
        }
