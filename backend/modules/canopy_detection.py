"""Modul 1 KCV: Deteksi & klasifikasi kesehatan kanopi sawit (YOLO11 bounding box)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

# Warna tetap per kelas agar preview bounding box bersih tanpa label teks.
CLASS_COLORS_HEX: dict[str, str] = {
    "healthy": "#22c55e",
    "immature": "#38bdf8",
    "stressed": "#f59e0b",
    "unhealthy": "#ef4444",
    "grass": "#a3e635",
    "5": "#c084fc",
}

FALLBACK_COLORS_HEX: tuple[str, ...] = (
    "#2dd4bf",
    "#fb7185",
    "#60a5fa",
    "#fbbf24",
    "#a78bfa",
    "#34d399",
)


def get_class_color(label: str, cls_id: int = 0) -> str:
    """Kembalikan warna hex konsisten untuk satu kelas."""
    key = str(label).strip().lower()
    if key in CLASS_COLORS_HEX:
        return CLASS_COLORS_HEX[key]
    return FALLBACK_COLORS_HEX[cls_id % len(FALLBACK_COLORS_HEX)]


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
    )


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

    def get_color_map(self) -> dict[str, str]:
        """Kembalikan pemetaan nama kelas ke warna hex."""
        return {
            label: get_class_color(label, cls_id)
            for cls_id, label in self.class_names.items()
        }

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

        # Gambar bounding box warna saja tanpa teks agar preview drone tetap bersih.
        with Image.open(image_path) as src_img:
            annotated = src_img.convert("RGB")
        draw = ImageDraw.Draw(annotated)
        line_width = max(2, round(min(annotated.size) / 280))

        counts: Counter[str] = Counter()
        detections: list[dict[str, Any]] = []
        color_map: dict[str, str] = {}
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
                hex_color = get_class_color(label, cls_id)
                color_map[label] = hex_color
                x1, y1, x2, y2 = (float(v) for v in coords)
                draw.rectangle([x1, y1, x2, y2], outline=_hex_to_rgb(hex_color), width=line_width)

                counts[label] += 1
                detections.append(
                    {
                        "class_name": label,
                        "confidence": round(float(score), 4),
                        "color": hex_color,
                        "bbox": [round(float(v), 1) for v in coords],
                    }
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        annotated.save(output_path, quality=92)

        return {
            "counts_per_class": dict(counts),
            "total_detections": int(sum(counts.values())),
            "color_map": color_map,
            "detections": detections,
        }
