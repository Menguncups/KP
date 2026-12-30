# PalmEye Web — PTPN IV Regional III

Aplikasi web ringan untuk monitoring berkala kesehatan pohon sawit dari foto drone tanpa build step di sisi frontend.

## Struktur Proyek

```text
palmeye-web/
├── backend/
│   ├── app.py                  # FastAPI server & endpoint utama
│   ├── requirements.txt        # Dependensi Python
│   ├── models/
│   │   └── best.pt             # Letakkan bobot YOLO11 Anda di sini
│   ├── modules/                # Pemisahan 3 modul KCV
│   │   ├── canopy_detection.py     # Modul 1 (aktif): deteksi kesehatan kanopi YOLO11
│   │   ├── crown_segmentation.py   # Modul 2 (stub): segmentasi tajuk / pokok kosong & sisipan
│   │   └── weed_evaluation.py      # Modul 3 (stub + helper delta): segmentasi gulma & evaluasi
│   ├── uploads/                # Foto drone mentah hasil upload
│   ├── outputs/                # Foto hasil anotasi bounding box (dimount ke /outputs)
│   └── data/
│       └── history.json        # Riwayat batch analisis antar-periode
└── frontend/
    └── index.html              # Antarmuka web dark mode (tanpa build step)
```

## Cara Menjalankan

1. Masuk ke folder backend dan pasang dependensi:
   ```powershell
   cd palmeye-web\backend
   pip install -r requirements.txt
   ```
2. Salin model YOLO11 Anda ke:
   ```text
   palmeye-web/backend/models/best.pt
   ```
3. Jalankan backend FastAPI:
   ```powershell
   uvicorn app:app --reload --host 127.0.0.1 --port 8000
   ```
4. Buka `palmeye-web/frontend/index.html` langsung di browser (CORS sudah dibuka ke semua origin).

## Endpoint Backend

- `GET /health` — Status API, `model_loaded`, dan status 3 modul KCV.
- `POST /api/analyze` — Upload batch foto (`afdeling`, `blok`, `periode`, `conf`, `files`).
- `GET /api/history` — Riwayat analisis periode (bisa difilter dengan query `afdeling`, `blok`, `periode`).
- `GET /api/export-csv` — Unduh CSV rekap per periode/afdeling/blok/kelas.
- `GET /outputs/<file>` — Gambar hasil bounding box.
