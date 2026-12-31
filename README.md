# Deteksi dan Penghitungan Aset IT (CPU dan Monitor) untuk Stock Opname

Tugas akhir mata kuliah Computer Vision
Zahra Zakila Anindha Rahmanti (23106050019)

Proyek ini membantu stock opname aset IT. Foto aset diklasifikasi menjadi CPU, Monitor, atau Lainnya dengan Vision Transformer (google/vit-base-patch16-224). Pada foto ruangan, CPU dan Monitor dicari dan dihitung dengan YOLO. Hasilnya bisa dikoreksi petugas dan direkap per lokasi lewat aplikasi web Gradio. Penjelasan lengkap ada di [laporan akhir](laporan/Laporan_Akhir_Computer_Vision.pdf).

## Isi repository

| Poin penilaian | Bagian laporan | File |
| --- | --- | --- |
| 1. Problem statement | Bagian 1 | `laporan/Laporan_Akhir_Computer_Vision.pdf` |
| 2. Exploratory Data Analysis | Bagian 2 | `notebooks/` (notebook EDA) |
| 3. CNN (baseline dan 4 eksperimen) | Bagian 3 | `notebooks/Experiment_1_Baseline_CNN.ipynb`, `notebooks/Tugas4_Experiment_CNN.ipynb` |
| 4. Transfer learning | Bagian 4 | `notebooks/Experiment6_Transfer_Learning.ipynb` |
| 5. Vision Transformer | Bagian 5 | `notebooks/Experiment7_Vision_Transformer.ipynb` |
| 6. Aplikasi sistem computer vision | Bagian 6 | `notebooks/TugasAkhir_Bagian6_Aplikasi_Klasifikasi_Aset_ViT.ipynb`, `app/` |

```
notebooks/   notebook EDA, eksperimen, dan aplikasi
app/         kode aplikasi (app.py, asset_classifier.py, room_detector.py)
laporan/     laporan akhir (PDF)
```

## Hasil

Semua angka diukur pada test set publik (4,945 crop untuk klasifikasi, 681 foto untuk deteksi).

| Model | Test accuracy | Macro-F1 | Recall CPU |
| --- | --- | --- | --- |
| Exp 1 Baseline CNN | 92.46% | 0.877 | 0.677 |
| Exp 2 CNN + Augmentation | 95.45% | 0.927 | 0.848 |
| Exp 6B MobileNetV2 fine-tuning | 98.08% | 0.971 | 0.934 |
| Exp 7B ViT fine-tuning | 99.11% | 0.987 | 0.988 |

Model di aplikasi (ViT fine-tuning, dilatih ulang di notebook bagian 6):

| Mode | Kelas | Precision | Recall |
| --- | --- | --- | --- |
| Satu aset (ViT) | CPU | 96.9% | 98.8% |
| Satu aset (ViT) | Monitor | 99.3% | 99.3% |
| Foto ruangan (YOLO11s) | CPU | 74.1% | 77.1% |
| Foto ruangan (YOLO11s) | Monitor | 92.5% | 95.2% |

Deteksi CPU pada foto ruangan belum mencapai target 85% karena CPU di foto umumnya kecil, sering tertutup meja, dan jumlahnya di data training jauh lebih sedikit dari Monitor.

## Dataset

Lima dataset publik dari Roboflow Universe: desktop_pc, detection_monitor, monitor_vmdjp, monitor_zsqud, dan robo_assistant (total 4,549 gambar, 51,145 anotasi). Dataset tidak disimpan di repository. Notebook mengunduhnya otomatis memakai Roboflow API key.

## Menjalankan notebook

1. Buka notebook di Google Colab atau Kaggle dengan GPU.
2. Simpan Roboflow API key sebagai secret bernama `ROBOFLOW_API_KEY` (Colab: ikon kunci di panel kiri; Kaggle: Add-ons > Secrets).
3. Jalankan semua sel. Semua notebook memakai data, pemetaan kelas, dan split yang sama (seed 42).

Notebook bagian 6 dijalankan di Kaggle (GPU T4, Internet aktif). Bagian 7 di notebook tersebut memakai bobot YOLO11s yang sudah dilatih (`model_aset_it.pt`), yang ditambahkan sebagai input Kaggle.

## Menjalankan aplikasi di laptop

1. Install Python 3.10 atau lebih baru, lalu jalankan `pip install -r app/requirements.txt`.
2. Salin bobot model dari `aplikasi_klasifikasi_aset.zip` (output notebook bagian 6):
   - `model_vit/vit_aset.pt` ke `app/model_vit/`
   - `model_yolo/yolo_aset.pt` ke `app/model_yolo/`

   Bobot tidak disimpan di repository karena file ViT berukuran sekitar 172 MB, melebihi batas file GitHub (100 MB).
3. Jalankan `python app/app.py`, lalu buka http://127.0.0.1:7860. Agar bisa dibuka dari HP lewat link publik, set `ASET_SHARE=1` sebelum menjalankan.

Tab aplikasi: Foto ruangan, Satu foto, Banyak foto, Rekap (unduh Excel), dan Panduan.
