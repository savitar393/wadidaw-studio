# Panduan Deployment Lokal: WadiDAW Studio (React + FastAPI)

Dokumen ini menjelaskan langkah-langkah menjalankan **WadiDAW Studio (Text-Guided Automatic Gain Staging)** secara lokal menggunakan backend **FastAPI** dan antarmuka studio **React + Vite**.

## 1. Prasyarat Sistem

- Python `3.10+` (direkomendasikan `Python 3.12`)
- Node.js `20+` dan `npm` (untuk frontend React)
- Berjalan di **CPU** maupun **GPU CUDA** (otomatis mendeteksi GPU, dengan fallback CPU yang aman untuk demo).

## 2. Instalasi Backend (Python + FastAPI)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Menyiapkan Checkpoint Model Pemenang (AST + IndoBERT)

Letakkan checkpoint model produksi di direktori `outputs/production/`:

- **Hasil retrain > 5 epoch (disarankan):** jalankan [2_retrain_production_ast.ipynb](../notebooks/2_retrain_production_ast.ipynb) (atau `python -m scripts.train_production_ast --epochs 12`) di GPU Colab/Kaggle, lalu salin `ast_indobert_prod_best.pt` dan folder `hf_assets/` ke `outputs/production/`.
- **Checkpoint eksperimen 5 epoch:** salin `bimodal_final_ast_seed42.pt` dari hasil `m4_phase3` ke `outputs/production/`.

> **Catatan:** Jika belum ada berkas `.pt` di lokal, backend otomatis menyediakan mode `DSP + Indonesian Rule Parser (Fallback)` sehingga aplikasi tetap dapat diuji penuh.

## 4. Instalasi Frontend (React + TypeScript + Vite)

```bash
cd frontend
npm install
```

## 5. Menjalankan Aplikasi

### Mode Pengembangan (2 Terminal: FastAPI + Vite HMR)

Terminal 1 (Backend FastAPI di `http://127.0.0.1:8000`):

```bash
source .venv/bin/activate
uvicorn wadidaw.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 (Frontend React di `http://127.0.0.1:5173`):

```bash
cd frontend
npm run dev
```

Buka `http://127.0.0.1:5173` di browser (Vite otomatis meneruskan permintaan `/api/*` ke FastAPI).

### Mode Produksi Satu Server

Build bundle statis React sekali, lalu jalankan FastAPI saja:

```bash
cd frontend && npm run build && cd ..
source .venv/bin/activate
uvicorn wadidaw.api.main:app --host 127.0.0.1 --port 8000
```

Buka `http://127.0.0.1:8000`.

## 6. Alur Penggunaan Aplikasi

1. Pilih model aktif pada bilah atas (otomatis memilih checkpoint produksi AST + IndoBERT bila tersedia).
2. Unggah 4 berkas stem (`vocals`, `drums`, `bass`, `other` dalam format WAV/FLAC) secara individual atau sekaligus, atau pilih lagu demo dari `MUSDB18-HQ` bila tersedia di lokal.
3. Masukkan instruksi mixing Bahasa Indonesia (atau klik salah satu preset cepat), lalu pilih mode segmen analisis (`Otomatis Segmen Paling Aktif`, `Multi-Jendela`, atau `Manual`) dan pengaturan **Safety Peak Limiter (`-1.0 dBFS`)**.
4. Klik **Proses Gain Staging**.
5. Tinjau gain prediksi per stem pada **Console Gain 4 Stem**, lakukan penyesuaian fader manual jika diinginkan (**Terapkan Fader**), bandingkan audio secara sinkron lewat **A/B Player (Original 0 dB vs WadiDAW Mix)**, lalu unduh `final_mix.wav` (44.1 kHz Stereo PCM-16).
