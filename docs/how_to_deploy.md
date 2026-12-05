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

Untuk **Split**, tempatkan `best.pt` dan `inference.json` dari notebook HTDemucs di `outputs/production/split/`. Jalankan satu proses Uvicorn agar antrean dan sesi pemisahan berada di proses yang sama. Stem disimpan sementara dan dapat dipakai ulang dalam sesi Studio hingga 30 menit tanpa aktivitas atau sampai digantikan oleh hasil pemisahan yang lebih baru.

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
2. Pilih **+ → Upload** untuk mengisi empat stem di **Mix** atau memilih satu lagu WAV/FLAC di **Split** (maksimal 120 MB dan 10 menit). Klik **Pisahkan Stem** untuk mengisi empat slot di **Mix**. Tiap stem hasil pemisahan bisa diunduh. Gunakan **+ → Hapus** di **Split** untuk melepas lagu pilihan atau **+ → Demo** untuk menggunakan lagu dari `MUSDB18-HQ`.
3. Masukkan instruksi mixing Bahasa Indonesia (atau klik salah satu preset cepat), lalu pilih mode segmen analisis (`Otomatis Segmen Paling Aktif`, `Multi-Jendela`, atau `Manual`) dan pengaturan **Safety Peak Limiter (`-1.0 dBFS`)**.
4. Klik **Proses Gain Staging**.
5. Tinjau gain per stem di mixer, sesuaikan fader jika perlu, lalu bandingkan A dan B di player. Untuk stem hasil **Split**, A memutar lagu unggahan sesuai rentang waktu hasil mix. Unduh hasil melalui tombol download.

## 7. CI/CD dan image container

GitHub Actions menjalankan suite backend CPU, membangun React, dan memeriksa halaman Studio serta `/api/health` dalam container. Dua tes yang membaca WAV MUSDB18-HQ dijalankan ketika dataset tersedia di lingkungan pengujian. Tes manifest dan tes audio sintetis juga berjalan di CI.

Push ke `main` yang lulus pemeriksaan menerbitkan `ghcr.io/savitar393/wadidaw-studio` dengan tag commit dan tag `main`. Untuk mencoba image secara lokal dengan model produksi dan penyimpanan akun yang persisten, jalankan dari root proyek.

```bash
docker run --rm -p 127.0.0.1:8000:8000 \
  --mount type=volume,source=wadidaw-state,target=/app/data/cache \
  --mount "type=bind,source=$PWD/outputs/production,target=/app/outputs/production,readonly" \
  ghcr.io/savitar393/wadidaw-studio:main
```

Checkpoint dimuat dari mount. Image bisa dijalankan tanpa mount model memakai mixer DSP, sementara **Split** memerlukan `split/best.pt` dan `split/inference.json`. Untuk menguji image sebelum rilis, gunakan `docker build -t wadidaw-studio .` dan ganti nama image di perintah di atas.

### Azure Container Apps

Workflow dapat memperbarui revision pada Container App yang sudah disiapkan. Atur repository variable `AZURE_DEPLOY_ENABLED` ke `true` setelah target tersedia. Gunakan environment GitHub `production` dengan secrets `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, dan `AZURE_SUBSCRIPTION_ID`, serta variables `AZURE_RESOURCE_GROUP` dan `AZURE_CONTAINER_APP`. Konfigurasikan federated credential untuk environment `production` dan berikan identitas akses untuk memperbarui app tersebut.

Di Azure, arahkan ingress ke port `8000`, jalankan satu replika, dan beri app akses pull ke GHCR jika paket bersifat privat. Mount penyimpanan akun di `/app/data/cache` dengan akses tulis untuk UID `10001`, dan mount model di `/app/outputs/production`. Library menyimpan metadata ke SQLite. Audio sesi mix dan stem hasil split disimpan sementara selama replika aktif.
