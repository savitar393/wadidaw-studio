# WadiDAW Studio — Text-Guided Automatic Gain Staging

Sistem pencampuran musik (*gain staging* 4 stem) berbasis instruksi teks Bahasa Indonesia menggunakan pendekatan **Supervised Multimodal Regression** pada dataset **MUSDB18-HQ**.

## Training empat encoder dengan seluruh prompt

Buka [notebook eksperimen](notebooks/1_audio_encoder_experiment_unified.ipynb) di Kaggle atau Colab dengan GPU. Di Kaggle, aktifkan Internet dan tambahkan `deathstrawberry/waveform16k` sebagai Input. Di Colab, gunakan Drive untuk menyimpan hasil antar-sesi.

Notebook menggabungkan seluruh pasangan audio–prompt dalam split asal. Cell 3 membangun manifest di `data/cache/prompts_full/` dan mencetak jumlahnya.

| Split | Prompt unik | Pasangan audio–prompt |
|---|---:|---:|
| Train | 668 | 6.400 |
| Validasi | 251 | 1.600 |
| Test sintetis | 349 | 4.000 |

Totalnya 1.268 prompt unik. Evaluasi final juga memakai 200 sampel `test_human` terpisah. Kedua kumpulan prompt memakai cuplikan audio yang sama. Pada train, masing-masing menyumbang 3.200 pasangan per epoch.

1. Di **Cell 1**, pilih `MEMBER` sesuai encoder. Gunakan `1` untuk CNN scratch dan tugas tambahan IndoBERT text-only, `2` untuk AST, `3` untuk MERT, atau `4` untuk BEATs.
2. Pilih `PHASE = "phase1"` dan **Run All** untuk baseline dan tuning audio. Setelah selesai, gunakan member yang sama dan ulangi **Run All** dengan `"phase2"` untuk tuning teks, lalu `"phase3"` untuk training final dan evaluasi dengan seed 42, 123, dan 2026. Keempat member dapat bekerja paralel.
3. Hasil setiap sesi ada di `outputs/experiments_full/m<MEMBER>_<PHASE>/`. Contohnya, hasil tuning MERT ada di `m3_phase2/stages/`, metrik final di `m3_phase3/test_ablation/`, dan bobot di `m3_phase3/checkpoints/bimodal_final_mert_seed42.pt`.
4. Pada checkout lokal yang sama atau Drive bersama, fase berikutnya menemukan hasil sebelumnya secara otomatis. Untuk sesi Kaggle baru, pasang ZIP ringan fase sebelumnya sebagai Input, misalnya `experiments_full_m3_phase1.zip`. Jika melanjutkan Phase 3 di VM baru, pasang ZIP hasil dan ZIP checkpoint dari sesi Phase 3 yang tersimpan. Gunakan `FORCE_RERUN = False` agar run yang sudah selesai dapat dipakai kembali.
5. Untuk laporan tim, kumpulkan ZIP ringan dari ketiga fase keempat member. Pasang sebagai Input, atau ekstrak ke `outputs/experiments_full/` di checkout lokal. Jalankan `PHASE = "report_only"` sekali. Buka `outputs/experiments_full/summary/reports/table4_final_test_ablation.csv` untuk metrik test lintas encoder.

Di Kaggle, folder repo berada di `/kaggle/working/wadidaw-studio/` dan ZIP unduhan di `/kaggle/working/`. Di Colab, salinan permanen per fase berada di `MyDrive/ml_dabd_nlp/ml/2.Dokumentasi/experiments_full/` jika pengaturan Drive menggunakan nilai bawaan.

---

## Stage 3A · Panning dan stereo width

Siapkan paket Colab dari root proyek dengan environment Python aktif. Builder membaca empat stem asli MUSDB18-HQ dan timestamp manifest Gain/EQ.

```bash
python -m scripts.build_stereo_cache --zip-out data/cache/waveform16k_stereo.zip
python -m scripts.package_pan_colab
python -m unittest scripts.test_pan_stage3 -v
```

Salin `waveform16k_stereo.zip` dan `stage3a_source.zip` dari `data/cache/` ke `MyDrive/wadidaw-pan/`. Jalankan [notebook panning](notebooks/4_train_panning.ipynb) di Colab L4. Notebook memeriksa cache dan kemampuan model mempelajari 32 contoh tetap, membandingkan dua encoder pada validation, mengulang encoder terpilih dengan dua seed tambahan, lalu mengekspor checkpoint dan metrik. Hasil training lokal tersimpan di `outputs/pan/<encoder>/seed_<seed>/`.

Bank `test_curated_pan` berisi 1.500 instruksi berbahasa Indonesia untuk 47 lagu dari artis di luar train dan validation. Kedua mode dievaluasi dengan audio dan instruksi yang sama. Pada Auto-Balance, metrik kebocoran netral membandingkan kontrol dari instruksi gain/EQ dengan kontrol dari prompt kosong pada audio yang sama.

## Ringkasan Arsitektur

- **Input:** 4 stem audio (`vocals.wav`, `drums.wav`, `bass.wav`, `other.wav`) + prompt teks Bahasa Indonesia (contoh: `"vokal paling menonjol, bass agak mundur, drum seimbang"`).
- **Representasi Audio:** Log-Mel Spectrogram `(4, 64, 800)` pada 16 kHz mono (durasi excerpt 8 detik) dengan skala dBFS global yang mempertahankan informasi *loudness* absolut tiap stem.
- **Label Multimodal:**
  - $L_{\text{ref}} = \text{mean}(L_{\text{active}})$
  - $g_i^* = \text{clip}(L_{\text{ref}} + r_i - L_i, -18, 12)\text{ dB}$ (dengan *silence gating* `> -45 dBFS` sehingga stem hening di-mask `0 dB`).
- **Model yang Dibandingkan (`wadidaw/models/`):**
  - **M1 (`LateFusionScratchModel`):** Shared-Stem CNN (scratch) + Text Encoder $\rightarrow$ Concat + MLP $\rightarrow g^*$ (beserta ablasi `m1_audio_only` dan `m1_text_only`).
  - **M2 (`LateFusionPretrainedModel`):** YAMNet (frozen, AudioSet, 1024-d frame embeddings pooled mean+max) + MiniLM (frozen) $\rightarrow$ Concat + MLP $\rightarrow g^*$. Backend `panns` (PANNs CNN14) dan `cnn14` lama tetap tersedia.
  - **M3 (`StructuredTwoBranchModel` — Model Utama):** Audio CNN $\rightarrow \hat{L}$ (4), Text MLP $\rightarrow \hat{r}$ (4, $\sum \hat{r}_i = 0$), digabung secara analitik $\hat{g}_i = \hat{L}\_{\text{ref}} + \hat{r}_i - \hat{L}_i$ dengan *multi-task auxiliary loss*.
  - **M4 (`CrossAttentionGainModel`):** Token klausa teks sebagai *Queries* dan token spasi-waktu stem audio sebagai *Keys/Values* melalui *Multi-Head Cross-Attention*.
  - **M5 (`FiLMConditionedModel`):** *Feature-wise Linear Modulation* ($\gamma \cdot F + \beta$) dari embedding teks terhadap peta fitur CNN.
- **Rendering Akhir:** Menggunakan stem asli **44.1 kHz stereo** melalui [`render_stereo`](wadidaw/stereo_mixer.py).

---

## Struktur Direktori

```text
wadidaw-studio/
├── frontend/                        # Aplikasi web React + TypeScript + Vite (Studio UI)
├── configs/
│   ├── m1.yaml                      # Konfigurasi M1 + ablasi
│   ├── m2.yaml                      # Konfigurasi M2
│   ├── m3.yaml                      # Konfigurasi M3 (Model Utama)
│   └── m4.yaml                      # Konfigurasi M4
├── data/
│   ├── raw/musdb18hq/               # Dataset MUSDB18-HQ (100 train, 50 test)
│   ├── splits/musdb18hq_v1.json     # Split 80 train / 20 val / 50 test (artist-disjoint)
│   ├── prompts/                     # Bank prompt & manifest sampel multimodal
│   └── cache/logmel/                # Cache log-mel (4, 64, 800) dalam float16 (.npy)
├── docs/
│   └── how_to_deploy.md             # Panduan deployment lokal React + FastAPI
├── notebooks/
│   ├── 1_audio_encoder_experiment_unified.ipynb
│   └── 2_retrain_production_ast.ipynb
├── outputs/
│   ├── experiments_full/            # Hasil eksperimen 4 encoder + summary/
│   ├── production/                  # Checkpoint & evaluasi retrain produksi (>5 epoch)
│   ├── checkpoints/                 # Bobot model lama (*_best.pt)
│   ├── training/                    # Log kurva training (.csv) dan detail evaluasi (.json)
│   ├── m1_results.csv               # Tabel hasil baseline & ablasi M1
│   └── main_results.csv             # Tabel hasil perbandingan utama (mean ± std)
├── scripts/
│   ├── aggregate_experiments_full.py# Agregasi lokal outputs/experiments_full/summary/
│   ├── train_production_ast.py      # Retrain produksi AST + IndoBERT (>5 epoch)
│   ├── eval_production_model.py     # Error analysis & audit clipping EncoderProbeModel
│   ├── create_song_splits.py        # Generator split manifest & bank prompt
│   ├── build_dataset.py             # Ekstraktor cache log-mel & sampel multimodal
│   ├── build_panns_cache.py         # Cache fitur frozen PANNs CNN14 untuk M2 (opsional)
│   ├── build_yamnet_cache.py        # Cache fitur frozen YAMNet untuk M2
│   ├── train_models.py              # Script training & evaluasi M1–M5 + baseline
│   ├── error_analysis.py            # Analisis error per stem/prompt/lagu (M2)
│   ├── eval_clipping.py             # Evaluasi peak & clipping audio (M2)
│   ├── merge_main_results.py        # Merge baris model ke outputs/main_results.csv
│   ├── compare_m1.py                # Pembanding/papan peringkat run M1 (pairwise & --runs)
│   ├── test_data_pipeline.py        # Unit test pipeline data & prompt
│   ├── test_models_and_training.py  # Unit test model, loss, & training
│   ├── test_production_stack.py     # Unit test EncoderProbeModel, augmentasi, & FastAPI
│   └── test_stereo_mixer.py         # Unit test DSP stereo renderer
├── wadidaw/
│   ├── api/                         # Backend REST API FastAPI
│   ├── app/                         # Pipeline inferensi multimodal & safety limiter
│   ├── data/                        # Modul MUSDB18-HQ, fitur, prompt, augmentasi
│   ├── models/                      # EncoderProbeModel (AST+IndoBERT) & model M1–M5
│   ├── training/                    # Trainer & evaluator (parameter, spektral, teks)
│   └── stereo_mixer.py              # Differentiable W3C stereo renderer
└── requirements.txt
```

---

## Cara Menjalankan

### 1. Persiapan Environment
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Membuat Split Manifest & Cache Dataset MUSDB18-HQ
```bash
python -m scripts.create_song_splits
python -m scripts.build_dataset --workers 6
```

### 3. Menjalankan Unit Tests
```bash
python -m unittest scripts/test_stereo_mixer.py scripts/test_data_pipeline.py scripts/test_models_and_training.py
```

### 4. Melatih & Mengevaluasi Model (M1–M4 + Ablasi)

Setup default (proyek lama, batch 64):

```bash
python -m scripts.train_models --models m1 m1_audio_only m1_text_only m2 m3 m4 --seeds 42 123 2026 --epochs 25
```

> ⚠️ `train_models.py` menulis ulang `outputs/main_results.csv`, `outputs/per_seed_results.csv`, dan `outputs/m1_results.csv`. Gunakan `--out-dir` (sejak patch M1) supaya hasil lama tidak tertimpa.

#### 4a. Baseline M1 (Anggota 2) — batch kecil + AMP + gradient accumulation

Semua konfigurasi diatur via CLI; `configs/*.yaml` bersifat dokumentasi (bukan sumber konfigurasi) dan sengaja dibiarkan apa adanya — termasuk `configs/m1.yaml` yang masih menulis `batch_size: 16`. Setelan efektif untuk VRAM 4 GB diatur lewat CLI: `--batch-size 8 --grad-accum 8` agar *effective batch* tetap 64 seperti baseline lama.

```bash
# E1 — uji kesetaraan akumulasi (6 epoch)
python -m scripts.train_models --models m1 m1_audio_only m1_text_only \
  --batch-size 8 --grad-accum 8 --epochs 6 --patience 3 \
  --run-prefix m1e1 --out-dir outputs/m1_v2

# E2 — baseline utama (30 epoch)
python -m scripts.train_models --models m1 \
  --batch-size 8 --grad-accum 8 --epochs 30 --patience 5 \
  --run-prefix m1e2 --out-dir outputs/m1_v2
```

#### 4b. Tuning kecil M1 (1 seed per kandidat)

```bash
python -m scripts.train_models --models m1 --seeds 42 \
  --batch-size 8 --grad-accum 8 --epochs 50 --patience 8 \
  --run-prefix tune_ep50 --out-dir outputs/m1_tuning
# varian lain: --dropout 0.0 | --dropout 0.3 | --hidden-dim 128 | --hidden-dim 512
#              --lr 5e-4 | --weight-decay 1e-3   (tetap epochs 50, patience 8)
# pemenang tuning: --dropout 0.0 (tune_drop0_ep50) -> lihat outputs/m1_tuning_leaderboard.csv
```

> ℹ️ `train.py` menolak menimpa output yang sudah ada (`FileExistsError: Output already exists: ...`). Untuk mengulang prefix yang sama (`--run-prefix`), tambahkan `--overwrite`; kalau tidak, ganti prefix. `outputs/checkpoints/` dan `outputs/training/` selalu menampung hasil tiap prefix secara terpisah, sehingga baseline resmi (`m1_seed*`, `m1e1_*`, `m1e2_*`) aman.

#### 4c. Menjalankan final 3 seed + ablasi

```bash
python -m scripts.train_models --models m1 m1_audio_only m1_text_only \
  --seeds 42 123 2026 --batch-size 8 --grad-accum 8 --epochs 50 --patience 8 \
  --dropout 0.0 --run-prefix m1final --out-dir outputs/m1_final
# outputs/m1_final/m1_results.csv  -> outputs/m1_results.csv (sudah di-merge)
```

#### 4d. Membandingkan run M1 (`scripts/compare_m1.py`)

```bash
# Pairwise (baseline lama vs kandidat), per-seed + summary mean±std
python -m scripts.compare_m1 --baseline "m1_seed{seed}" \
  --candidate "m1e2_m1_seed{seed}" --out outputs/m1_e2_vs_e0.csv

# Leaderboard banyak kandidat (mis. hasil tuning, 1 seed)
python -m scripts.compare_m1 --baseline "m1e2_m1_seed{seed}" --seeds 42 \
  --runs "tune_ep50_m1_seed{seed},tune_drop30_m1_seed{seed},tune_hid512_m1_seed{seed}" \
  --out outputs/m1_tuning_leaderboard.csv
```

Catatan: hasil artefak lama tetap tersimpan — `outputs/m1_v2/` (E1/E2), `outputs/m1_tuning/`, `outputs/m1_final/`, dan `outputs/m1_results_e0.csv` (cadangan tabel E0).

> **Pemetaan deliverable (brief Anggota 2 → repo):** `models/m1_late_fusion.py` ≡ `wadidaw/models/fusion.py` → `LateFusionScratchModel` (plus ablasi `m1_audio_only`/`m1_text_only`); `configs/m1.yaml`; `outputs/m1_results.csv`.

#### 4e. M2 — Late Fusion Pretrained (YAMNet + MiniLM)

**Pemetaan deliverable (brief Anggota 3 → repo):** `models/m2_pretrained_fusion.py` ≡ `wadidaw/models/fusion.py` → `LateFusionPretrainedModel`; hasil di `outputs/m2_final/` dan `outputs/error_analysis.md`.

M2 memakai dua encoder pretrained yang **frozen**:
- **Audio:** YAMNet (TF Hub `google/yamnet`, ~17 MB; input **waveform 16 kHz mono**, embedding frame 1024-d → pooled mean+max = 2048-d). Fitur `(4, 2049)` di-cache sekali agar training di VRAM 4 GB cepat. Backend alternatif `--panns` (PANNs CNN14, 2048-d) tetap tersedia untuk perbandingan.
- **Teks:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d).

```bash
pip install tensorflow tensorflow-hub sentence-transformers   # sekali
# jika handle TF Hub gagal: --yamnet-model <path-lokal-atau-handle-kaggle>
# atau set env YAMNET_MODEL

# 4e.1 Bangun cache fitur YAMNet (sekali; YAMNet diekstrak per excerpt unik)
python -m scripts.build_yamnet_cache --pool mean_max
# -> data/cache/yamnet/*.npy + data/prompts/*_yamnet_samples.json
```

```bash
# 4e.2 Tuning kecil M2 (1 seed, 50 epoch, patience 8, batch 16x4 = 64)
python -m scripts.train_models --models m2 --seeds 42 --yamnet \
  --text-backend huggingface --batch-size 16 --grad-accum 4 \
  --epochs 50 --patience 8 --run-prefix tune_m2_d015 \
  --out-dir outputs/m2_tuning
# varian lain: --dropout 0.0 | --dropout 0.3 | --hidden-dim 512
#              --lr 5e-4 | --weight-decay 1e-3

# Leaderboard kandidat (setelah semua run selesai; 1 seed)
python -m scripts.compare_m1 --baseline "tune_m2_d015_m2_seed{seed}" --seeds 42 \
  --runs "tune_m2_d0_m2_seed{seed},tune_m2_d03_m2_seed{seed},tune_m2_hid512_m2_seed{seed},tune_m2_lr5e4_m2_seed{seed},tune_m2_wd1e3_m2_seed{seed}" \
  --out outputs/m2_tuning_leaderboard.csv
```

```bash
# 4e.3 Final 3 seed dengan konfigurasi pemenang tuning
python -m scripts.train_models --models m2 --seeds 42 123 2026 --yamnet \
  --text-backend huggingface --batch-size 16 --grad-accum 4 \
  --epochs 50 --patience 8 --dropout 0.15 \
  --run-prefix m2final --out-dir outputs/m2_final
```

```bash
# 4e.4 Error analysis (per stem / prompt / lagu) + clipping audio
python -m scripts.error_analysis --run-prefix m2final --yamnet \
  --out-dir outputs/m2_final --report outputs/error_analysis.md

python -m scripts.eval_clipping --run-prefix m2final --yamnet \
  --split test_human --out outputs/m2_final/clipping.csv

# 4e.5 Ganti baris m2 di tabel tim tanpa menyentuh m1/m3–m5
python -m scripts.merge_main_results \
  --source outputs/m2_final/main_results.csv --models m2 \
  --target outputs/main_results.csv --backup
```

> i️ `--yamnet` (atau `--panns`) mengganti manifest ke `*_yamnet_samples.json` / `*_panns_samples.json` dan memilih backend audio yang sesuai. `--m2-backend {yamnet,panns,cnn14}` bisa memaksa backend tertentu; `cnn14` tetap tersedia sebagai fallback tanpa cache (backbone CNN14-style frozen pada log-mel).

### 5. Menjalankan Aplikasi Deployment Lokal (React + FastAPI)
```bash
# Terminal 1: Backend FastAPI
uvicorn wadidaw.api.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Frontend React + Vite
cd frontend && npm install && npm run dev
```
Lihat panduan lengkap di [docs/how_to_deploy.md](docs/how_to_deploy.md).
