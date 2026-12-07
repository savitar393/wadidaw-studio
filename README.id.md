<div align="center">

<img src="frontend/src/assets/logo.png" alt="WadiDAW Studio" width="96" />

<h1>WadiDAW Studio</h1>

<p><strong>Mixing audio multimodal berbasis teks untuk produksi musik 4-stem.</strong></p>
<p>Pemisahan stem, gain staging otomatis, EQ 3-band, panning stereo, dan rendering studio 44,1 kHz dari instruksi bahasa Indonesia.</p>

<p>
  <a href="https://www.rafah-dev.com"><img src="https://img.shields.io/badge/Live-rafah--dev.com-1348d8?style=flat&logo=googlechrome&logoColor=white" alt="Live Demo" /></a>
  <a href="https://github.com/savitar393/wadidaw-studio/actions/workflows/studio.yml"><img src="https://github.com/savitar393/wadidaw-studio/actions/workflows/studio.yml/badge.svg" alt="CI/CD" /></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-2.14%20CPU-ee4c2c?style=flat&logo=pytorch&logoColor=white" alt="PyTorch 2.14 CPU" />
  <img src="https://img.shields.io/badge/Stack-FastAPI%20%2B%20React%2019-009688?style=flat" alt="FastAPI dan React 19" />
</p>

<p>
  <a href="https://www.rafah-dev.com">www.rafah-dev.com</a> ·
  <a href="docs/how_to_deploy.md">Panduan Deployment</a> ·
  <a href="notebooks/0_gain_staging_experiments_unified.ipynb">Eksperimen Reproducible</a>
</p>

<p>
  <a href="#fitur">Fitur</a> ·
  <a href="#arsitektur">Arsitektur</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="#mulai-cepat">Mulai Cepat</a> ·
  <a href="#konfigurasi">Konfigurasi</a> ·
  <a href="#ringkasan-api">API</a> ·
  <a href="#deployment">Deployment</a>
</p>

<p>
  <a href="README.md">English</a> · <strong>Bahasa Indonesia</strong>
</p>

</div>

---

WadiDAW Studio adalah workstation mixing multimodal *full-stack* yang dilatih pada dataset **MUSDB18-HQ**. Dari empat stem stereo (`vocals`, `drums`, `bass`, `other`) atau satu file lagu utuh, sistem memprediksi parameter gain, EQ 3-band, serta panning dan stereo width langsung dari instruksi teks Bahasa Indonesia (misalnya, `"vokal paling menonjol, bass agak mundur, drum seimbang"`), lalu merender audio stereo 44,1 kHz yang terkunci per sampel beserta pengaman headroom.

## Fitur

- **Pemisahan 4 Stem Otomatis:** Memecah lagu stereo utuh menjadi stem `vocals`, `drums`, `bass`, dan `other` secara asinkron menggunakan pretrained HTDemucs resmi Meta (`955717e8`).
- **Pilihan 4 Encoder Gain Staging:** Mendukung empat model multimodal hasil fine-tuning (`CNN Scratch`, `MERT`, `AST`, dan `BEATs`, masing-masing dipadukan dengan `indobenchmark/indobert-base-p1`) serta DSP rule parser berbasis aturan.
- **Kontrol EQ 3-Band & Spasial Stereo:** Menyediakan EQ 3-band berbasis teks (`Spectral CNN`, `CLAP HTSAT`, atau aturan DSP) dengan guardrail spektral serta prediksi pan/width stereo (`Stereo-CNN` atau aturan DSP spasial) dengan pengaman prompt netral.
- **Konsol Studio 44,1 kHz Interaktif:** Mendukung penyesuaian fader manual dan *re-render* instan (`POST /api/mix/{mix_id}/rerender`), pembandingan A/B Original vs. AI Mix yang sinkron per sampel, spektrum frekuensi langsung, dan headroom limiter `-1,0 dBFS`.
- **Runtime Produksi 100% Offline:** Seluruh model produksi dimuat dari direktori lokal `hf_assets/` dan modul BEATs lokal (`wadidaw/models/beats/`) dengan `HF_HUB_OFFLINE=1` tanpa unduhan saat startup.
- **Aplikasi Web Multi-Pengguna:** Frontend React 19 + TypeScript + Tailwind CSS v4 dengan backend FastAPI dan SQLite (mode WAL) untuk autentikasi JWT, RBAC, riwayat Library, feed Explore, like/save, dan profil kreator.

## Arsitektur

```mermaid
flowchart LR
    Client["React 19 + Vite SPA<br/>(Studio, Library, Explore)"] -->|"HTTPS"| Proxy["Caddy<br/>Reverse Proxy Auto-TLS"]
    Proxy -->|"127.0.0.1:8000"| API["Backend FastAPI<br/>GZip + Concurrency Semaphore"]
    API --> DB[("SQLite (WAL)<br/>Pengguna, Library, Feed")]
    API --> Split["HTDemucs 4-Stem<br/>Antrean Pemisahan Asinkron"]
    Split --> Mix["Mesin Mixing Multimodal<br/>Gain (4 Encoder) · EQ 3-Band · Pan/Width"]
    Mix --> DSP["Renderer Stereo 44,1 kHz<br/>+ Headroom Limiter -1,0 dBFS"]
    DSP -->|"Preview WAV / MP3"| Client
```

### Formulasi Gain Staging Structured Two-Branch

Seluruh model produksi gain staging memakai kepala **Structured Two-Branch (M3)** atas potongan stem mono 16 kHz berdurasi 8 detik (`waveform16k`) yang digabungkan dengan 7 fitur level eksplisit (RMS, energi spektral 3-band, peak, crest factor, dan status aktif):

$$
L_{\text{ref}} = \frac{1}{|A|} \sum_{i \in A} L_i, \qquad \hat{g}_i = \text{clip}\left(\hat{L}_{\text{ref}} + \hat{r}_i - \hat{L}_i,\, -18,\, 12\right)\text{ dB}
$$

Himpunan $A = \{i \mid L_i > -45\text{ dBFS}\}$ menandai stem hening agar di-mask ke `0 dB`. Cabang audio menaksir loudness tiap stem $\hat{L}_i$, sedangkan cabang teks IndoBERT memprediksi offset keseimbangan bernilai jumlah nol $\hat{r}_i$ ($\sum_{i \in A} \hat{r}_i = 0$). Rendering akhir menerapkan gain prediksi pada stem asli **44,1 kHz stereo** melalui [`wadidaw/stereo_mixer.py`](wadidaw/stereo_mixer.py).

## Benchmark

Seluruh model dievaluasi pada **MUSDB18-HQ** dengan pembagian *song-disjoint* dan *prompt-disjoint* (`80` lagu train / `20` validasi / `50` test; `668` prompt train / `251` validasi / `349` test sintetis / `200` test human).

### Gain Staging Produksi (`production_retrain_v1`, 12 Epoch, Seed 42)

Dilatih dengan augmentasi prompt komposisional anti-leakage (`HoldoutGuard`, `aug_prompt_prob=0.35`) dan *dynamic* `g0_db` pada setiap epoch.

| Model | Peran | Val MAE (dB) | Test Human MAE (dB) | Human Adherence | Test Synth MAE (dB) | Synth Adherence | Latensi CPU (8 dtk) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MERT + IndoBERT** | Akurasi Test Terbaik | 0,3640 | **0,2439** | 93,0% | **0,3836** | **89,65%** | ~2,9 dtk |
| **CNN Scratch + IndoBERT** | Default Produksi | **0,3399** | 0,2888 | 93,0% | 0,4183 | 86,90% | **~0,3 dtk** |
| **AST + IndoBERT** | Pretrained Spektrogram | 0,3873 | 0,3020 | 90,5% | 0,4433 | 86,35% | ~7,2 dtk |
| **BEATs + IndoBERT** | Pretrained Audio Token | 0,5011 | 0,3617 | **95,0%** | 0,4382 | 88,88% | ~3,2 dtk |

<details>
<summary><strong>Seleksi Encoder 5 Epoch &amp; Ablasi Modalitas (3 Seed: 42, 123, 2026)</strong></summary>

Pada protokol seleksi OFAT 5 epoch (`experiments_full_ofat_ep5_3d7e718839d417d8`), **AST + IndoBERT** meraih validasi MAE terbaik di Stage 4 (`0,6669 dB` dibanding `0,7652 dB` pada `cnn_scratch`). Mematikan salah satu modalitas saat inferensi menaikkan MAE secara tajam, membuktikan ketergantungan kedua modalitas:

| Varian | Encoder | Seed | Test Human MAE (dB) | Test Synth MAE (dB) | Human Adherence |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Unimodal Audio (Terbaik Stage 1) | `cnn_scratch` | 3 | 2,1185 ± 0,0160 | 2,2183 ± 0,0073 | 5,17% |
| Unimodal Text (Terbaik Stage 2) | `none` | 3 | 3,5498 ± 0,0485 | 3,5435 ± 0,0788 | 3,17% |
| Bimodal Baseline (Parameter Default) | `ast` | 3 | 2,1415 ± 0,0441 | 2,2119 ± 0,0141 | 6,83% |
| **Bimodal Final (Pemenang Stage 4)** | **`ast`** | **3** | **1,2932 ± 0,2528** | **0,8626 ± 0,1886** | **44,50%** |
| Modality Removal (Tanpa Cabang Audio) | `ast` | 3 | 3,3804 ± 0,1051 | 3,3379 ± 0,0754 | 1,83% |
| Modality Removal (Tanpa Cabang Teks) | `ast` | 3 | 2,1944 ± 0,0007 | 2,2784 ± 0,0003 | 5,17% |

</details>

### Modul Tambahan (EQ 3-Band, Panning Stereo, & Pemisahan Stem)

| Tugas | Model | Split Evaluasi | Metrik Utama | Status Produksi |
| :--- | :--- | :--- | :--- | :--- |
| **EQ 3-Band v2** | `Spectral CNN + IndoBERT` | `test_human_eq` (160) / `test_synth_eq` (4.000) | MAE **0,2148 dB** (dir acc 98,1%) / **0,4032 dB** | Aktif (default neural) |
| **EQ 3-Band v2** | `CLAP HTSAT + IndoBERT` | `test_human_eq` (160) / `test_synth_eq` (4.000) | MAE 0,2178 dB (dir acc 97,9%) / 0,4459 dB | Tersedia |
| **Panning & Width v2.1** | `Stereo-CNN + IndoBERT` | `test_curated_pan` (1.500, Auto-Balance) | Pan MAE 0,0308, Width MAE 0,0537, Dir Acc 91,3% | Tersedia (default `dsp` sesuai gate) |
| **Pemisahan Stem** | `HTDemucs` (`955717e8`) | Test MUSDB18-HQ (50 lagu, BSSEval v4) | Rata-rata SDR **8,793 dB** (Vocals 8,93; Drums 10,05; Bass 9,77; Other 6,42) | Aktif (pretrained dipertahankan) |

## Mulai Cepat

### Prasyarat

- **Docker:** Engine 24+ (untuk menjalankan container produksi dalam satu perintah), atau
- **Pengembangan Lokal:** Python `3.12`, Node.js `20+` (`npm`), dan `libsndfile1` (Linux/WSL).
- **Checkpoint Model (`.pt`):** Dikecualikan dari Git melalui [`.gitignore`](.gitignore). Tanpa file `.pt` lokal di `outputs/production/`, server tetap berjalan normal memakai DSP rule parser.

### Menjalankan dengan Docker

```bash
docker build -t wadidaw-studio:local .

docker run -d \
  --name wadidaw-studio \
  --restart unless-stopped \
  -p 127.0.0.1:8000:8000 \
  -e WADIDAW_AUTH_SECRET="$(openssl rand -hex 32)" \
  -v "$(pwd)/data/cache:/app/data/cache" \
  -v "$(pwd)/outputs/production:/app/outputs/production:ro" \
  wadidaw-studio:local
```

Verifikasi layanan sudah siap:

```bash
curl -fsS http://127.0.0.1:8000/api/health
```

Buka `http://127.0.0.1:8000` pada browser.

### Pengembangan Lokal (Linux / WSL)

```bash
# 1. Environment backend (FastAPI)
python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchaudio==2.11.0
pip install -r requirements.txt

uvicorn wadidaw.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Pada terminal kedua:

```bash
# 2. Dev server frontend (React 19 + Vite)
cd frontend
npm ci
npm run dev
```

Frontend berjalan di `http://127.0.0.1:5173` dan meneruskan `/api/*` ke backend FastAPI pada port `8000`.

### Pengujian & Verifikasi

```bash
# Unit test dan integration test backend (75 test, 100% offline)
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s scripts -p "test_*.py" -v

# Pemeriksaan TypeScript dan build produksi frontend
cd frontend && npm run build
```

## Konfigurasi

Perilaku runtime dikendalikan melalui environment variable berikut:

| Variabel | Default | Deskripsi |
| :--- | :--- | :--- |
| `WADIDAW_AUTH_SECRET` | File auto-generated | Kunci rahasia HMAC untuk token autentikasi JWT (gunakan 64 karakter hex eksplisit di produksi). |
| `WADIDAW_CORS_ORIGINS` | Origin localhost dev | Daftar origin browser tambahan dipisahkan koma (misalnya `https://www.rafah-dev.com,https://rafah-dev.com`). |
| `WADIDAW_GAIN_MODEL_CACHE_SIZE` | `2` (`1` di Dockerfile) | Jumlah maksimum encoder gain yang disimpan hangat di RAM (`1` untuk VM RAM 4 GB; `4` untuk VM RAM 16 GB). |
| `WADIDAW_MAX_CONCURRENT_MIX` | `2` | Batas maksimum proses inferensi `/api/mix` bersamaan menggunakan `asyncio.Semaphore`. |
| `OMP_NUM_THREADS` | `2` (Dockerfile) | Jumlah thread CPU PyTorch (sesuaikan dengan vCPU VM, misalnya `2` atau `4`). |
| `HF_HUB_OFFLINE` | `1` (Dockerfile) | Mematikan akses jaringan Hugging Face Hub agar inferensi 100% membaca `hf_assets/` lokal. |

## Ringkasan API

Dokumentasi OpenAPI interaktif tersedia di `/docs` saat dijalankan lokal.

| Kelompok | Endpoint |
| :--- | :--- |
| **Health & Model** | `GET /api/health`, `GET /api/models`, `GET /api/eq-models`, `GET /api/pan-models`, `GET /api/presets` |
| **Pemisahan Stem** | `POST /api/separations` (`202 Accepted`), `GET /api/separations/{id}`, `GET /api/separations/{id}/stems/{stem}` |
| **Mixing & Audio** | `POST /api/mix`, `POST /api/mix/{id}/rerender`, `GET /api/mix/{id}/audio`, `PUT /api/feedback` |
| **Library & Explore** | `GET/DELETE /api/library`, `POST /api/library/from-mix/{id}`, `GET/POST /api/explore/posts`, `PUT /api/explore/posts/{id}/like` |
| **Auth, Profil & Admin** | `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`, `PATCH /api/profile/me`, `GET /api/admin/overview` |

## Eksperimen Reproducible

Seluruh tahap pelatihan dan evaluasi dapat direproduksi ulang di lingkungan Lokal, Google Colab, maupun Kaggle GPU.

| Notebook / Skrip | Cakupan |
| :--- | :--- |
| [`notebooks/0_gain_staging_experiments_unified.ipynb`](notebooks/0_gain_staging_experiments_unified.ipynb) | **Notebook Terpadu Dual-Mode:** audit anti-leakage, cek checkpoint offline, Seleksi Gain (5 epoch, 4 encoder) + Retrain Produksi (12 epoch), Tabel 1 sampai 6, dan 6 grafik (`verify_and_report` + `reproduce_training` + `SMOKE_TEST`). |
| [`notebooks/1_audio_encoder_experiment_unified.ipynb`](notebooks/1_audio_encoder_experiment_unified.ipynb) | Seleksi OFAT paralel 4 anggota dan ablasi test 3 seed (Kaggle T4 x2 / Colab). |
| [`notebooks/2_retrain_production_ast.ipynb`](notebooks/2_retrain_production_ast.ipynb) | Launcher pelatihan produksi multi-encoder yang memanggil [`scripts/train_production_ast.py`](scripts/train_production_ast.py) dan [`scripts/eval_production_model.py`](scripts/eval_production_model.py). |
| [`notebooks/3_train_eq_3band.ipynb`](notebooks/3_train_eq_3band.ipynb) | Tahap 1 Text-Guided EQ 3-Band v2 (`Spectral CNN` vs. `CLAP HTSAT` vs. Rule Baseline). |
| [`notebooks/4_train_panning.ipynb`](notebooks/4_train_panning.ipynb) | Tahap 3A Panning & Stereo Width v2.1 (`Stereo-CNN` vs. `Text-Only` vs. Spatial Rule). |
| [`notebooks/5_finetune_htdemucs.ipynb`](notebooks/5_finetune_htdemucs.ipynb) | Fine-tuning HTDemucs v2 4-stem dan evaluasi 50 lagu BSSEval v4. |

Untuk membangun ulang split dataset dan cache audio dari direktori MUSDB18-HQ lokal (`data/raw/musdb18hq/`):

```bash
python -m scripts.create_song_splits
python -m scripts.build_dataset --workers 6
python -m scripts.build_stereo_cache --zip-out data/cache/waveform16k_stereo.zip
```

## Deployment

Layanan produksi berjalan pada satu **Azure Linux VM** di region `indonesiacentral` (diprovisioning secara deklaratif lewat [`infra/main.bicep`](infra/main.bicep)) yang menjalankan container Docker `wadidaw-studio` di `127.0.0.1:8000` di belakang **Caddy** dengan HTTPS otomatis Let's Encrypt pada **[www.rafah-dev.com](https://www.rafah-dev.com)**.

Pipeline GitHub Actions di [`.github/workflows/studio.yml`](.github/workflows/studio.yml) berjalan pada setiap push dan pull request:

1. **Test (`build`):** membangun target `test` dari `Dockerfile` dan menjalankan seluruh 75 test backend secara offline di CPU.
2. **Build & Smoke Check (`build`):** membangun image runtime gabungan React + FastAPI, menyalakan container, lalu memeriksa `/api/health` (`"status":"ok"`) dan `<title>WadiDAW`.
3. **Publish (khusus `main`):** mendorong `ghcr.io/savitar393/wadidaw-studio:<sha>` dan `:main` ke GitHub Container Registry.
4. **Deploy (`main` + `AZURE_DEPLOY_ENABLED=true`):** mengautentikasi VM ke GHCR memakai `GITHUB_TOKEN` sementara, menarik image baru sebelum mengganti `wadidaw-studio`, memverifikasi `/api/health` lokal (otomatis *rollback* ke image sebelumnya bila gagal), membersihkan image tak terpakai >24 jam, lalu memverifikasi URL HTTPS publik.

<details>
<summary><strong>Variables &amp; Secrets GitHub Actions untuk Auto-Deploy</strong></summary>

Atur di **Settings -> Environments -> `production`** (atau **Actions Variables / Secrets**):

- **Variables:** `AZURE_DEPLOY_ENABLED=true`, `AZURE_VM_HOST=<ip_publik_vm>`, `AZURE_VM_USER=azureuser`, `AZURE_PUBLIC_URL=https://www.rafah-dev.com`
- **Secrets:** `AZURE_VM_SSH_KEY` (private key SSH yang terdaftar di VM), `AZURE_VM_SSH_KNOWN_HOSTS` (opsional, disarankan hasil `ssh-keyscan -t ed25519,rsa <ip_publik_vm>`)

</details>

Lihat [`docs/how_to_deploy.md`](docs/how_to_deploy.md) untuk panduan deployment lokal dan manual.

## Struktur Proyek

```text
wadidaw-studio/
├── .github/workflows/studio.yml     # CI/CD: test CPU, build Docker, publish GHCR, deploy SSH Azure VM
├── Dockerfile                       # Build multi-stage (frontend Node 24 + runtime/test Python 3.12 CPU)
├── infra/main.bicep                 # Infrastruktur deklaratif Azure VM + VNet + NSG + IP statis
├── frontend/                        # SPA React 19 + TypeScript + Tailwind CSS v4 + Vite
├── wadidaw/
│   ├── api/                         # Route FastAPI, auth JWT/RBAC, SQLite (WAL), model registry
│   ├── app/                         # Pipeline inferensi multimodal, separator HTDemucs, headroom limiter
│   ├── data/                        # Loader MUSDB18-HQ, fitur 16 kHz / log-mel / EQ / stereo, HoldoutGuard
│   ├── models/                      # Gain (EncoderProbeModel + BEATs lokal), EQ, Pan, & baseline M1-M5
│   ├── training/                    # Trainer serta evaluator parameter, spektral, dan adherence
│   └── stereo_mixer.py              # Renderer stereo constant-power W3C yang diferensiabel
├── scripts/                         # Skrip training, evaluasi, pembuat cache, & 75 unit test offline
├── notebooks/                       # Notebook Gain terpadu (0) & notebook eksperimen per tahap (1-5)
├── data/
│   ├── splits/musdb18hq_v1.json     # Manifest split 80 train / 20 validasi / 50 test
│   └── prompts/                     # Bank prompt Bahasa Indonesia v1 + v2 (1.268 prompt unik)
└── outputs/
    ├── experiments_full/summary/    # Tabel & grafik agregasi Seleksi Gain 5 epoch
    └── production/                  # Metadata produksi, CSV evaluasi, & hf_assets (.pt di-ignore Git)
```

## Keterbatasan

- **Latensi Inferensi CPU:** Menjalankan pemisahan stem HTDemucs atau encoder Transformer (`AST`, `MERT`, `BEATs`) pada CPU membutuhkan beberapa detik per lagu; `CNN Scratch + IndoBERT` (`~0,3 dtk`) ditetapkan sebagai model gain default agar pengalaman mixing interaktif tetap responsif.
- **Cakupan Bahasa:** Encoder teks neural di-fine-tune khusus pada instruksi mixing Bahasa Indonesia; prompt berbahasa Inggris bergantung pada transfer lintas-bahasa parsial atau kata kunci rule parser.
- **Pembagian Benchmark MUSDB18-HQ:** Pemisahan `train`/`validation` (80/20) bersifat *artist-disjoint* dan seluruh split memiliki nol tumpang-tindih lagu maupun prompt, sementara 3 artis (`Hollow Ground`, `Skelpolu`, `The Long Wait`) secara bawaan muncul pada partisi resmi `train` dan `test` SigSep MUSDB18-HQ.
- **Penyimpanan Bobot Model:** File biner `.pt` dikecualikan dari Git dan perlu ditempatkan atau di-mount di `outputs/production/{gain,eq,pan,split}/` untuk mengaktifkan inferensi neural penuh.
