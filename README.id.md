<div align="center">

<img src="frontend/src/assets/logo.png" alt="WadiDAW Studio" width="88" />

<h1>WadiDAW Studio</h1>

<p><strong>Deskripsikan mix yang Anda inginkan. Render stem studio dalam hitungan detik.</strong></p>
<p>Mixing musik 4-stem berbasis instruksi Bahasa Indonesia: pemisahan stem, gain staging, EQ 3-band, panning stereo, dan rendering studio 44,1 kHz.</p>

<p>
  <a href="https://www.rafah-dev.com"><img src="https://img.shields.io/badge/Live-rafah--dev.com-1348d8?style=flat&logo=googlechrome&logoColor=white" alt="Live Demo" /></a>
  <a href="https://github.com/savitar393/wadidaw-studio/actions/workflows/studio.yml"><img src="https://github.com/savitar393/wadidaw-studio/actions/workflows/studio.yml/badge.svg" alt="CI/CD" /></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-2.14%20CPU-ee4c2c?style=flat&logo=pytorch&logoColor=white" alt="PyTorch 2.14 CPU" />
  <img src="https://img.shields.io/badge/Stack-FastAPI%20%2B%20React%2019-009688?style=flat" alt="FastAPI dan React 19" />
</p>

<p>
  <a href="#fitur-utama">Fitur Utama</a> ·
  <a href="#arsitektur">Arsitektur</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="#mulai-cepat">Mulai Cepat</a> ·
  <a href="#reproduksibilitas">Reproduksibilitas</a> ·
  <a href="#hak-cipta">Hak Cipta</a>
</p>

<p>
  <a href="README.md">English</a> · <strong>Bahasa Indonesia</strong>
</p>

</div>

---

**WadiDAW Studio** mengubah instruksi mixing Bahasa Indonesia (seperti `"vokal paling menonjol, bass agak mundur, drum seimbang"`) menjadi hasil mixing 4-stem terkalibrasi. Dilatih pada **MUSDB18-HQ**, sistem ini memadukan encoder audio modern dengan IndoBERT dalam aplikasi web yang aktif di **[www.rafah-dev.com](https://www.rafah-dev.com)**.

## Fitur Utama

- **Lagu Utuh atau 4 Stem:** Unggah satu lagu stereo untuk pemisahan 4 stem secara asinkron dengan HTDemucs resmi Meta (`955717e8`), atau muat stem `vocals`, `drums`, `bass`, dan `other` secara langsung.
- **Kontrol Mixing Multimodal:** Pilih empat encoder gain hasil fine-tuning (`CNN Scratch`, `MERT`, `AST`, `BEATs` + IndoBERT), EQ 3-band opsional (`Spectral CNN`, `CLAP HTSAT`), pan/width stereo (`Stereo-CNN`), serta DSP rule fallback.
- **Konsol Studio 44,1 kHz:** Sesuaikan fader manual dengan *re-render* instan, bandingkan A/B Original vs. AI Mix secara sinkron per sampel bersama spektrum langsung, dan jaga output bebas clipping lewat headroom limiter `-1,0 dBFS`.
- **Stack Web Mandiri:** Frontend React 19 + TypeScript + Tailwind v4 di atas FastAPI dan SQLite (WAL) dengan auth JWT, RBAC, Library, feed Explore, serta pemuatan model offline (`HF_HUB_OFFLINE=1`).

## Arsitektur

```mermaid
flowchart LR
    UI["React 19 + Vite SPA"] -->|"HTTPS"| Proxy["Caddy Auto-TLS"]
    Proxy -->|"127.0.0.1:8000"| API["FastAPI + SQLite (WAL)"]
    API --> Split["Antrean HTDemucs 4-Stem"]
    Split --> Mix["Gain · EQ 3-Band · Pan/Width"]
    Mix --> DSP["Renderer Stereo 44,1 kHz<br/>+ Limiter -1,0 dBFS"]
    DSP -->|"WAV / MP3"| UI
```

Setiap model gain memakai kepala **Structured Two-Branch (M3)** atas cuplikan stem mono 16 kHz berdurasi 8 detik (`waveform16k`) plus 7 fitur level eksplisit, lalu menerapkan gain prediksi pada stem asli **44,1 kHz stereo** melalui [`wadidaw/stereo_mixer.py`](wadidaw/stereo_mixer.py):

$$
L_{\text{ref}} = \frac{1}{|A|} \sum_{i \in A} L_i, \qquad \hat{g}_i = \text{clip}\left(\hat{L}_{\text{ref}} + \hat{r}_i - \hat{L}_i,\, -18,\, 12\right)\text{ dB}
$$

Himpunan $A = \{i \mid L_i > -45\text{ dBFS}\}$ menandai stem hening ke `0 dB`, cabang audio menaksir loudness tiap stem $\hat{L}_i$, dan IndoBERT memprediksi target keseimbangan bernilai jumlah nol $\hat{r}_i$ ($\sum_{i \in A} \hat{r}_i = 0$).

## Benchmark

Dievaluasi pada **MUSDB18-HQ** (`80` lagu train / `20` validasi / `50` test; `1.268` prompt unik, nol tumpang-tindih lagu maupun prompt).

| Model Gain Produksi (`12 epoch`, `seed 42`) | Peran | Val MAE (dB) | Test Human MAE | Adherence | Test Synth MAE | CPU (8 dtk) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **MERT + IndoBERT** | Akurasi Test Terbaik | 0,3640 | **0,2439 dB** | 93,0% | **0,3836 dB** | ~2,9 dtk |
| **CNN Scratch + IndoBERT** | Default Produksi | **0,3399** | 0,2888 dB | 93,0% | 0,4183 dB | **~0,3 dtk** |
| **AST + IndoBERT** | Pretrained Spektrogram | 0,3873 | 0,3020 dB | 90,5% | 0,4433 dB | ~7,2 dtk |
| **BEATs + IndoBERT** | Pretrained Audio Token | 0,5011 | 0,3617 dB | **95,0%** | 0,4382 dB | ~3,2 dtk |

Modul tambahan: **EQ 3-Band v2** (`Spectral CNN`) meraih MAE `0,2148 dB` (`98,1%` akurasi arah) pada `test_human_eq`; **Panning v2.1** (`Stereo-CNN`, Auto-Balance) mencapai Pan MAE `0,0308` / akurasi arah `91,3%` pada `test_curated_pan` (`dsp` tetap default sesuai quality gate); **HTDemucs** (`955717e8`) mencapai rata-rata BSSEval v4 SDR `8,793 dB` pada 50 lagu test MUSDB18-HQ.

<details>
<summary><strong>Seleksi Encoder 5 Epoch &amp; Ablasi Modalitas (3 Seed: 42, 123, 2026)</strong></summary>

Pada protokol seleksi OFAT 5 epoch, **AST + IndoBERT** unggul di Stage 4 (`0,6669 dB` val MAE vs. `0,7652 dB` pada `cnn_scratch`). Mematikan salah satu cabang saat inferensi menurunkan akurasi secara drastis:

| Varian | Encoder | Test Human MAE (dB) | Test Synth MAE (dB) | Human Adherence |
| :--- | :--- | ---: | ---: | ---: |
| Unimodal Audio (Terbaik Stage 1) | `cnn_scratch` | 2,1185 ± 0,0160 | 2,2183 ± 0,0073 | 5,17% |
| Unimodal Text (Terbaik Stage 2) | `none` | 3,5498 ± 0,0485 | 3,5435 ± 0,0788 | 3,17% |
| Bimodal Baseline (Default Params) | `ast` | 2,1415 ± 0,0441 | 2,2119 ± 0,0141 | 6,83% |
| **Bimodal Final (Pemenang Stage 4)** | **`ast`** | **1,2932 ± 0,2528** | **0,8626 ± 0,1886** | **44,50%** |
| Modality Removal (Tanpa Audio / Tanpa Teks) | `ast` | 3,3804 / 2,1944 | 3,3379 / 2,2784 | 1,83% / 5,17% |

</details>

## Mulai Cepat

Jalankan container produksi secara lokal (otomatis memakai DSP rule parser bila file `.pt` belum di-mount ke `outputs/production/`):

```bash
docker build -t wadidaw-studio:local .
docker run -d --name wadidaw-studio -p 127.0.0.1:8000:8000 \
  -e WADIDAW_AUTH_SECRET="$(openssl rand -hex 32)" \
  -v "$(pwd)/data/cache:/app/data/cache" \
  -v "$(pwd)/outputs/production:/app/outputs/production:ro" \
  wadidaw-studio:local

curl -fsS http://127.0.0.1:8000/api/health
```

Buka `http://127.0.0.1:8000` (dokumentasi OpenAPI di `/docs`). Produksi dijalankan pada satu Azure Linux VM ([`infra/main.bicep`](infra/main.bicep)) melalui [`.github/workflows/studio.yml`](.github/workflows/studio.yml) lengkap dengan 75 unit test CPU, publikasi GHCR, *health check*, dan *rollback* otomatis.

<details>
<summary><strong>Pengembangan Lokal, Pengujian, &amp; Konfigurasi Runtime</strong></summary>

```bash
# Backend (Python 3.12, PyTorch CPU)
python3.12 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchaudio==2.11.0
pip install -r requirements.txt
uvicorn wadidaw.api.main:app --host 127.0.0.1 --port 8000 --reload

# Frontend (Node 20+, terminal terpisah)
cd frontend && npm ci && npm run dev

# Rangkaian test offline (75 test) & cek bundle frontend
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s scripts -p "test_*.py" -v
cd frontend && npm run build
```

Environment variable utama: `WADIDAW_AUTH_SECRET`, `WADIDAW_CORS_ORIGINS`, `WADIDAW_GAIN_MODEL_CACHE_SIZE` (default `1` di Docker, `4` untuk RAM 16 GB), `WADIDAW_MAX_CONCURRENT_MIX` (`2`), `OMP_NUM_THREADS` (`2`), dan `HF_HUB_OFFLINE=1`. Lihat [`docs/how_to_deploy.md`](docs/how_to_deploy.md) untuk panduan deployment lengkap.

</details>

## Reproduksibilitas

- **Notebook Gain Terpadu:** [`notebooks/0_gain_staging_experiments_unified.ipynb`](notebooks/0_gain_staging_experiments_unified.ipynb) mendukung mode `verify_and_report` (audit anti-leakage, cek checkpoint offline, Tabel 1 sampai 6, 6 grafik) maupun `reproduce_training` (`SMOKE_TEST` atau training penuh Colab/Kaggle GPU).
- **Notebook per Tahap:** Seleksi Gain ([`1`](notebooks/1_audio_encoder_experiment_unified.ipynb)), Gain Produksi ([`2`](notebooks/2_retrain_production_ast.ipynb)), EQ 3-Band ([`3`](notebooks/3_train_eq_3band.ipynb)), Panning ([`4`](notebooks/4_train_panning.ipynb)), dan HTDemucs ([`5`](notebooks/5_finetune_htdemucs.ipynb)).
- **Catatan & Batasan:** Model teks neural difokuskan pada instruksi Bahasa Indonesia; file bobot `.pt` dikecualikan lewat [`.gitignore`](.gitignore); split train/validasi (80/20) bersifat *artist-disjoint*, sedangkan 3 artis (`Hollow Ground`, `Skelpolu`, `The Long Wait`) secara bawaan muncul di partisi resmi train dan test SigSep MUSDB18-HQ.

## Hak Cipta

Hak Cipta © 2026 **Kontributor WadiDAW Studio**. Seluruh hak dilindungi. Selama belum ada berkas `LICENSE` terpisah pada repositori ini, penggunaan komersial maupun distribusi ulang kode sumber asli dan bobot model terlatih memerlukan izin tertulis.

### Atribusi Pihak Ketiga

Seluruh dataset, checkpoint pretrained, dan komponen pihak ketiga tetap menjadi hak milik penulis masing-masing serta tunduk pada lisensi sumber aslinya:

- **MUSDB18-HQ** (Rafii et al.) sebagai dataset benchmark audio multitrack.
- **HTDemucs** (Meta Research) untuk pemisahan 4 stem pretrained (`955717e8`).
- **BEATs** (Copyright © 2022 Microsoft, Lisensi MIT) di-vendor pada [`wadidaw/models/beats/`](wadidaw/models/beats/).
- **IndoBERT** (IndoNLU), **AST** (MIT), **MERT-v1-95M** (M-A-P), dan **CLAP** (LAION) sebagai encoder pretrained.
