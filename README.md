<div align="center">

<img src="frontend/src/assets/logo.png" alt="WadiDAW Studio" width="96" />

<h1>WadiDAW Studio</h1>

<p><strong>Text-guided multimodal audio mixing for 4-stem music production.</strong></p>
<p>Stem separation, automatic gain staging, 3-band EQ, stereo panning, and 44.1 kHz studio rendering controlled by Indonesian natural-language prompts.</p>

<p>
  <a href="https://www.rafah-dev.com"><img src="https://img.shields.io/badge/Live-rafah--dev.com-1348d8?style=flat&logo=googlechrome&logoColor=white" alt="Live Demo" /></a>
  <a href="https://github.com/savitar393/wadidaw-studio/actions/workflows/studio.yml"><img src="https://github.com/savitar393/wadidaw-studio/actions/workflows/studio.yml/badge.svg" alt="CI/CD" /></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-2.14%20CPU-ee4c2c?style=flat&logo=pytorch&logoColor=white" alt="PyTorch 2.14 CPU" />
  <img src="https://img.shields.io/badge/Stack-FastAPI%20%2B%20React%2019-009688?style=flat" alt="FastAPI and React 19" />
  <img src="https://img.shields.io/badge/Inference-100%25%20Offline-0f172a?style=flat" alt="100% Offline Inference" />
</p>

<p>
  <a href="https://www.rafah-dev.com">www.rafah-dev.com</a> ·
  <a href="docs/how_to_deploy.md">Deployment Guide</a> ·
  <a href="notebooks/0_gain_staging_experiments_unified.ipynb">Reproducible Experiments</a>
</p>

<p>
  <a href="#features">Features</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#api-overview">API</a> ·
  <a href="#deployment">Deployment</a>
</p>

</div>

---

WadiDAW Studio is a full-stack multimodal mixing workstation trained on **MUSDB18-HQ**. Given four stereo stems (`vocals`, `drums`, `bass`, `other`) or a single full-mix track, it predicts stem-level gain, 3-band EQ, and stereo pan/width parameters directly from Indonesian instructions (for example, `"vokal paling menonjol, bass agak mundur, drum seimbang"`), then renders sample-locked 44.1 kHz stereo audio with headroom protection.

## Features

- **4-Stem Source Separation:** Splits full stereo songs into `vocals`, `drums`, `bass`, and `other` stems asynchronously using Meta's pretrained HTDemucs (`955717e8`).
- **Switchable Gain Staging Encoders:** Supports four fine-tuned multimodal models (`CNN Scratch`, `MERT`, `AST`, and `BEATs`, each paired with fine-tuned `indobenchmark/indobert-base-p1`) plus a deterministic DSP rule parser.
- **3-Band EQ & Stereo Spatial Controls:** Includes text-guided 3-band EQ (`Spectral CNN`, `CLAP HTSAT`, or DSP rule) with spectral guardrails and stereo pan/width prediction (`Stereo-CNN` or spatial DSP rule) with neutral-prompt protection.
- **Interactive 44.1 kHz Studio Console:** Offers instant manual fader override and re-rendering (`POST /api/mix/{mix_id}/rerender`), sample-locked A/B Original vs. AI Mix auditioning, live frequency spectrum playback, and `-1.0 dBFS` headroom limiting.
- **100% Offline Production Runtime:** All production models load from local `hf_assets/` and vendored BEATs modules (`wadidaw/models/beats/`) with `HF_HUB_OFFLINE=1` and zero runtime downloads.
- **Multi-User Web Platform:** React 19 + TypeScript + Tailwind CSS v4 frontend backed by FastAPI and SQLite (WAL mode) with JWT auth, RBAC, mix history library, Explore feed, likes/saves, and creator profiles.

## Architecture

```mermaid
flowchart LR
    Client["React 19 + Vite SPA<br/>(Studio, Library, Explore)"] -->|HTTPS| Proxy["Caddy<br/>Auto-TLS Reverse Proxy"]
    Proxy -->|127.0.0.1:8000| API["FastAPI Backend<br/>GZip + Concurrency Semaphore"]
    API --> DB[("SQLite (WAL)<br/>Users, Library, Feed")]
    API --> Split["HTDemucs 4-Stem<br/>Async Separation Queue"]
    Split --> Mix["Multimodal Mixing Engine<br/>Gain (4 Encoders) · 3-Band EQ · Pan/Width"]
    Mix --> DSP["44.1 kHz Stereo Renderer<br/>+ -1.0 dBFS Headroom Limiter"]
    DSP -->|WAV / MP3 Preview| Client
```

### Structured Two-Branch Gain Formulation

All production gain staging models use the **Structured Two-Branch (M3)** head over 16 kHz mono 8-second stem excerpts (`waveform16k`) combined with explicit 7-dimensional level descriptors (RMS, 3-band spectral energy, peak, crest factor, and activity flag):

$$L_{\text{ref}} = \frac{1}{|A|} \sum_{i \in A} L_i, \qquad \hat{g}_i = \operatorname{clip}\!\left(\hat{L}_{\text{ref}} + \hat{r}_i - \hat{L}_i,\; -18,\; 12\right)\ \text{dB}$$

Here $A = \{i \mid L_i > -45\ \text{dBFS}\}$ masks silent stems to `0 dB`, the audio branch estimates per-stem loudness $\hat{L}_i$, and the fine-tuned IndoBERT text branch predicts zero-sum target balance offsets $\hat{r}_i$ ($\sum_{i \in A} \hat{r}_i = 0$). Final mix rendering applies the predicted gains to the original **44.1 kHz stereo** stems via [`wadidaw/stereo_mixer.py`](wadidaw/stereo_mixer.py).

## Benchmarks

All models are evaluated on **MUSDB18-HQ** with strict song-disjoint and prompt-disjoint splits (`80` train / `20` validation / `50` test songs; `668` train / `251` validation / `349` synthetic test / `200` curated human test prompts).

### Production Gain Staging (`production_retrain_v1`, 12 Epochs, Seed 42)

Trained with leak-free compositional prompt augmentation (`HoldoutGuard`, `aug_prompt_prob=0.35`) and per-epoch dynamic `g0_db` resampling.

| Model | Role | Val MAE (dB) | Test Human MAE (dB) | Human Adherence | Test Synth MAE (dB) | Synth Adherence | CPU Latency (8s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MERT + IndoBERT** | Best Test Accuracy | 0.3640 | **0.2439** | 93.0% | **0.3836** | **89.65%** | ~2.9 s |
| **CNN Scratch + IndoBERT** | Production Default | **0.3399** | 0.2888 | 93.0% | 0.4183 | 86.90% | **~0.3 s** |
| **AST + IndoBERT** | Pretrained Spectrogram | 0.3873 | 0.3020 | 90.5% | 0.4433 | 86.35% | ~7.2 s |
| **BEATs + IndoBERT** | Pretrained Audio Token | 0.5011 | 0.3617 | **95.0%** | 0.4382 | 88.88% | ~3.2 s |

<details>
<summary><strong>5-Epoch Encoder Selection &amp; Modality Ablation (3 Seeds: 42, 123, 2026)</strong></summary>

Under the strict 5-epoch OFAT selection protocol (`experiments_full_ofat_ep5_3d7e718839d417d8`), **AST + IndoBERT** achieved the lowest Stage 4 validation MAE (`0.6669 dB` vs. `0.7652 dB` for `cnn_scratch`). Disabling either modality at inference time degrades MAE sharply, confirming bimodal dependence:

| Variant | Encoder | Seeds | Test Human MAE (dB) | Test Synth MAE (dB) | Human Adherence |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Unimodal Audio (Stage 1 Best) | `cnn_scratch` | 3 | 2.1185 ± 0.0160 | 2.2183 ± 0.0073 | 5.17% |
| Unimodal Text (Stage 2 Best) | `none` | 3 | 3.5498 ± 0.0485 | 3.5435 ± 0.0788 | 3.17% |
| Bimodal Baseline (Default Params) | `ast` | 3 | 2.1415 ± 0.0441 | 2.2119 ± 0.0141 | 6.83% |
| **Bimodal Final (Stage 4 Winner)** | **`ast`** | **3** | **1.2932 ± 0.2528** | **0.8626 ± 0.1886** | **44.50%** |
| Inference Removal (No Audio Branch) | `ast` | 3 | 3.3804 ± 0.1051 | 3.3379 ± 0.0754 | 1.83% |
| Inference Removal (No Text Branch) | `ast` | 3 | 2.1944 ± 0.0007 | 2.2784 ± 0.0003 | 5.17% |

</details>

### Auxiliary Modules (3-Band EQ, Stereo Panning, & Stem Separation)

| Task | Model | Evaluation Split | Key Metrics | Production Status |
| :--- | :--- | :--- | :--- | :--- |
| **3-Band EQ v2** | `Spectral CNN + IndoBERT` | `test_human_eq` (160) / `test_synth_eq` (4,000) | MAE **0.2148 dB** (98.1% dir acc) / **0.4032 dB** | Available (`default` neural) |
| **3-Band EQ v2** | `CLAP HTSAT + IndoBERT` | `test_human_eq` (160) / `test_synth_eq` (4,000) | MAE 0.2178 dB (97.9% dir acc) / 0.4459 dB | Available |
| **Panning & Width v2.1** | `Stereo-CNN + IndoBERT` | `test_curated_pan` (1,500, Auto-Balance) | Pan MAE 0.0308, Width MAE 0.0537, Dir Acc 91.3% | Available (`dsp` default per gate) |
| **Stem Separation** | `HTDemucs` (`955717e8`) | MUSDB18-HQ Test (50 tracks, BSSEval v4) | Mean SDR **8.793 dB** (Vocals 8.93, Drums 10.05, Bass 9.77, Other 6.42) | Active (`pretrained` retained) |

## Quickstart

### Prerequisites

- **Docker:** Engine 24+ (for single-command production container run), or
- **Local Development:** Python `3.12`, Node.js `20+` (`npm`), and `libsndfile1` (Linux/WSL).
- **Model Checkpoints (`.pt`):** Excluded from Git via `.gitignore` (see [`.gitignore`](.gitignore)). Without local `.pt` files under `outputs/production/`, the server starts cleanly using the deterministic DSP rule parser.

### Run with Docker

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

Verify the container is healthy:

```bash
curl -fsS http://127.0.0.1:8000/api/health
```

Open `http://127.0.0.1:8000` in your browser.

### Local Development (Linux / WSL)

```bash
# 1. Backend environment (FastAPI)
python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchaudio==2.11.0
pip install -r requirements.txt

uvicorn wadidaw.api.main:app --host 127.0.0.1 --port 8000 --reload
```

In a second terminal:

```bash
# 2. Frontend dev server (React 19 + Vite)
cd frontend
npm ci
npm run dev
```

Frontend runs at `http://127.0.0.1:5173` and proxies `/api/*` to the FastAPI backend on port `8000`.

### Testing & Verification

```bash
# Backend unit and integration test suite (75 tests, 100% offline)
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s scripts -p "test_*.py" -v

# Frontend TypeScript typecheck and production bundle
cd frontend && npm run build
```

## Configuration

Runtime behavior is controlled through environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `WADIDAW_AUTH_SECRET` | Auto-generated file | HMAC secret key for JWT authentication tokens (set an explicit 64-hex secret in production). |
| `WADIDAW_CORS_ORIGINS` | Localhost dev origins | Comma-separated list of additional allowed browser origins (for example, `https://www.rafah-dev.com,https://rafah-dev.com`). |
| `WADIDAW_GAIN_MODEL_CACHE_SIZE` | `2` (`1` in Dockerfile) | Max gain encoders kept warm in RAM (`1` for 4 GB RAM VMs; `4` for 16 GB RAM VMs). |
| `WADIDAW_MAX_CONCURRENT_MIX` | `2` | Maximum simultaneous `/api/mix` inference jobs protected by an `asyncio.Semaphore`. |
| `OMP_NUM_THREADS` | `2` (Dockerfile) | PyTorch CPU thread count (match to VM vCPU count, such as `2` or `4`). |
| `HF_HUB_OFFLINE` | `1` (Dockerfile) | Disables remote Hugging Face Hub lookups so inference relies strictly on local `hf_assets/`. |

## API Overview

Interactive OpenAPI documentation is available at `/docs` when running locally.

| Group | Endpoints |
| :--- | :--- |
| **Health & Models** | `GET /api/health`, `GET /api/models`, `GET /api/eq-models`, `GET /api/pan-models`, `GET /api/presets` |
| **Stem Separation** | `POST /api/separations` (`202 Accepted`), `GET /api/separations/{id}`, `GET /api/separations/{id}/stems/{stem}` |
| **Mixing & Audio** | `POST /api/mix`, `POST /api/mix/{id}/rerender`, `GET /api/mix/{id}/audio`, `PUT /api/feedback` |
| **Library & Explore** | `GET/DELETE /api/library`, `POST /api/library/from-mix/{id}`, `GET/POST /api/explore/posts`, `PUT /api/explore/posts/{id}/like` |
| **Auth, Profile & Admin** | `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`, `PATCH /api/profile/me`, `GET /api/admin/overview` |

## Reproducible Experiments

Every training and evaluation stage is scripted and reproducible across Local, Google Colab, and Kaggle GPU environments.

| Notebook / Script | Scope |
| :--- | :--- |
| [`notebooks/0_gain_staging_experiments_unified.ipynb`](notebooks/0_gain_staging_experiments_unified.ipynb) | **Unified Dual-Mode Notebook:** audit anti-leakage, offline checkpoint parity, Gain Selection (5 epoch, 4 encoders) + Production Gain Retrain (12 epoch), Tables 1 to 6, and 6 figures (`verify_and_report` + `reproduce_training` + `SMOKE_TEST`). |
| [`notebooks/1_audio_encoder_experiment_unified.ipynb`](notebooks/1_audio_encoder_experiment_unified.ipynb) | 4-member parallel OFAT selection & 3-seed test ablation (Kaggle T4 x2 / Colab). |
| [`notebooks/2_retrain_production_ast.ipynb`](notebooks/2_retrain_production_ast.ipynb) | Multi-encoder production launcher calling [`scripts/train_production_ast.py`](scripts/train_production_ast.py) and [`scripts/eval_production_model.py`](scripts/eval_production_model.py). |
| [`notebooks/3_train_eq_3band.ipynb`](notebooks/3_train_eq_3band.ipynb) | Stage 1 Text-Guided 3-Band EQ v2 (`Spectral CNN` vs. `CLAP HTSAT` vs. Rule Baseline). |
| [`notebooks/4_train_panning.ipynb`](notebooks/4_train_panning.ipynb) | Stage 3A Panning & Stereo Width v2.1 (`Stereo-CNN` vs. `Text-Only` vs. Spatial Rule). |
| [`notebooks/5_finetune_htdemucs.ipynb`](notebooks/5_finetune_htdemucs.ipynb) | 4-stem HTDemucs v2 fine-tuning & 50-track BSSEval v4 evaluation gate. |

To rebuild dataset splits and audio caches from a local MUSDB18-HQ directory (`data/raw/musdb18hq/`):

```bash
python -m scripts.create_song_splits
python -m scripts.build_dataset --workers 6
python -m scripts.build_stereo_cache --zip-out data/cache/waveform16k_stereo.zip
```

## Deployment

Production runs on a single **Azure Linux VM** in `indonesiacentral` (provisioned declaratively with [`infra/main.bicep`](infra/main.bicep)) running the `wadidaw-studio` Docker container on `127.0.0.1:8000` behind **Caddy** with automatic Let's Encrypt HTTPS at **[www.rafah-dev.com](https://www.rafah-dev.com)**.

The GitHub Actions pipeline in [`.github/workflows/studio.yml`](.github/workflows/studio.yml) executes on every push and pull request:

1. **Test (`build`):** builds `Dockerfile` target `test` and runs all 75 backend tests offline on CPU.
2. **Build & Smoke Check (`build`):** builds the bundled React + FastAPI runtime image, starts a container, and verifies `/api/health` (`"status":"ok"`) and `<title>WadiDAW`.
3. **Publish (`main` only):** pushes `ghcr.io/savitar393/wadidaw-studio:<sha>` and `:main` to GitHub Container Registry.
4. **Deploy (`main` + `AZURE_DEPLOY_ENABLED=true`):** authenticates the VM to GHCR via ephemeral `GITHUB_TOKEN`, pulls the new image before replacing `wadidaw-studio`, verifies local `/api/health` (automatically rolling back to the previous image if unhealthy), prunes unused images older than 24 hours, and verifies the public HTTPS URL.

<details>
<summary><strong>GitHub Actions Variables &amp; Secrets Required for Auto-Deploy</strong></summary>

Configure under **Settings -> Environments -> `production`** (or **Actions Variables / Secrets**):

- **Variables:** `AZURE_DEPLOY_ENABLED=true`, `AZURE_VM_HOST=<vm_public_ip>`, `AZURE_VM_USER=azureuser`, `AZURE_PUBLIC_URL=https://www.rafah-dev.com`
- **Secrets:** `AZURE_VM_SSH_KEY` (private deploy key authorized on the VM), `AZURE_VM_SSH_KNOWN_HOSTS` (optional, recommended output of `ssh-keyscan -t ed25519,rsa <vm_public_ip>`)

</details>

See [`docs/how_to_deploy.md`](docs/how_to_deploy.md) for local and manual deployment notes.

## Project Structure

```text
wadidaw-studio/
├── .github/workflows/studio.yml     # CI/CD: CPU tests, Docker build, GHCR publish, Azure VM SSH deploy
├── Dockerfile                       # Multi-stage build (Node 24 frontend + Python 3.12 CPU runtime/test)
├── infra/main.bicep                 # Declarative Azure VM + VNet + NSG + Static IP infrastructure
├── frontend/                        # React 19 + TypeScript + Tailwind CSS v4 + Vite SPA
├── wadidaw/
│   ├── api/                         # FastAPI routes, JWT auth/RBAC, SQLite (WAL), model registry
│   ├── app/                         # Multimodal inference pipeline, HTDemucs separator, headroom limiter
│   ├── data/                        # MUSDB18-HQ loaders, 16 kHz / log-mel / EQ / stereo features, HoldoutGuard
│   ├── models/                      # Gain (EncoderProbeModel + vendored BEATs), EQ, Pan, & M1-M5 baselines
│   ├── training/                    # Trainers and parameter/spectral/adherence evaluators
│   └── stereo_mixer.py              # Differentiable W3C constant-power stereo mixer
├── scripts/                         # Training, evaluation, cache builders, & 75 offline unit tests
├── notebooks/                       # Unified Gain notebook (0) & per-stage research notebooks (1-5)
├── data/
│   ├── splits/musdb18hq_v1.json     # 80 train / 20 val / 50 test split manifest
│   └── prompts/                     # v1 + v2 Indonesian prompt banks (1,268 unique prompts)
└── outputs/
    ├── experiments_full/summary/    # Aggregated 5-epoch Gain Selection tables & figures
    └── production/                  # Production metadata, eval CSVs, & hf_assets (.pt gitignored)
```

## Limitations

- **CPU Inference Latency:** Running HTDemucs stem separation or Transformer encoders (`AST`, `MERT`, `BEATs`) on CPU takes seconds per song; `CNN Scratch + IndoBERT` (`~0.3 s`) is configured as the default gain model for responsive interactive mixing.
- **Language Scope:** Neural text encoders are fine-tuned specifically on Indonesian mixing instructions; English prompts rely on partial cross-lingual transfer or rule-parser keywords.
- **MUSDB18-HQ Benchmark Split:** The 80/20 `train`/`validation` split is strictly artist-disjoint and all splits have zero song or prompt overlap, while 3 artists (`Hollow Ground`, `Skelpolu`, `The Long Wait`) inherently appear in both the official SigSep MUSDB18-HQ `train` and `test` partitions.
- **Model Weights Storage:** Binary `.pt` weights are excluded from Git and must be placed or mounted at `outputs/production/{gain,eq,pan,split}/` for full neural inference.
