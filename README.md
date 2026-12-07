<div align="center">

<img src="frontend/src/assets/logo.png" alt="WadiDAW Studio" width="88" />

<h1>WadiDAW Studio</h1>

<p><strong>Describe the mix you want. Render studio stems in seconds.</strong></p>
<p>Text-guided 4-stem music mixing powered by Indonesian prompts: stem separation, gain staging, 3-band EQ, stereo panning, and 44.1 kHz studio rendering.</p>

<p>
  <a href="https://www.rafah-dev.com"><img src="https://img.shields.io/badge/Live-rafah--dev.com-1348d8?style=flat&logo=googlechrome&logoColor=white" alt="Live Demo" /></a>
  <a href="https://github.com/savitar393/wadidaw-studio/actions/workflows/studio.yml"><img src="https://github.com/savitar393/wadidaw-studio/actions/workflows/studio.yml/badge.svg" alt="CI/CD" /></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-2.14%20CPU-ee4c2c?style=flat&logo=pytorch&logoColor=white" alt="PyTorch 2.14 CPU" />
  <img src="https://img.shields.io/badge/Stack-FastAPI%20%2B%20React%2019-009688?style=flat" alt="FastAPI and React 19" />
</p>

<p>
  <a href="#highlights">Highlights</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#reproducibility">Reproducibility</a> ·
  <a href="#copyright">Copyright</a>
</p>

<p>
  <strong>English</strong> · <a href="README.id.md">Bahasa Indonesia</a>
</p>

</div>

---

**WadiDAW Studio** turns plain Indonesian mixing instructions (such as `"vokal paling menonjol, bass agak mundur, drum seimbang"`) into calibrated 4-stem studio mixes. Trained on **MUSDB18-HQ**, it pairs audio foundation encoders with fine-tuned IndoBERT inside a web workstation running live at **[www.rafah-dev.com](https://www.rafah-dev.com)**.

## Highlights

- **Full Track or 4 Stems:** Upload a stereo track for asynchronous 4-stem separation via Meta's HTDemucs (`955717e8`), or load `vocals`, `drums`, `bass`, and `other` stems directly.
- **Multimodal Mixing Controls:** Switch between four fine-tuned gain encoders (`CNN Scratch`, `MERT`, `AST`, `BEATs` + IndoBERT), optional 3-band EQ (`Spectral CNN`, `CLAP HTSAT`), stereo pan/width (`Stereo-CNN`), and a rule-based DSP fallback.
- **44.1 kHz Studio Console:** Fine-tune any fader with instant re-rendering, compare sample-locked A/B Original vs. AI Mix with a live spectrum, and stay clip-free via `-1.0 dBFS` headroom limiting.
- **Self-Contained Web Stack:** React 19 + TypeScript + Tailwind v4 frontend over FastAPI and SQLite (WAL) with JWT auth, RBAC, mix Library, Explore feed, and offline model loading (`HF_HUB_OFFLINE=1`).

## Architecture

```mermaid
flowchart LR
    UI["React 19 + Vite SPA"] -->|"HTTPS"| Proxy["Caddy Auto-TLS"]
    Proxy -->|"127.0.0.1:8000"| API["FastAPI + SQLite (WAL)"]
    API --> Split["HTDemucs 4-Stem Queue"]
    Split --> Mix["Gain · 3-Band EQ · Pan/Width"]
    Mix --> DSP["44.1 kHz Stereo Renderer<br/>+ -1.0 dBFS Limiter"]
    DSP -->|"WAV / MP3"| UI
```

Every gain model uses a **Structured Two-Branch (M3)** head over 16 kHz mono 8-second stem excerpts (`waveform16k`) plus 7 explicit level descriptors, then renders predicted gains onto the original **44.1 kHz stereo** stems via [`wadidaw/stereo_mixer.py`](wadidaw/stereo_mixer.py):

$$
L_{\text{ref}} = \frac{1}{|A|} \sum_{i \in A} L_i, \qquad \hat{g}_i = \text{clip}\left(\hat{L}_{\text{ref}} + \hat{r}_i - \hat{L}_i,\, -18,\, 12\right)\text{ dB}
$$

Here $A = \{i \mid L_i > -45\text{ dBFS}\}$ masks silent stems to `0 dB`, the audio branch estimates stem loudness $\hat{L}_i$, and IndoBERT predicts zero-sum balance targets $\hat{r}_i$ ($\sum_{i \in A} \hat{r}_i = 0$).

## Benchmarks

Evaluated on **MUSDB18-HQ** (`80` train / `20` validation / `50` test songs; `1,268` unique prompts, zero song or prompt overlap).

| Production Gain Model (`12 epochs`, `seed 42`) | Role | Val MAE (dB) | Test Human MAE | Adherence | Test Synth MAE | CPU (8s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **MERT + IndoBERT** | Best Test Accuracy | 0.3640 | **0.2439 dB** | 93.0% | **0.3836 dB** | ~2.9 s |
| **CNN Scratch + IndoBERT** | Production Default | **0.3399** | 0.2888 dB | 93.0% | 0.4183 dB | **~0.3 s** |
| **AST + IndoBERT** | Pretrained Spectrogram | 0.3873 | 0.3020 dB | 90.5% | 0.4433 dB | ~7.2 s |
| **BEATs + IndoBERT** | Pretrained Audio Token | 0.5011 | 0.3617 dB | **95.0%** | 0.4382 dB | ~3.2 s |

Auxiliary modules: **3-Band EQ v2** (`Spectral CNN`) achieves `0.2148 dB` MAE (`98.1%` direction acc) on `test_human_eq`; **Panning v2.1** (`Stereo-CNN`, Auto-Balance) reaches `0.0308` Pan MAE / `91.3%` direction acc on `test_curated_pan` (`dsp` kept as default per quality gate); **HTDemucs** (`955717e8`) achieves `8.793 dB` mean BSSEval v4 SDR across all 50 MUSDB18-HQ test tracks.

<details>
<summary><strong>5-Epoch Encoder Selection &amp; Modality Ablation (3 Seeds: 42, 123, 2026)</strong></summary>

Under the strict 5-epoch OFAT selection protocol, **AST + IndoBERT** won Stage 4 (`0.6669 dB` val MAE vs. `0.7652 dB` for `cnn_scratch`). Disabling either branch at inference sharply degrades accuracy:

| Variant | Encoder | Test Human MAE (dB) | Test Synth MAE (dB) | Human Adherence |
| :--- | :--- | ---: | ---: | ---: |
| Unimodal Audio (Stage 1 Best) | `cnn_scratch` | 2.1185 ± 0.0160 | 2.2183 ± 0.0073 | 5.17% |
| Unimodal Text (Stage 2 Best) | `none` | 3.5498 ± 0.0485 | 3.5435 ± 0.0788 | 3.17% |
| Bimodal Baseline (Default Params) | `ast` | 2.1415 ± 0.0441 | 2.2119 ± 0.0141 | 6.83% |
| **Bimodal Final (Stage 4 Winner)** | **`ast`** | **1.2932 ± 0.2528** | **0.8626 ± 0.1886** | **44.50%** |
| Inference Removal (No Audio / No Text) | `ast` | 3.3804 / 2.1944 | 3.3379 / 2.2784 | 1.83% / 5.17% |

</details>

## Quickstart

Run the full production container locally (starts with the DSP rule parser if `.pt` checkpoints are not mounted under `outputs/production/`):

```bash
docker build -t wadidaw-studio:local .
docker run -d --name wadidaw-studio -p 127.0.0.1:8000:8000 \
  -e WADIDAW_AUTH_SECRET="$(openssl rand -hex 32)" \
  -v "$(pwd)/data/cache:/app/data/cache" \
  -v "$(pwd)/outputs/production:/app/outputs/production:ro" \
  wadidaw-studio:local

curl -fsS http://127.0.0.1:8000/api/health
```

Open `http://127.0.0.1:8000` (OpenAPI docs at `/docs`). Production deploys to an Azure Linux VM ([`infra/main.bicep`](infra/main.bicep)) via [`.github/workflows/studio.yml`](.github/workflows/studio.yml) with automated CPU tests, GHCR publishing, health checks, and rollback.

<details>
<summary><strong>Local Development, Tests, &amp; Runtime Configuration</strong></summary>

```bash
# Backend (Python 3.12, CPU PyTorch)
python3.12 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchaudio==2.11.0
pip install -r requirements.txt
uvicorn wadidaw.api.main:app --host 127.0.0.1 --port 8000 --reload

# Frontend (Node 20+, separate terminal)
cd frontend && npm ci && npm run dev

# Offline test suite (75 tests) & frontend bundle check
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s scripts -p "test_*.py" -v
cd frontend && npm run build
```

Key environment variables: `WADIDAW_AUTH_SECRET`, `WADIDAW_CORS_ORIGINS`, `WADIDAW_GAIN_MODEL_CACHE_SIZE` (default `1` in Docker, `4` for 16 GB RAM), `WADIDAW_MAX_CONCURRENT_MIX` (`2`), `OMP_NUM_THREADS` (`2`), and `HF_HUB_OFFLINE=1`. See [`docs/how_to_deploy.md`](docs/how_to_deploy.md) for deployment details.

</details>

## Reproducibility

- **Unified Gain Notebook:** [`notebooks/0_gain_staging_experiments_unified.ipynb`](notebooks/0_gain_staging_experiments_unified.ipynb) runs both `verify_and_report` (anti-leakage audit, offline checkpoint verification, Tables 1 to 6, 6 figures) and `reproduce_training` (`SMOKE_TEST` or full Colab/Kaggle GPU runs).
- **Per-Stage Notebooks:** Gain Selection ([`1`](notebooks/1_audio_encoder_experiment_unified.ipynb)), Gain Production ([`2`](notebooks/2_retrain_production_ast.ipynb)), 3-Band EQ ([`3`](notebooks/3_train_eq_3band.ipynb)), Panning ([`4`](notebooks/4_train_panning.ipynb)), and HTDemucs ([`5`](notebooks/5_finetune_htdemucs.ipynb)).
- **Notes & Scope:** Neural text models target Indonesian prompts; binary `.pt` weights are excluded via [`.gitignore`](.gitignore); the 80/20 train/validation split is artist-disjoint while 3 artists (`Hollow Ground`, `Skelpolu`, `The Long Wait`) inherently appear in both official SigSep MUSDB18-HQ train and test partitions.

## Copyright

Copyright © 2026 **WadiDAW Studio Contributors**. All rights reserved. Unless a separate `LICENSE` file is added to this repository, permission is required before commercial use or redistribution of original source code and trained model weights.

### Third-Party Attribution

All third-party datasets, pretrained checkpoints, and vendored components remain the property of their respective authors and are subject to their upstream licenses:

- **MUSDB18-HQ** (Rafii et al.) for multitrack audio benchmarking.
- **HTDemucs** (Meta Research) for pretrained 4-stem source separation (`955717e8`).
- **BEATs** (Copyright © 2022 Microsoft, MIT License) vendored in [`wadidaw/models/beats/`](wadidaw/models/beats/).
- **IndoBERT** (IndoNLU), **AST** (MIT), **MERT-v1-95M** (M-A-P), and **CLAP** (LAION) as pretrained encoders.
