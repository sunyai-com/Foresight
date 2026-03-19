# Foresight — Pedestrian Hazard Detection for Low Vision

An open dataset and evaluation framework for detecting navigational hazards in egocentric pedestrian video, designed to support assistive systems for individuals with low vision.

## Overview

Foresight consists of three layers:

| Layer | What it does | Key component |
|---|---|---|
| **Dataset & ground truth** | Egocentric videos annotated with temporal hazard events | `hazard_analyzer/` (InternVL3_5-14B) → `hazard_events/` |
| **Lightweight analyzers** | Mobile-deployable hazard detection pipelines | `hazard_analyzer_gemma1g/`, `hazard_analyzer_lfm_vlm/`, `hazard_analyzer_gemini3nano/`, … |
| **Evaluation** | Compares any analyzer's output against ground truth | `hazard_evaluator/` |

---

## Project Layout

```
pexels_video/
│
│  ── Data ──────────────────────────────────────────
├── pedestrian_egocentric_video/   # Source videos + manifest CSV
├── hazard_events/                 # Ground truth (InternVL3_5-14B, human-verified)
├── hazard_events_gemma1g/         # Predictions from Gemma-3-1B pipeline
├── hazard_events_lfm_vlm/         # Predictions from LFM VLM pipeline
├── hazard_events_gemini3nano/     # Predictions from Gemini 3 Nano pipeline
├── hazard_events_mobile/          # Predictions from mobile pipeline
├── hazard_events_qwen500m/        # Predictions from Qwen-500M pipeline
│
│  ── Ground-truth annotator ─────────────────────────
├── hazard_analyzer/               # InternVL3_5-14B full-pipeline annotator
│   ├── analyzer.py                #   Main analysis engine
│   ├── frame_loader.py            #   Frame extraction
│   ├── core.py                    #   Data classes
│   ├── manifest.py                #   Manifest loading
│   ├── cli.py                     #   CLI entry point
│   └── tests/                     #   Unit tests
│
│  ── Lightweight analyzers ──────────────────────────
├── hazard_analyzer_gemma1g/       # YOLO-World + Gemma-3-1B (int8)  ← primary
│   ├── detector.py                #   YOLO-World wrapper
│   ├── gemma_predictor.py         #   Gemma reasoning stage
│   ├── analyzer.py                #   Pipeline orchestration
│   └── cli.py                     #   CLI entry point
├── hazard_analyzer_lfm_vlm/       # Pure VLM (LFM2.5-VL-1.6B Q4_0)  ← single-stage
│   ├── vlm_predictor.py           #   VLM hazard detection
│   ├── analyzer.py                #   Pipeline orchestration
│   ├── core.py                    #   Data classes
│   └── cli.py                     #   CLI entry point
├── hazard_analyzer_gemini3nano/   # YOLO-World + Gemini 3 Nano
├── hazard_analyzer_mobile/        # Mobile-optimised variant
└── hazard_analyzer_qwen500m/      # YOLO-World + Qwen-500M
│
│  ── Evaluation ─────────────────────────────────────
├── hazard_evaluator/
│   ├── evaluation.py              #   Matching logic, metrics, reporting
│   └── cli.py                     #   CLI entry point
│
│  ── Visualisation ──────────────────────────────────
├── hazard_UI/                     # PyQt6 timeline viewer
│
│  ── Utility & config ───────────────────────────────
├── pexels_video_download.py       # Pexels API downloader
├── video_title_generator.py       # VLM-based title generation
├── check_metadata_consistency.py  # Metadata validation
├── video_reader.py                # Cross-platform video reader
│
│  ── Batch scripts ──────────────────────────────────
├── gt_analyze_all.sh              # Run ground-truth annotator on all videos
├── gemma_analyze_all.sh           # Run Gemma-3-1B analyzer on all videos
├── lfm_vlm_analyze_all.sh         # Run LFM VLM analyzer on all videos
├── gemini3nano_analyze_all.sh     # Run Gemini 3 Nano analyzer on all videos
├── qwen_analyze_all.sh            # Run Qwen-500M analyzer on all videos
├── evaluate_batch.sh              # Evaluate predictions against ground truth
│
│  ── Docker ─────────────────────────────────────────
├── docker/                        # Containerised Gemma model serving
│
└── docs/                          # Paper draft, design plans, memos
```

---

## Setup

**Prerequisites:** Python 3.10+, CUDA GPU (≥ 24 GB VRAM recommended), [uv](https://github.com/astral-sh/uv)

```bash
git clone <repository-url>
cd pexels_video

uv sync                      # install all dependencies

# Optional: Flash Attention for faster InternVL inference
uv pip install flash-attn
```

Create a `.env` file with API keys:

```bash
PEXELS_API_KEY=your_pexels_api_key
```

---

## Usage

### 1. Download videos

```bash
pexels-video \
    --query "pedestrian egocentric pov walking outside" \
    --orientation portrait --size medium --quality sd \
    --min-duration 5 --max-duration 50 \
    --output-dir pedestrian_egocentric_video
```

### 2. Generate ground truth annotations

Runs InternVL3_5-14B over all videos in the manifest and writes one JSON per video into `hazard_events/`.

```bash
bash gt_analyze_all.sh
```

Or single video:

```bash
hazard-analyze --video-id 3785878 --format json
```

### 3. Run a lightweight analyzer

**Gemma-3-1B** (recommended — best speed/accuracy balance):

```bash
bash gemma_analyze_all.sh          # batch: writes to hazard_events_gemma1g/
```

**LFM VLM** (pure VLM, single-stage pipeline):

```bash
bash lfm_vlm_analyze_all.sh        # batch: writes to hazard_events_lfm_vlm/
```

Other backends follow the same pattern:

```bash
bash gemini3nano_analyze_all.sh    # → hazard_events_gemini3nano/
bash qwen_analyze_all.sh           # → hazard_events_qwen500m/
```

### 4. Evaluate predictions

Compares any predicted-events folder against the ground truth. Low-risk events are excluded; matching uses temporal overlap + Porter-stemmed keyword similarity with a hazard-domain synonym map.

```bash
bash evaluate_batch.sh             # default: ground truth vs gemma1g

# or explicitly:
uv run python -m hazard_evaluator.cli \
    --ground-truth-dir hazard_events \
    --predicted-dir   hazard_events_gemma1g \
    --output          hazard_evaluator/evaluation_report.json

# single video, verbose:
uv run python -m hazard_evaluator.cli \
    --predicted-dir hazard_events_gemma1g \
    --video-id 3785878 -v
```

### 5. View results in GUI

```bash
hazard-ui
```

---

## CLI Reference

| Command | Description |
|---|---|
| `pexels-video` | Download videos from Pexels API |
| `video-title-gen` | Generate titles with VLM |
| `check-metadata` | Validate manifest metadata |
| `hazard-analyze` | Run ground-truth annotator (InternVL3_5-14B) |
| `hazard-analyze-mobile` | Run mobile analyzer |
| `hazard-analyze-gemini` | Run Gemini 3 Nano analyzer |
| `hazard-ui` | Open the timeline GUI |
| `python -m hazard_analyzer_gemma1g.cli` | Run Gemma-3-1B analyzer |
| `python -m hazard_analyzer_lfm_vlm.cli` | Run LFM VLM analyzer (pure VLM) |
| `python -m hazard_evaluator.cli` | Evaluate predictions |

---

## Risk Levels

| Level | Meaning | Examples |
|---|---|---|
| **high** | Immediate danger | Approaching vehicle, bicycle, deep hole |
| **middle** | Requires attention | Curb, wet surface, construction zone |
| **low** | Minor awareness | Slight uneven pavement, gentle slope |

Low-risk events are excluded from evaluation scoring.

---

## Lightweight Pipeline Architecture (Gemma-3-1B)

```
Video
  │
  ▼  (3 s sliding window, 2 s stride, 8 frames / window)
YOLO-World          ← open-vocabulary object detector
  │  frame-consistency filter (object in ≥ 3 / 8 frames)
  ▼
Textual scene description
  │
  ▼
Gemma-3-1B (int8)   ← temporal hazard reasoning (text-only)
  │  one most-critical event per window
  ▼
Per-window hazard event
  │
  ▼  (merge overlapping windows)
Final hazard event list (JSON)
```

---

## Evaluation Methodology

The evaluator (`hazard_evaluator/`) scores predicted events against ground truth using:

1. **Low-risk filter** — events with `risk_level = low` are removed from both sets.
2. **Empty-description filter** — predicted events with fewer than 2 meaningful tokens are discarded (catches truncated model outputs).
3. **Any-overlap matching** — a prediction is a **TP** if it temporally overlaps *any* ground-truth event whose description shares at least one keyword after Porter stemming and synonym normalisation (e.g. *person* ↔ *pedestrian*, *obstacle* ↔ *obstruction*). A ground-truth event is **FN** only when no prediction covers it.

Both micro-averaged (pooled across all events) and macro-averaged (per-video mean) precision, recall, and F1 are reported.

---

## Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.10+ |
| Deep learning | PyTorch 2.0+, Transformers 4.37+, Accelerate |
| Ground-truth VLM | InternVL3_5-14B |
| Object detection | YOLO-World (Ultralytics) |
| Lightweight LLM | Gemma-3-1B (int8 via bitsandbytes) |
| Video I/O | Decord (Linux), OpenCV (macOS/Windows) |
| GUI | PyQt6 |
| NLP | NLTK (Porter stemmer) |
| Containers | Docker + docker-compose |

---

## Tests

```bash
uv run pytest hazard_analyzer/tests/
uv run pytest hazard_analyzer_gemma1g/tests/
```

---

## License

Created for research purposes.
