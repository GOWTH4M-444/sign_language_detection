<div align="center">

# 🤟 SignSense AI — Real-Time Sign Language Recognition on WLASL100

**Pose-driven ASL word recognition (`BiGRU + Temporal Attention`) with a vibrant Streamlit analytics & live-webcam studio.**

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch BiGRU+Attn](https://img.shields.io/badge/PyTorch-BiGRU%2BAttention-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](src/models.py)
[![MediaPipe Holistic](https://img.shields.io/badge/MediaPipe-0.10.14%20Holistic-0097A7?style=for-the-badge&logo=google&logoColor=white)](src/extract.py)
[![Streamlit App](https://img.shields.io/badge/Streamlit-WebRTC%20Studio-7C3AED?style=for-the-badge&logo=streamlit&logoColor=white)](app/streamlit_app.py)
[![Tests Passing](https://img.shields.io/badge/Pytest-24%20Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](tests/)

<br/>

<img src="assets/hero_pipeline.gif" alt="SignSense AI End-to-End Pose-to-Sign Pipeline" width="95%"/>

</div>

---

## ✨ Highlights

* **Skeleton-First, Not Pixel-Bound:** Extracts **75 MediaPipe Holistic landmarks** (`33` pose + `21` left hand + `21` right hand) per frame so predictions generalize across lighting, clothing, and backgrounds.
* **530-D Rich Motion Representation:** Combines upper-body & hand coordinates, **wrist-relative finger posture**, **masked temporal velocity** ($\Delta x / \Delta t$), and **binary hand-presence flags** (`src/preprocess.py`).
* **Bidirectional GRU + Temporal Attention (`BiGRU+Attn 2×256`):** Learns forward and backward motion context across all `32` resampled frames and weights informative gesture keyframes automatically (`src/models.py`).
* **Honest Official-Split Evaluation:** Preserves WLASL's exact `train / val / test` splits, computes bootstrap 95% confidence intervals, macro F1, per-class metrics, and interactive confusion exports (`src/evaluate.py`).
* **SignSense AI Streamlit Studio:** Features Light & Dark themes, interactive confusion heatmaps, searchable 100-sign explorer, in-app clip trimming, cached sample testing, live WebRTC recognition, probability smoothing, and optional browser TTS (`app/streamlit_app.py`).

---

## 🎬 Visual Walkthroughs & Real Video Artifacts

<table>
  <tr>
    <td align="center" width="50%">
      <strong>1. Normalization & Anatomical Mirroring</strong><br/><br/>
      <img src="assets/normalization_and_mirror.gif" alt="Normalization and Anatomical Mirroring" width="100%"/><br/>
      <sub>Shoulders center at <code>(0,0)</code> & scale to unit width; mirroring flips <code>x</code> <em>and</em> swaps L/R hand & pose blocks.</sub>
    </td>
    <td align="center" width="50%">
      <strong>2. Live Sliding-Window & Stability Filter</strong><br/><br/>
      <img src="assets/live_workflow_demo.gif" alt="Live Sliding-Window State Machine" width="100%"/><br/>
      <sub>Multi-window probability smoothing, hand-presence gating, consecutive streak meter, and sentence builder.</sub>
    </td>
  </tr>
</table>

<div align="center">
  <br/>
  <strong>3. Real WLASL Sign Videos — MediaPipe Holistic Landmark Extraction</strong><br/><br/>
  <img src="assets/real_signs_showcase.gif" alt="Real WLASL Sign Videos with MediaPipe Holistic Landmarks" width="95%"/><br/>
  <sub>Real WLASL sample clips (<code>ACCIDENT #00631</code>, <code>ALL #01991</code>, <code>ANIMAL #02589</code>) extracted with <code>pose=100%</code> and <code>hands=100%</code>.<br/>
  Cyan = upper-body pose · Violet = left hand · Pink = right hand.</sub>
  <br/><br/>
  <img src="results/live_demo.gif" alt="Single Clip Landmark Overlay Demo" width="460"/>
</div>

---

## 🏗 System Architecture

### End-to-End Training & Inference Pipeline

```mermaid
flowchart LR
    subgraph DATA["1. Data & Landmarks"]
        A["WLASL_v0.3.json\n(First 100 Glosses)"] --> B["download.py\n(yt-dlp / Direct / Kaggle Mirror)"]
        B --> C["extract.py\nMediaPipe Holistic (T, 75, 3)"]
    end

    subgraph PREP["2. Preprocessing & Augmentation"]
        C --> D["normalize() + resample(32)\nShoulder Center & Scale"]
        D --> E["augment()\nTime Warp · Rotate · Scale · Mirror · Drop"]
        E --> F["extract_features('rich')\n530-D Vector per Frame"]
    end

    subgraph MODEL["3. Modeling & Eval"]
        F --> G["Baseline\nMasked Mean + LogReg"]
        F --> H["BiGRU + Attention\n2 Layers · 256 Hidden · Dropout 0.3"]
        G --> I["evaluate.py (Official Test)\nCI95 · Macro F1 · Confusion CSV"]
        H --> I
    end

    subgraph APP["4. SignSense AI Studio"]
        H --> J["infer.py\nSlidingWindowPredictor + TTS"]
        I --> K["streamlit_app.py\nAnalytics · Clip Trimmer · Live Cam"]
        J --> K
    end
```

### Neural Architecture (`BiGRU+Attn`)

```mermaid
flowchart TD
    IN["Input Sequence: (B, 32, 530)\n201 Pos + 126 Wrist-Rel + 201 Vel + 2 Flags"] --> GRU["2-Layer Bidirectional GRU\nhidden=256 per direction -> (B, 32, 512)"]
    GRU --> LN["LayerNorm(512)"]
    LN --> ATTN["Temporal Attention Head\nLinear(512→256) → Tanh → Linear(256→1) → Softmax(t)"]
    LN --> MUL["Weighted Temporal Sum\n∑ α_t · h_t → (B, 512)"]
    ATTN --> MUL
    MUL --> DROP["Dropout (0.3)"]
    DROP --> OUT["Linear Classifier → 100 Gloss Logits"]
```

### Live Webcam State Machine (`SlidingWindowPredictor`)

```mermaid
flowchart LR
    CAM["Webcam Frame (BGR)"] --> MP["MediaPipe Holistic\n(Un-mirrored!)"]
    MP --> NORM["Shoulder Normalize\nAppend to Deque(maxlen=W)"]
    NORM --> GATE{"Hand Visibility\n>= min_hand_fraction?"}
    GATE -- "No" --> IDLE["Status: no_hands\nReset Streak & Prob Buffer"]
    GATE -- "Yes" --> RES["Resample to 32 → 530-D\nBiGRU Forward Pass"]
    RES --> SMOOTH["Average Softmax over\nLast K Windows"]
    SMOOTH --> FILT{"Top-1 >= Threshold\nfor N Consecutive Hits?"}
    FILT -- "No" --> WAIT["Update Sparkline & Streak"]
    FILT -- "Yes" --> EMIT["Show Word + Append History\n+ Optional Browser TTS"]
```

---

## 🧠 Core Concepts & Design Details

### 1. Feature Engineering (`src/preprocess.py`)

`extract_features(seq, mode="rich")` builds a **530-dimensional vector per timestep** from normalized `(32, 75, 3)` landmarks:

| Feature Block | Landmarks Used | Dims | Purpose |
| :--- | :--- | :---: | :--- |
| **Normalized Upper-Body + Hands** | Pose `0..24` + Left Hand (`21`) + Right Hand (`21`) | `201` | Captures global hand-to-body spatial relationships while dropping noisy legs/feet (`25..32`). |
| **Wrist-Relative Hand Shapes** | Left Hand − Left Wrist, Right Hand − Right Wrist | `126` | Isolates pure finger posture regardless of where the arm sits in front of the torso. |
| **Masked Temporal Velocity** | `pos[t] - pos[t-1]` (valid only if both frames present) | `201` | Encodes gesture direction and speed while preventing artificial spikes when a hand drops to `0`. |
| **Binary Hand Presence Flags** | `[left_hand_present, right_hand_present]` | `2` | Distinguishes an undetected `(0,0,0)` hand from a hand held right at the shoulder origin `(0,0,0)`. |
| **Total (`RICH_FEATURE_DIM`)** | **Upper Pose + Hands + Motion + Flags** | **`530`** | Legacy `"raw"` mode (`225`-D) remains supported for older checkpoints. |

### 2. Why Zero-Preserving Invariants Matter

* Missing MediaPipe landmarks are encoded as `(0, 0, 0)`. Both `normalize()`, `mirror()`, `rotate_xy()`, and `augment()` explicitly mask `(seq != 0)` so zero placeholders never drift to `-center / width` or gain Gaussian noise ("ghost hands").
* `resample()` uses nearest-index sampling (`np.linspace`) instead of linear interpolation so real coordinates are never blended with zero placeholders.
* `mirror()` negates `x` **and** swaps left/right hand blocks **and** all anatomical pose pairs (`shoulders`, `elbows`, `wrists`, `eyes`, `ears`, `hips`). Verified by `tests/test_mirror.py`.

### 3. Model & Training Improvements (`src/models.py`, `src/train.py`)

| Component | Baseline | Main Model (`BiGRU+Attn`) |
| :--- | :--- | :--- |
| **Architecture** | `StandardScaler` → `LogisticRegression` | 2-layer BiGRU (`256` hidden/dir) + `LayerNorm` + Temporal Attention |
| **Pooling** | Masked temporal mean (skips `0` frames) | Learned attention over all `32` timesteps (`attn`, `mean_max`, or `last`) |
| **Regularization** | Tuned `C ∈ {0.01, 0.1, 1.0, 10.0}` | `Dropout(0.3)`, `AdamW(wd=1e-2)`, `label_smoothing=0.1`, grad clip `1.0` |
| **Imbalance Handling** | Balanced by regularization | Softened inverse-frequency class weights (`count^-0.5`, safe for 0-count classes) |
| **LR Schedule** | Closed-form L-BFGS | `ReduceLROnPlateau` (default) or `CosineAnnealingLR` (`--scheduler cosine`) |

---

## 📊 Results (Official WLASL100 Test Split)

> **Honest reporting policy:** Real test numbers are populated only after running `download.py → extract.py → train.py → evaluate.py` on real WLASL100 clips. Run `python src/evaluate.py` to generate `results/metrics.md` and paste it below.

| Model | Test clips | Top-1 (%) | Top-1 95% CI (%) | Top-5 (%) | Macro F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (mean landmarks + LogReg) | _run evaluate.py_ | — | — | — | — |
| BiGRU+Attn (2×256, 530-d rich) | _run evaluate.py_ | — | — | — | — |

<details>
<summary><strong>📈 Dataset Availability Table (Official WLASL100 Dead-Link Tracking)</strong></summary>

Many original WLASL URLs have expired over time. `download.py` and `extract.py` track exact survival counts in `results/dataset_counts_split.md` and `results/dataset_counts_class.csv`.

> Of the **2,038** WLASL100 instances listed in `WLASL_v0.3.json` (`1,442` train / `338` val / `258` test), **___ ( ___ %)** were downloadable and **___** yielded usable landmarks.

| split | meta | downloaded | usable | pct_downloaded | pct_usable |
| :--- | :---: | :---: | :---: | :---: | :---: |
| train | 1442 | — | — | — | — |
| val | 338 | — | — | — | — |
| test | 258 | — | — | — | — |
| **total** | **2038** | — | — | — | — |

</details>

---

## 📚 Data Resources & Dependencies

| Resource / Package | Purpose | Link / Version |
| :--- | :--- | :--- |
| **WLASL Dataset Metadata** | Official glosses, video URLs, `frame_start/end`, and `train/val/test` splits | [WLASL_v0.3.json](https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json) · [WLASL Repo](https://github.com/dxli94/WLASL) |
| **MediaPipe Holistic** | Extracts 33 pose + 21 left hand + 21 right hand 3D landmarks | `mediapipe==0.10.14` (`numpy==1.26.4`, `protobuf<5`) |
| **PyTorch** | BiGRU+Attention training and CPU/CUDA inference | `torch>=2.2` |
| **Streamlit + WebRTC** | Interactive UI (`Light` / `Dark` themes), Altair charts, and live webcam stream | `streamlit>=1.40,<1.61` · `streamlit-webrtc>=0.47` |
| **yt-dlp & imageio-ffmpeg** | Downloads YouTube clips and converts legacy `.swf` Flash videos | `yt-dlp`, `imageio-ffmpeg` |

> **Python Version Requirement:** Requires **Python 3.10, 3.11, or 3.12 (64-bit)**. `mediapipe==0.10.14` provides legacy `mp.solutions.holistic` and does not have wheels for Python 3.13+.

---

## 🚀 Quick Start

### Option A — Instant Synthetic End-to-End Demo (2 Minutes, No Downloads)

Test the entire pipeline (`synthetic_data.py → train.py → evaluate.py → streamlit_app.py`) on generated synthetic landmark trajectories without touching real `data/` or `results/`:

**Windows (one command):**
```bat
run_synthetic_demo.bat
```

**Or PowerShell step-by-step:**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q

python tests/synthetic_data.py
$env:WLASL_DATA_DIR="data_synthetic"; $env:WLASL_RESULTS_DIR="results_synthetic"; $env:WLASL_CHECKPOINT_DIR="checkpoints_synthetic"
python src/train.py --epochs 40 --patience 10
python src/evaluate.py
streamlit run app/streamlit_app.py
```

> Note: Running `streamlit run app/streamlit_app.py` directly now also auto-detects `*_synthetic` folders if real checkpoints aren't present yet (switchable anytime in the sidebar **Dataset Source** dropdown).

### Option B — Full Real WLASL100 Pipeline

```powershell
# 1. Install & verify tests
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q

# 2. Download videos (or point to a local Kaggle WLASL mirror)
python src/download.py
# python src/download.py --kaggle-dir D:\path\to\wlasl_videos

# 3. Extract MediaPipe Holistic landmarks -> data/landmarks/*.npy
python src/extract.py --workers 4

# 4. Train Baseline + BiGRU+Attn
python src/train.py --epochs 150 --patience 20

# 5. Evaluate ONCE on the official test split
python src/evaluate.py

# 6. Launch SignSense AI Studio
streamlit run app/streamlit_app.py
```

<details>
<summary><strong>🛠 Advanced CLI Flags & Command-Line Inference</strong></summary>

```powershell
# Training variants
python src/train.py --feature-mode rich --pooling attn --scheduler cosine --epochs 120
python src/train.py --no-bidirectional --pooling last --feature-mode raw --label-smoothing 0.0

# Extraction speedups
python src/extract.py --workers 4 --model-complexity 0   # also update MODEL_COMPLEXITY=0 in src/config.py

# Command-line inference (no browser required)
python src/infer.py --video path/to/clip.mp4
python src/infer.py --webcam --camera 0 --window 48 --threshold 0.65 --stability 3
```

</details>

---

## 💻 SignSense AI Studio (`app/streamlit_app.py`)

* **📊 Results & Analytics:** Displays Top-1 / Top-5 / Macro F1 cards vs. Baseline, interactive train/val curves, weakest-sign recall bars, most confused pairs, **Interactive Confusion Explorer** heatmap (`confusion_cells.csv`), and a **searchable 100-sign explorer**.
* **📂 Analyse a Clip:** Upload `.mp4/.mov/.avi/.webm/.mkv`, **trim start/end frames directly in-app**, view skeleton overlay GIF + wrist trajectories, or click **Run Sample Inference** to inspect cached test-split `.npy` sequences.
* **🎥 Live Recognition:** Real-time WebRTC feed with configurable confidence threshold, stability streak, multi-window probability smoothing, skeleton toggle, sentence history + **Clear History**, and optional **browser TTS**.

---

## ✅ Testing & Verification

The test suite covers **24 automated tests** across `tests/`:

* `tests/test_mirror.py` — Proves horizontal mirroring flips `x` **and** swaps left/right hands + pose pairs symmetrically while preserving zeroed missing joints.
* `tests/test_pipeline.py` — Validates shoulder normalization invariance, nearest-index resampling, zero-safe augmentations, `StabilityFilter`, `SlidingWindowPredictor`, and legacy `GRUClassifier` shapes.
* `tests/test_training_eval.py` — Validates 530-d rich features & velocity masking, `BiGRU+Attn` / `mean_max` forward/backward passes, end-to-end dataset → train → evaluate → infer roundtrip, `viz` GIF rendering, and headless Streamlit `AppTest`.

```powershell
python -m pytest -v
```

---

## 🗂 Repository Layout

```text
wlasl100-sign-recognition/
├── .streamlit/config.toml         # Primary theme (#7C3AED) & telemetry off
├── app/
│   ├── streamlit_app.py           # SignSense AI UI (Analytics, Clip Trimmer, Live WebRTC)
│   └── live_processor.py          # Thread-safe WebRTC VideoProcessor + HUD overlay
├── assets/
│   ├── hero_pipeline.gif          # Animated architecture walkthrough
│   ├── normalization_and_mirror.gif
│   ├── live_workflow_demo.gif
│   └── real_signs_showcase.gif    # Real WLASL sign videos with MediaPipe overlays
├── results/
│   └── live_demo.gif              # Real clip landmark-overlay sample demo
├── src/
│   ├── config.py                  # Paths, landmark slices, 225-d & 530-d dims, MediaPipe params
│   ├── download.py                # WLASL metadata + multi-threaded video / Kaggle mirror loader
│   ├── extract.py                 # MediaPipe Holistic extractor (aspect-corrected x, z)
│   ├── preprocess.py              # Normalize, resample, mirror, augment, 530-d rich features
│   ├── dataset.py                 # Official-split PyTorch Dataset + inverse-sqrt class weights
│   ├── models.py                  # Masked Baseline + BiGRU/GRU with Attention / MeanMax / Last
│   ├── train.py                   # Training loop, AdamW, Plateau/Cosine LR, checkpoints
│   ├── evaluate.py                # Official test metrics, CI95, PNG + sparse confusion_cells.csv
│   ├── infer.py                   # predict_video, SlidingWindowPredictor, StabilityFilter, CLI
│   ├── viz.py                     # Skeleton overlay drawing & animated GIF exporters
│   └── utils.py                   # Manifest I/O, dataset counts, deterministic seeding
├── tests/
│   ├── test_mirror.py             # Anatomical mirror symmetry proofs
│   ├── test_pipeline.py           # Preprocessing & live predictor unit tests
│   ├── test_training_eval.py      # Rich features, BiGRU+Attn, end-to-end & AppTest suite
│   └── synthetic_data.py          # Synthetic landmark generator for fast smoke tests
├── requirements.txt
└── run_synthetic_demo.bat
```

---

## ⚠️ Known Limitations & Troubleshooting

* **Isolated Signs Only:** Trained on single pre-segmented glosses from the 100-class WLASL100 vocabulary; continuous signing sentences are segmented via the sliding window + stability filter rather than CTC/seq2seq.
* **Dead Links & Live Domain Gap:** Expired WLASL URLs reduce usable clips per class, and webcam lighting/FPS differ from curated dictionary videos.
* **MediaPipe API Pin:** Keep `mediapipe==0.10.14` and `numpy==1.26.4` on Python 3.10–3.12 (`mp.solutions.holistic` was removed in newer MediaPipe releases).

---

<div align="center">
<sub>Built with PyTorch, MediaPipe Holistic, Altair, and Streamlit · SignSense AI</sub>
</div>
