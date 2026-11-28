"""Sign reader: WLASL100 sign recognition demo.   Run from the repo root:
    streamlit run app/streamlit_app.py
"""
import html
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import config  # noqa: E402

st.set_page_config(page_title="SignSense AI · WLASL100 Recognition", page_icon="🤟", layout="wide")


def _resolve_paths(source_choice: str) -> tuple[Path, Path, Path, bool]:
    """Pick data, results and checkpoint directories with graceful synthetic fallback."""
    real_data, real_res, real_ckpt = ROOT / "data", ROOT / "results", ROOT / "checkpoints"
    syn_data, syn_res, syn_ckpt = ROOT / "data_synthetic", ROOT / "results_synthetic", ROOT / "checkpoints_synthetic"
    if source_choice == "Real (WLASL100)":
        return real_data, real_res, real_ckpt, False
    if source_choice == "Synthetic Demo":
        return syn_data, syn_res, syn_ckpt, True
    # Auto: honour explicit env vars first, then real artifacts if trained, else synthetic if present.
    env_set = any(k in os.environ for k in ("WLASL_DATA_DIR", "WLASL_RESULTS_DIR", "WLASL_CHECKPOINT_DIR"))
    if env_set:
        d, r, c = config.DATA_DIR, config.RESULTS_DIR, config.CHECKPOINT_DIR
        return d, r, c, ("synthetic" in str(d).lower() or "synthetic" in str(r).lower())
    if (real_ckpt / "gru_best.pt").exists() or (real_res / "metrics.csv").exists():
        return real_data, real_res, real_ckpt, False
    if (syn_ckpt / "gru_best.pt").exists() or (syn_res / "metrics.csv").exists():
        return syn_data, syn_res, syn_ckpt, True
    return real_data, real_res, real_ckpt, False


# --------------------------------------------------------------------------- theme (Light first = bright default)
THEMES = {
    "Light": dict(paper="#F5F3FF", cell="#FFFFFF", ink="#1E1B4B", mute="#5F5B82", rule="#DDD8F7",
                  accent="#7C3AED", tint="#EDE9FE", signal="#DB2777", dim="#8B7CE8",
                  grad1="#7C3AED", grad2="#0891B2", glow="rgba(124,58,237,0.18)"),
    "Dark": dict(paper="#06070F", cell="#0E1120", ink="#F0F4FF", mute="#8B9AC4", rule="#1E2540",
                 accent="#7C3AED", tint="#1A1035", signal="#F059A0", dim="#3B4680",
                 grad1="#7C3AED", grad2="#06B6D4", glow="rgba(124,58,237,0.35)"),
}
sb = st.sidebar
mode = sb.radio("🎨 Theme", list(THEMES), horizontal=True)
T = THEMES[mode]
source_mode = sb.selectbox("📦 Dataset Source", ["Auto", "Real (WLASL100)", "Synthetic Demo"])
DATA_DIR, R, CKPT_DIR, synthetic = _resolve_paths(source_mode)
CKPT = CKPT_DIR / "gru_best.pt"

STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

/* ── Base ─────────────────────────────────────────────── */
html,body,.stApp{background:var(--paper)!important;color:var(--ink)!important;font-family:'Plus Jakarta Sans',system-ui,sans-serif!important}
header[data-testid="stHeader"]{background:transparent!important;backdrop-filter:blur(12px)}
.stApp [data-testid="stToolbar"],.stApp [data-testid="stToolbar"] *{color:var(--ink)!important}
.block-container{padding-top:2.5rem;max-width:1280px}

/* ── Sidebar ─────────────────────────────────────────── */
section[data-testid="stSidebar"],section[data-testid="stSidebar"]>div{
  background:var(--cell)!important;
  border-right:1px solid var(--rule);
}
section[data-testid="stSidebar"]::before{
  content:'';
  display:block;
  height:3px;
  background:linear-gradient(90deg,var(--grad1),var(--grad2));
}

/* ── Typography ──────────────────────────────────────── */
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp li,.stApp label,.stApp summary,
.stApp [data-testid="stWidgetLabel"] *,.stApp [data-testid="stMarkdownContainer"] *,
.stApp [data-testid="stSlider"] *,.stApp [data-testid="stRadio"] *,
.stApp [data-testid="stCheckbox"] *,.stApp [data-testid="stSpinner"] *,
.stApp [data-testid="stAlert"] *,.stApp [data-testid="stBaseButton-secondary"] *{color:var(--ink)}
.stApp [data-testid="stCaptionContainer"] *,.stApp [data-testid="stFileUploader"] small,
.stApp [data-testid="stFileUploaderDropzone"] *{color:var(--mute)}
.stApp h1,.stApp h2,.stApp h3,.stApp .num,.stApp .word,.stApp .tok,
.stApp .row .name,.stApp .row .pct,.stApp .stTabs [data-baseweb="tab"] *
{font-family:'Space Grotesk',system-ui,sans-serif!important}
.stApp p,.stApp li,.stApp .note,.stApp .lbl,
.stApp [data-testid="stCaptionContainer"] *{font-family:'Plus Jakarta Sans',system-ui,sans-serif}

/* ── Alerts / Expanders / Uploaders ──────────────────── */
.stApp [data-testid="stAlert"]{
  background:var(--cell);border:1px solid var(--rule);border-radius:12px;
  box-shadow:0 0 0 4px var(--glow);
}
.stApp [data-testid="stExpander"],.stApp [data-testid="stExpander"] details{
  background:var(--cell);border:1px solid var(--rule);border-radius:12px;
}
.stApp [data-testid="stFileUploaderDropzone"]{
  background:var(--cell);border:2px dashed var(--accent);border-radius:12px;
  transition:border-color .2s,box-shadow .2s;
}
.stApp [data-testid="stFileUploaderDropzone"]:hover{box-shadow:0 0 0 4px var(--glow)}

/* ── Buttons ─────────────────────────────────────────── */
.stApp [data-testid^="stBaseButton"]{
  background:linear-gradient(135deg,var(--grad1),var(--grad2))!important;
  border:none!important;border-radius:10px!important;
  color:#fff!important;font-weight:600!important;
  box-shadow:0 4px 15px var(--glow);
  transition:transform .15s,box-shadow .15s;
}
.stApp [data-testid^="stBaseButton"]:hover{transform:translateY(-2px);box-shadow:0 8px 25px var(--glow)}
.stApp [data-testid^="stBaseButton"] *{color:#fff!important}

/* ── Border Wrapper / Cards ──────────────────────────── */
.stApp div[data-testid="stVerticalBlockBorderWrapper"]{
  border-radius:16px!important;
  border-color:var(--rule)!important;
  background:var(--cell);
  box-shadow:0 4px 24px rgba(0,0,0,0.12);
}

/* ── Tabs ────────────────────────────────────────────── */
.stApp .stTabs [data-baseweb="tab-list"]{gap:8px;border-bottom:1px solid var(--rule)}
.stApp .stTabs [data-baseweb="tab"]{
  font-size:1rem;font-weight:600;padding:10px 18px;border-radius:10px 10px 0 0;
  transition:background .2s;
}
.stApp .stTabs [data-baseweb="tab"] *{color:var(--mute)}
.stApp .stTabs [aria-selected="true"]{
  background:linear-gradient(135deg,color-mix(in srgb,var(--grad1) 14%,transparent),color-mix(in srgb,var(--grad2) 14%,transparent))!important;
}
.stApp .stTabs [aria-selected="true"] *{color:var(--ink)}

/* ── Hero ────────────────────────────────────────────── */
.stApp .hero{
  display:grid;grid-template-columns:1.25fr 1fr;gap:28px;
  align-items:center;margin-bottom:28px;
  padding:36px 40px;
  background:linear-gradient(135deg,var(--cell) 0%,var(--tint) 100%);
  border-radius:20px;
  border:1px solid var(--rule);
  position:relative;overflow:hidden;
}
.stApp .hero::before{
  content:'';
  position:absolute;inset:0;
  background:radial-gradient(ellipse at top left,var(--glow) 0%,transparent 60%);
  pointer-events:none;
}
.stApp .hero h1{
  font-size:3.6rem;font-weight:800;
  letter-spacing:-.04em;line-height:1;margin:0 0 16px;
  background:linear-gradient(135deg,var(--grad1),var(--grad2));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text;
}
.stApp .hero p{
  font-size:1.1rem;line-height:1.65;max-width:52ch;
  margin:0;color:var(--mute);
}

/* ── Banner ──────────────────────────────────────────── */
.stApp .banner{
  background:linear-gradient(90deg,var(--signal),var(--grad1));
  padding:12px 20px;margin:0 0 20px;
  font-weight:600;font-size:1rem;border-radius:12px;
}
.stApp .banner,.stApp .banner *{color:#fff!important}

/* ── Sheet / Grid ────────────────────────────────────── */
.stApp .sheet{
  display:grid;grid-template-columns:repeat(12,1fr);
  gap:2px;background:var(--rule);
  border:1px solid var(--rule);
  border-radius:16px;overflow:hidden;
  margin:4px 0 24px;
  box-shadow:0 4px 32px rgba(0,0,0,0.10);
}
.stApp .cell{background:var(--cell);padding:20px 24px;min-width:0;transition:background .2s}
.stApp .cell:hover{background:var(--tint)}
.stApp .s3{grid-column:span 3}.stApp .s4{grid-column:span 4}
.stApp .s6{grid-column:span 6}.stApp .s12{grid-column:span 12}
@media(max-width:900px){.stApp .hero{grid-template-columns:1fr}.stApp .cell{grid-column:span 12}}

/* ── Stats ───────────────────────────────────────────── */
.stApp .sheet .lbl{
  font-size:.85rem;font-weight:600;text-transform:uppercase;
  letter-spacing:.08em;color:var(--mute);margin-bottom:6px;
}
.stApp .sheet .num{
  font-size:2.8rem;font-weight:700;
  letter-spacing:-.03em;line-height:1.1;color:var(--ink);
}
.stApp .sheet .num.big{
  font-size:5.4rem;font-weight:800;letter-spacing:-.05em;line-height:1;
  background:linear-gradient(135deg,var(--grad1),var(--grad2));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
}
.stApp .sheet .note{font-size:.9rem;color:var(--mute);line-height:1.5;margin-top:4px}

/* ── Gauge ───────────────────────────────────────────── */
.stApp .sheet .gauge{
  height:6px;background:var(--tint);
  border-radius:999px;margin-top:14px;overflow:hidden;
}
.stApp .sheet .gauge i{
  display:block;height:100%;
  background:linear-gradient(90deg,var(--grad1),var(--grad2));
  border-radius:999px;transition:width .4s cubic-bezier(.4,0,.2,1);
}

/* ── Bar rows ────────────────────────────────────────── */
.stApp .sheet .row{display:grid;grid-template-columns:minmax(70px,160px) 1fr 56px;gap:12px;align-items:center;margin:10px 0}
.stApp .sheet .row .name{font-weight:600;font-size:.95rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--ink)}
.stApp .sheet .row .gauge{margin:0}.stApp .sheet .row .gauge i{background:var(--mute)}
.stApp .sheet .row.hit .gauge i{background:linear-gradient(90deg,var(--grad1),var(--grad2))}
.stApp .sheet .row .pct{text-align:right;font-size:.95rem;color:var(--mute);font-weight:600}

/* ── Live word display ───────────────────────────────── */
.stApp .sheet .word{
  font-size:3.8rem;font-weight:800;
  letter-spacing:-.04em;line-height:1.15;min-height:4.4rem;
  color:var(--dim);transition:color .3s,text-shadow .3s;
}
.stApp .sheet .word.on{
  background:linear-gradient(135deg,var(--grad1),var(--grad2));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text;
  text-shadow:none;
  animation:pulse-word 2s ease-in-out infinite;
}
@keyframes pulse-word{
  0%,100%{opacity:1} 50%{opacity:.8}
}

/* ── Tokens ──────────────────────────────────────────── */
.stApp .sheet .tok{
  display:inline-block;font-weight:700;
  padding:4px 14px;margin:3px 6px 3px 0;
  border-radius:999px;
  background:linear-gradient(135deg,color-mix(in srgb,var(--grad1) 14%,transparent),color-mix(in srgb,var(--grad2) 14%,transparent));
  border:1px solid var(--rule);
  color:var(--ink);font-size:.9rem;
}

/* ── Meter ───────────────────────────────────────────── */
.stApp .sheet .meter{display:flex;gap:5px;margin-top:12px}
.stApp .sheet .meter i{flex:1;height:10px;background:var(--tint);border-radius:999px}
.stApp .sheet .meter i.on{
  background:linear-gradient(90deg,var(--grad1),var(--grad2));
  box-shadow:0 0 8px var(--glow);
}

/* ── Sparkline ───────────────────────────────────────── */
.stApp .sheet .spark{width:100%;height:64px;display:block;margin-top:8px}
.stApp .sheet .spark .thr{stroke:var(--signal);stroke-dasharray:4 4;stroke-width:1.5}
.stApp .sheet .spark .ln{fill:none;stroke:url(#grad);stroke-width:2.5}

/* ── Pairs ───────────────────────────────────────────── */
.stApp .pair{
  display:flex;justify-content:space-between;gap:12px;
  padding:10px 0;border-bottom:1px solid var(--rule);
  transition:background .15s;border-radius:4px;
}
.stApp .pair:hover{background:var(--tint);padding-left:8px}
.stApp .pair:last-child{border-bottom:0}
.stApp .pair b{
  font-family:'Space Grotesk',system-ui,sans-serif;font-weight:700;
  color:var(--accent);
}

/* ── Figure ──────────────────────────────────────────── */
.stApp .fig .fg{stroke:url(#figgrad)}
.stApp .fig .fd{stroke:var(--mute)}
.stApp .fig .fx{stroke:var(--signal)}
.stApp .fig .fp{fill:var(--ink);stroke:none}
.stApp .fig text{fill:var(--mute);stroke:none;font:600 11px 'Plus Jakarta Sans',system-ui,sans-serif}
"""
extra = ""
if mode == "Dark":   # the confusion matrix PNG has a white background; flip it to match the dark sheet
    extra += ".stApp .st-key-cm img{filter:invert(1) hue-rotate(180deg)}"
themed_by_streamlit = st.get_option("theme.primaryColor") or os.environ.get("STREAMLIT_THEME_PRIMARY_COLOR")
if not themed_by_streamlit:   # no theme colour configured anywhere: recolour Streamlit's default red controls
    extra += (".stApp [data-testid='stSlider'],.stApp [data-testid='stCheckbox'],.stApp [data-testid='stRadio'],"
              ".stApp [data-baseweb='tab-highlight']{filter:hue-rotate(228deg)}")
root = ":root{" + "".join(f"--{k}:{v};" for k, v in T.items()) + "}"
svg_defs = (
    "<svg width='0' height='0' style='position:absolute'>"
    "<defs>"
    f"<linearGradient id='grad' x1='0' x2='1' y1='0' y2='0'><stop offset='0%' stop-color='{T['grad1']}'/><stop offset='100%' stop-color='{T['grad2']}'/></linearGradient>"
    f"<linearGradient id='figgrad' x1='0' x2='1' y1='0' y2='1'><stop offset='0%' stop-color='{T['grad1']}'/><stop offset='100%' stop-color='{T['grad2']}'/></linearGradient>"
    "</defs></svg>"
)
st.markdown(f"<style>{root}html{{color-scheme:{mode.lower()}}}{STATIC_CSS}{extra}</style>{svg_defs}", unsafe_allow_html=True)

HERO_FIGURE = """<svg class="fig" viewBox="0 0 300 196" width="100%" role="img" aria-label="A signer centred on the shoulder midpoint and scaled by shoulder width" style="fill:none;stroke-linecap:round">
<g class="fg" style="stroke-width:1.6"><circle cx="150" cy="40" r="20"/><path d="M150 60V84M96 88H204M96 88L70 134L86 160M204 88L232 128L216 154"/></g>
<g class="fd" style="stroke-width:1;stroke-dasharray:3 3"><path d="M96 92V170M204 92V170"/></g>
<g class="fd" style="stroke-width:1"><path d="M96 166H204M96 161V171M204 161V171"/></g>
<g class="fx" style="stroke-width:2"><path d="M141 88H159M150 79V97"/></g>
<g class="fp"><circle cx="78" cy="156" r="2.2"/><circle cx="84" cy="164" r="2.2"/><circle cx="91" cy="160" r="2.2"/><circle cx="82" cy="148" r="2.2"/><circle cx="209" cy="150" r="2.2"/><circle cx="216" cy="158" r="2.2"/><circle cx="222" cy="152" r="2.2"/><circle cx="214" cy="143" r="2.2"/></g>
<text x="150" y="189" text-anchor="middle">1 shoulder width</text></svg>"""


# --------------------------------------------------------------------------- building blocks
def cell(span: int, body: str) -> str:
    return f'<div class="cell s{span}">{body}</div>'


def sheet(cells: list) -> str:
    return '<div class="sheet">' + "".join(cells) + "</div>"


def stat(label, value, note="", pct=None, big=False) -> str:
    gauge = f'<div class="gauge"><i style="width:{max(0, min(100, pct)):.0f}%"></i></div>' if pct is not None else ""
    return (f'<div class="lbl">{label}</div><div class="num{" big" if big else ""}">{value}</div>'
            f'<div class="note">{note}</div>{gauge}')


def bars(items) -> str:
    return "".join(
        f'<div class="row{" hit" if i == 0 else ""}"><span class="name">{html.escape(str(n))}</span>'
        f'<div class="gauge"><i style="width:{100 * p:.0f}%"></i></div><span class="pct">{100 * p:.0f}%</span></div>'
        for i, (n, p) in enumerate(items))


def meter(streak: int, total: int) -> str:
    return '<div class="meter">' + "".join(f'<i class="{"on" if i < streak else ""}"></i>' for i in range(total)) + "</div>"


def spark(vals: list, thr: float) -> str:
    if len(vals) < 2:
        return '<div class="note">Waiting for predictions.</div>'
    n, ty = len(vals), 58 - 56 * thr
    pts = " ".join(f"{i * 240 / (n - 1):.1f},{58 - 56 * v:.1f}" for i, v in enumerate(vals))
    return (f'<svg class="spark" viewBox="0 0 240 60" preserveAspectRatio="none"><line class="thr" x1="0" x2="240" '
            f'y1="{ty:.1f}" y2="{ty:.1f}"/><polyline class="ln" points="{pts}"/></svg>')


def themed(chart, height=190):
    """Altair chart in the active palette (Streamlit's own chart theme is switched off)."""
    font = dict(labelFont="Plus Jakarta Sans", titleFont="Plus Jakarta Sans", labelFontSize=12, titleFontSize=12)
    return (chart.properties(width="container", height=height, background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=T["mute"], titleColor=T["mute"], gridColor=T["rule"],
                            domainColor=T["rule"], tickColor=T["rule"], **font)
            .configure_legend(labelColor=T["ink"], titleColor=T["mute"], orient="top", **font))


def show(chart, height=190):
    st.altair_chart(themed(chart, height), theme=None)


def read_csv(name: str):
    p = R / name
    return pd.read_csv(p) if p.exists() else None


def need(cmd: str, what: str):
    st.info(f"No {what} yet. Run `{cmd}` to create it.")


def _wrist_trajectory(seq) -> pd.DataFrame:
    rows = [{"frame": i, "wrist": w, "axis": a, "value": float(seq[i, idx, j])}
            for i in range(len(seq)) for w, idx in (("Left wrist", 15), ("Right wrist", 16))
            for a, j in (("Sideways", 0), ("Height", 1))]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- cached work
@st.cache_resource(show_spinner="Loading model...")
def get_model(ckpt_path: str, mtime: float):
    from infer import load_inference_model
    return load_inference_model(ckpt_path, "cpu")


@st.cache_data(show_spinner=False, max_entries=8)
def probe_video(data: bytes, suffix: str) -> tuple[int, float]:
    import cv2
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(data)
        tmp = f.name
    try:
        cap = cv2.VideoCapture(tmp)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        cap.release()
    finally:
        os.unlink(tmp)
    return max(0, n_frames), fps if fps > 0 else 25.0


@st.cache_data(show_spinner=False, max_entries=8)
def analyse_upload(data: bytes, suffix: str, ckpt_path: str, ckpt_mtime: float,
                   frame_start: int = 1, frame_end: int = -1):
    import numpy as np
    import preprocess as pp
    from infer import predict_video
    from viz import render_overlay_gif

    model, names = get_model(ckpt_path, ckpt_mtime)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(data)
        tmp = f.name
    try:
        raw, top5 = predict_video(tmp, model, names, frame_start=frame_start, frame_end=frame_end)
        gif = render_overlay_gif(tmp, raw, frame_start=frame_start, frame_end=frame_end)
    finally:
        os.unlink(tmp)
    seq = pp.preprocess_clip(raw)
    return gif, top5, _wrist_trajectory(seq), {
        "frames": int(len(raw)),
        "hand_rate": float(np.mean(np.any(raw[:, config.N_POSE:] != 0, axis=(1, 2)))),
    }


@st.cache_data(show_spinner=False, max_entries=8)
def analyse_sample(npy_path: str, ckpt_path: str, ckpt_mtime: float, dark_mode: bool):
    import numpy as np
    import preprocess as pp
    from infer import predict_clip, top_k
    from viz import render_landmarks_gif

    model, names = get_model(ckpt_path, ckpt_mtime)
    raw = np.load(npy_path)
    probs = predict_clip(model, raw)
    top5 = top_k(probs, names)
    bg = (14, 17, 32) if dark_mode else (245, 243, 255)
    gif = render_landmarks_gif(raw, bg_bgr=bg)
    seq = pp.preprocess_clip(raw)
    return gif, top5, _wrist_trajectory(seq), {
        "frames": int(len(raw)),
        "hand_rate": float(np.mean(np.any(raw[:, config.N_POSE:] != 0, axis=(1, 2)))),
    }


# --------------------------------------------------------------------------- sidebar controls
sb.markdown(
    f"<div style='padding:16px 0 8px;font-size:1.1rem;font-weight:800;font-family:Space Grotesk,sans-serif;background:linear-gradient(135deg,{T['grad1']},{T['grad2']});-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text'>⚡ Detection Settings</div>",
    unsafe_allow_html=True,
)
sb.markdown("**🎯 Word Trigger Rules**")
conf_threshold = sb.slider("Confidence threshold", 0.05, 0.99, 0.60, 0.05,
                           help="A word appears only if the top guess is at least this confident.")
stability = sb.slider("Stability — same guess in a row", 1, 10, 3,
                      help="The same word must win this many predictions in a row.")
smooth_window = sb.slider("Probability smoothing (windows)", 1, 8, 3,
                          help="Average probabilities over the last N predictions to reduce single-frame jitter.")
min_hand_fraction = sb.slider("Min. hand visibility (frames %)", 0.0, 1.0, 0.30, 0.05,
                              help="Below this, nothing is predicted, so an idle pose never produces a word.")
sb.markdown("**⏱ Speed & Window**")
predict_every = sb.slider("Run inference every N frames", 1, 30, 3, help="Larger values use less CPU but react more slowly.")
window = sb.slider("Frame window length", 16, 96, config.SEQ_LEN, 4,
                   help="The model sees 32 frames, so longer windows are resampled. Training clips are whole "
                        "signs, so try a longer window if your webcam runs at 10 to 15 FPS.")
sb.markdown("**🖥 Display & Audio**")
mirror_view = sb.checkbox("Mirror video (selfie view)", value=True,
                          help="Display only. The model always receives the unmirrored frame.")
show_landmarks = sb.checkbox("Draw landmark skeleton", value=True,
                             help="Overlay detected pose and hand landmarks on the live feed.")
tts_enabled = sb.checkbox("Speak recognised words (TTS)", value=False,
                          help="Use browser speech synthesis whenever a new word is accepted.")

# --------------------------------------------------------------------------- hero and status
summary = json.loads((R / "train_summary.json").read_text()) if (R / "train_summary.json").exists() else None
splits = read_csv("dataset_counts_split.csv")
if synthetic:
    st.markdown('<div class="banner">🧪 Synthetic Demo Mode — These numbers confirm the pipeline runs correctly and are not representative of real sign language recognition performance.</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hero"><div><h1>SignSense AI</h1><p>Real-time recognition of 100 everyday ASL signs — powered by body pose estimation, not raw pixels. Each frame is normalized to shoulder position and scale, making it robust to any distance or camera angle.</p></div><div>{HERO_FIGURE}</div></div>', unsafe_allow_html=True)
arch_note = f"{summary.get('model_label', 'GRU')} · " if summary and summary.get("model_label") else ""
model_cell = (stat("Model", "Ready", f"{arch_note}Best epoch {summary['best_epoch']}, val top-1 "
                   f"{100 * summary['best_val_top1']:.1f}%.") if CKPT.exists() and summary else
              stat("Model", "Ready" if CKPT.exists() else "Not trained",
                   "" if CKPT.exists() else "Run python src/train.py."))
test_n = int(splits.set_index("split").loc["test", "usable"]) if splits is not None else None
st.markdown(sheet([
    cell(4, model_cell),
    cell(4, stat("Test clips", str(test_n) if test_n is not None else "None yet",
                 "Usable clips in the official test split." if test_n is not None else "Run python src/download.py.")),
    cell(4, stat("Data", "Synthetic" if synthetic else "WLASL100",
                 "Generated for a code check." if synthetic else "Official train, val and test splits.")),
]), unsafe_allow_html=True)

tab_results, tab_upload, tab_live = st.tabs(["📊 Results & Analytics", "📂 Analyse a Clip", "🎥 Live Recognition"])

# --------------------------------------------------------------------------- results
with tab_results:
    m = read_csv("metrics.csv")
    if m is None:
        need("python src/evaluate.py", "test results")
    else:
        gru_rows = m[m["model"].str.contains("GRU", na=False)]
        base_rows = m[m["model"].str.startswith("Baseline")]
        if gru_rows.empty or base_rows.empty:
            st.dataframe(m, hide_index=True, width="stretch")
        else:
            g, b = gru_rows.iloc[0], base_rows.iloc[0]
            g_name = str(g["model"])
            delta = 100 * (g["top1"] - b["top1"])
            st.markdown(sheet([
                cell(6, stat(f"Top-1 accuracy, {g_name}", f"{100 * g['top1']:.1f}%",
                             f"{int(g['n_test'])} official test clips. 95% interval {100 * g['top1_ci95_low']:.0f} to "
                             f"{100 * g['top1_ci95_high']:.0f}%.", 100 * g["top1"], big=True)),
                cell(3, stat("Right sign in top 5", f"{100 * g['top5']:.1f}%",
                             "A hit if the true sign is among five guesses.", 100 * g["top5"])),
                cell(3, stat("Macro F1", f"{100 * g['macro_f1']:.1f}%",
                             "Averages over signs, so rare ones count equally.", 100 * g["macro_f1"])),
                cell(12, f'<div class="lbl">Top-1 against the simple baseline ({"ahead by " if delta >= 0 else "behind by "}'
                         f'{abs(delta):.1f} points)</div>' + bars([(g_name, g["top1"]), ("Baseline", b["top1"])])
                         + '<div class="note">The baseline averages landmarks over time and fits logistic regression.</div>'),
            ]), unsafe_allow_html=True)

    log = read_csv("training_log.csv")
    st.markdown("### 📈 Training Learning Curves")
    if log is None:
        need("python src/train.py", "training log")
    else:
        long = log.melt("epoch", ["train_loss", "val_loss", "train_acc", "val_acc"], "key", "value")
        long["Split"] = long["key"].str.split("_").str[0].map({"train": "Train", "val": "Validation"})
        long["metric"] = long["key"].str.split("_").str[1].map({"loss": "Loss", "acc": "Accuracy"})
        best = summary["best_epoch"] if summary else None
        cols = st.columns(2)
        for col, metric in zip(cols, ("Loss", "Accuracy")):
            ln = alt.Chart(long[long["metric"] == metric]).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("epoch:Q", title="Epoch"), y=alt.Y("value:Q", title=metric),
                color=alt.Color("Split:N", scale=alt.Scale(domain=["Train", "Validation"], range=[T["mute"], T["accent"]]), title=None),
                tooltip=["epoch", "Split", alt.Tooltip("value:Q", format=".3f", title=metric)])
            if best:
                ln = ln + alt.Chart(pd.DataFrame({"epoch": [best]})).mark_rule(strokeDash=[4, 4], color=T["signal"]).encode(x="epoch:Q")
            with col:
                show(ln)
        st.caption("Hover a point for exact values. The dashed line marks the epoch that was kept. "
                   "A widening gap between train and validation means overfitting.")

    pc, pairs = read_csv("per_class_metrics.csv"), read_csv("top_confused_pairs.csv")
    left, right = st.columns(2)
    with left:
        st.markdown("### 🔍 Hardest Signs to Recognise")
        if pc is None:
            need("python src/evaluate.py", "per-sign results")
        else:
            seen = pc[pc["support"] > 0]
            weak = seen.sort_values(["gru_recall", "support"]).head(12)
            show(alt.Chart(weak).mark_bar(color=T["accent"]).encode(
                y=alt.Y("gloss:N", sort=None, title=None),
                x=alt.X("gru_recall:Q", title="Share of this sign's test clips found", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                tooltip=["gloss", alt.Tooltip("gru_recall:Q", format=".0%", title="Recall"), "support"]), 300)
            st.caption(f"{int((seen['gru_recall'] == 1).sum())} signs were always found and "
                       f"{int((seen['gru_recall'] == 0).sum())} never were. Signs with one or two test clips are noisy.")
    with right:
        st.markdown("### 🔀 Most Confused Sign Pairs")
        if pairs is None:
            need("python src/evaluate.py", "confusion results")
        else:
            gp = pairs[pairs["model"].str.contains("GRU", na=False)]
            body = "".join(
                f'<div class="pair"><span><b>{html.escape(r.sign_a)}</b> and <b>{html.escape(r.sign_b)}</b></span>'
                f'<span class="note">{int(r.a_predicted_as_b)} and {int(r.b_predicted_as_a)} swapped</span></div>'
                for r in gp.itertuples()) or '<div class="note">No misclassified test clips.</div>'
            st.markdown(sheet([cell(12, body)]), unsafe_allow_html=True)
            st.caption("Ranked by how often either sign was taken for the other on the test set.")

    with st.container(border=True, key="cm"):
        st.markdown("### 🔲 Interactive Confusion Explorer")
        cells_df = read_csv("confusion_cells.csv")
        if cells_df is not None and not cells_df.empty:
            off_diag = cells_df[cells_df["true_gloss"] != cells_df["pred_gloss"]]
            if not off_diag.empty:
                focus_classes = (
                    pd.concat([off_diag["true_gloss"], off_diag["pred_gloss"]])
                    .value_counts().head(18).index.tolist()
                )
            else:
                focus_classes = cells_df["true_gloss"].value_counts().head(18).index.tolist()
            sub = cells_df[cells_df["true_gloss"].isin(focus_classes) & cells_df["pred_gloss"].isin(focus_classes)]
            heat = alt.Chart(sub).mark_rect(cornerRadius=4).encode(
                x=alt.X("pred_gloss:N", title="Predicted sign", sort=focus_classes),
                y=alt.Y("true_gloss:N", title="True sign", sort=focus_classes),
                color=alt.Color("rate:Q", title="Rate", scale=alt.Scale(range=[T["tint"], T["accent"]])),
                tooltip=[
                    alt.Tooltip("true_gloss:N", title="True sign"),
                    alt.Tooltip("pred_gloss:N", title="Predicted sign"),
                    alt.Tooltip("count:Q", title="Clips"),
                    alt.Tooltip("rate:Q", format=".0%", title="Row share"),
                ],
            )
            show(heat, 380)
            st.caption("Hover cells for exact counts. Focused on the most active / confused classes; expand below for all 100.")
        if (R / "confusion_matrix.png").exists():
            with st.expander("View full 100×100 confusion matrix image", expanded=(cells_df is None)):
                st.image(str(R / "confusion_matrix.png"))
                st.caption("Rows are the true sign, columns the model's answer. A bright diagonal is good; "
                           "bright cells off it are mistakes.")
        elif cells_df is None:
            need("python src/evaluate.py", "confusion matrix")

    if pc is not None:
        st.markdown("### 📚 Vocabulary & Per-Sign Explorer")
        q = st.text_input("🔎 Search signs (100 classes)", placeholder="Type a sign name (e.g., book, drink, sign012)...")
        view_pc = pc[pc["gloss"].str.contains(q.strip(), case=False, na=False)] if q.strip() else pc
        display_pc = view_pc[["label", "gloss", "support", "gru_precision", "gru_recall", "gru_f1"]].rename(
            columns={"label": "ID", "gloss": "Sign", "support": "Test clips",
                     "gru_precision": "Precision", "gru_recall": "Recall", "gru_f1": "F1"}
        )
        st.dataframe(display_pc, hide_index=True, width="stretch")

    st.markdown("### 🗂 Dataset Availability")
    if splits is None:
        need("python src/download.py", "dataset counts")
    else:
        sd, span = splits.set_index("split"), {"train": 6, "val": 3, "test": 3}
        st.markdown(sheet([cell(span[s], stat(f"{s} split", f"{int(sd.loc[s, 'usable'])}",
                                              f"usable of {int(sd.loc[s, 'meta'])} listed. {int(sd.loc[s, 'downloaded'])} downloaded.",
                                              float(sd.loc[s, "pct_usable"]))) for s in ("train", "val", "test")]),
                    unsafe_allow_html=True)
        st.caption("Many original links are dead. Only clips that downloaded and showed a body are used.")
        cd = read_csv("dataset_counts_class.csv")
        if cd is not None:
            with st.expander("Clips per sign"):
                st.dataframe(cd, hide_index=True)

# --------------------------------------------------------------------------- upload
def _render_analysis_result(gif: bytes, top5: list, traj: pd.DataFrame, qs: dict,
                            caption_text: str, true_label: str | None = None):
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.image(gif)
        st.caption(caption_text)
    name, p = top5[0]
    subtitle = f"{100 * p:.0f}% confident" + (f" · True sign: {html.escape(true_label)}" if true_label else "")
    with right:
        st.markdown(sheet([
            cell(12, stat("Best guess", html.escape(name), subtitle, 100 * p)),
            cell(12, '<div class="lbl">Five most likely signs</div>' + bars(top5)),
            cell(6, stat("Frames read", str(qs["frames"]))),
            cell(6, stat("Hands seen in", f"{100 * qs['hand_rate']:.0f}%", "of frames")),
        ]), unsafe_allow_html=True)
        if qs["hand_rate"] < 0.3:
            st.warning("Hands were found in very few frames, so this guess is unreliable.")
        if qs["frames"] > 150:
            st.warning("This clip is long. Use the trim range above to isolate just the sign.")
    st.markdown("### 🕹 Landmark Motion — What the Model Processes")
    cx, cy = st.columns(2)
    for col, axis in ((cx, "Sideways"), (cy, "Height")):
        d = traj[traj["axis"] == axis]
        ch = alt.Chart(d).mark_line(strokeWidth=2).encode(
            x=alt.X("frame:Q", title="Step (the clip is resampled to 32)"),
            y=alt.Y("value:Q", title=f"{axis}, in shoulder widths",
                    scale=alt.Scale(reverse=(axis == "Height"))),
            color=alt.Color("wrist:N", scale=alt.Scale(range=[T["accent"], T["signal"]]), title=None),
            tooltip=["wrist", "frame", alt.Tooltip("value:Q", format=".2f")])
        with col:
            show(ch, 170)
    st.caption("Wrist positions after centring on the shoulders and scaling by shoulder width.")


with tab_upload:
    st.markdown("### 🎬 Analyse Your Sign")
    st.write("Upload a short video clip showing a single ASL sign with your upper body and both hands clearly visible, "
             "or test one of the cached landmark samples directly.")
    if not CKPT.exists():
        need("python src/train.py", "trained model")
    else:
        up = st.file_uploader("Video file", type=["mp4", "mov", "avi", "webm", "mkv"])
        if up is not None:
            raw_bytes = up.getvalue()
            suffix = Path(up.name).suffix or ".mp4"
            total_frames, vid_fps = probe_video(raw_bytes, suffix)
            f_start, f_end = 1, -1
            if total_frames > 10:
                f_start, f_end = st.slider(
                    f"✂️ Trim frames ({total_frames} frames @ {vid_fps:.0f} FPS)",
                    1, total_frames, (1, total_frames),
                    help="Isolate just the sign so irrelevant frames before/after are excluded.",
                )
            try:
                with st.spinner("Finding hands and body, then reading the sign..."):
                    gif, top5, traj, qs = analyse_upload(
                        raw_bytes, suffix, str(CKPT), CKPT.stat().st_mtime, f_start, f_end
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(f"This video could not be read: {exc}. Try an mp4 where the signer is clearly visible.")
            else:
                _render_analysis_result(
                    gif, top5, traj, qs,
                    "Detected landmarks: body in cyan, left hand violet, right hand pink.",
                )
        else:
            manifest_path = DATA_DIR / "manifest.csv"
            lm_dir = DATA_DIR / "landmarks"
            if manifest_path.exists() and lm_dir.exists():
                mf = pd.read_csv(manifest_path, dtype={"video_id": str})
                test_rows = mf[mf["split"] == "test"]
                test_rows = test_rows[[(lm_dir / f"{v}.npy").exists() for v in test_rows["video_id"]]]
                if not test_rows.empty:
                    st.markdown("#### ✨ Or test a cached test-split sample")
                    options = {
                        f"{r.gloss} (clip {r.video_id})": (str(lm_dir / f"{r.video_id}.npy"), str(r.gloss))
                        for r in test_rows.head(25).itertuples()
                    }
                    chosen = st.selectbox("Choose a sample test clip", list(options))
                    if st.button("▶ Run Sample Inference", key="run_sample_btn"):
                        sample_path, true_gloss = options[chosen]
                        gif, top5, traj, qs = analyse_sample(
                            sample_path, str(CKPT), CKPT.stat().st_mtime, mode == "Dark"
                        )
                        _render_analysis_result(
                            gif, top5, traj, qs,
                            "Rendered skeleton landmarks from the cached test sequence.",
                            true_label=true_gloss,
                        )


# --------------------------------------------------------------------------- live
def live_panel(s: dict, confs: list) -> str:
    word = s.get("word")
    shown = f'<div class="word on">{html.escape(word)}</div>' if word else '<div class="word">...</div>'
    status = {"ok": "Reading your signs.", "no_hands": "Show your hands to the camera.",
              "warming_up": "Filling the window."}.get(s["status"], s["status"])
    guesses = bars(s["top5"]) if s["top5"] else '<div class="note">Nothing to rank yet.</div>'
    said = "".join(f'<span class="tok">{html.escape(w)}</span>' for w in s["history"]) or \
        '<span class="note">No words recognised yet.</span>'
    return sheet([
        cell(12, f'<div class="lbl">Recognised word</div>{shown}<div class="note">{status}</div>'),
        cell(6, f'<div class="lbl">Same guess in a row</div><div class="num">{min(s.get("streak", 0), stability)}'
                f' of {stability}</div>{meter(s.get("streak", 0), stability)}'),
        cell(6, f'<div class="lbl">Confidence, with your threshold dashed</div>{spark(confs, conf_threshold)}'),
        cell(12, f'<div class="lbl">Current guesses</div>{guesses}'),
        cell(4, stat("Frames per second", f"{s.get('fps', 0):.0f}")),
        cell(4, stat("Window", s["buffer"])),
        cell(4, stat("Hands seen", f"{100 * s['hand_fraction']:.0f}%")),
        cell(12, f'<div class="lbl">Said so far</div>{said}'),
    ])


with tab_live:
    st.markdown("### 🤟 Live Sign Recognition")
    st.write("Press **Start**, grant camera access, then sign one word at a time with both hands in frame. "
             "A recognised word appears only when the model is both confident and stable — tune those thresholds in the sidebar.")
    if not CKPT.exists():
        need("python src/train.py", "trained model")
    else:
        try:
            from live_processor import SignProcessor
            from streamlit_webrtc import RTCConfiguration, webrtc_streamer
        except (ImportError, OSError) as exc:
            st.warning(
                f"Live WebRTC webcam streaming is unavailable in this environment ({exc}). "
                "Use **Results & Analytics**, **Analyse a Clip**, or `python src/infer.py --webcam`."
            )
            RTCConfiguration = None
            webrtc_streamer = None

        if webrtc_streamer is not None:
            model, class_names = get_model(str(CKPT), CKPT.stat().st_mtime)
            settings = dict(conf_threshold=conf_threshold, stability=stability, predict_every=predict_every,
                            window=window, min_hand_fraction=min_hand_fraction, mirror_view=mirror_view,
                            show_landmarks=show_landmarks, smooth_window=smooth_window)
            left, right = st.columns([3, 2])
            with left:
                ctx = webrtc_streamer(
                    key="wlasl-live",
                    video_processor_factory=lambda: SignProcessor(model, class_names, settings),
                    rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
                    media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480},
                                                        "frameRate": {"ideal": 30}}, "audio": False},
                    async_processing=True,
                )
            if ctx.video_processor:
                ctx.video_processor.update_settings(**settings)
            with right:
                c1, c2 = st.columns([1, 2])
                if c1.button("🧹 Clear History", key="clear_hist_btn") and ctx.video_processor:
                    ctx.video_processor.clear_history()
                sentence_box = c2.empty()
                panel = st.empty()
                tts_slot = st.empty()
            confs = []
            panel.markdown(live_panel({"status": "warming_up", "top5": [], "history": [], "buffer": f"0/{window}",
                                       "hand_fraction": 0.0, "fps": 0}, confs), unsafe_allow_html=True)
            last_spoken = st.session_state.get("last_spoken_count", 0)
            while ctx.state.playing:
                if ctx.video_processor is not None:
                    snap = ctx.video_processor.get_snapshot()
                    confs = (confs + [snap["top5"][0][1] if snap["top5"] else 0.0])[-60:]
                    panel.markdown(live_panel(snap, confs), unsafe_allow_html=True)
                    hist = snap.get("history", [])
                    sentence_box.caption("Sentence: " + (" ".join(hist) if hist else "—"))
                    if tts_enabled and hist and len(hist) != last_spoken:
                        last_spoken = len(hist)
                        st.session_state["last_spoken_count"] = last_spoken
                        spoken_js = json.dumps(hist[-1])
                        with tts_slot:
                            components.html(
                                f"<script>window.speechSynthesis && window.speechSynthesis.speak(new SpeechSynthesisUtterance({spoken_js}));</script>",
                                height=0,
                            )
                time.sleep(0.25)
