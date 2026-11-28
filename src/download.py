"""Fetch WLASL metadata and videos for WLASL100, and log what is actually available.

WLASL100 = the first 100 glosses in WLASL_v0.3.json (the file is ordered by
instance count; this gives the 2,038 instances / 1,442 train / 338 val / 258 test
of the published WLASL100 subset). The OFFICIAL `split` field is kept as-is.

Many of the original links are dead (removed YouTube videos, offline sites), so
the number you end up with is lower than 2,038. This script records the outcome
of every instance in data/manifest.csv and writes per-split / per-class counts to
results/dataset_counts_*.csv.

Usage:
    python src/download.py                              # download from original links
    python src/download.py --kaggle-dir D:\\wlasl_mirror  # use videos you already have
    python src/download.py --retry-failed               # retry links that failed earlier
    python src/download.py --limit 50                   # quick trial on 50 instances
Re-running is safe: finished videos are skipped.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import cv2
import pandas as pd
import requests
from tqdm import tqdm

import config
import utils

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".swf"}
YT_FORMAT = "best[ext=mp4][height<=480]/best[height<=480]/best"


# --------------------------------------------------------------------------- metadata
def load_metadata(path: Path, kaggle_dir: Path | None) -> list:
    if not path.exists() and kaggle_dir is not None:
        found = next(kaggle_dir.rglob("WLASL_v0.3.json"), None)
        if found:
            print(f"Using metadata from mirror: {found}")
            path = found
    if not path.exists():
        print(f"Downloading metadata -> {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(config.WLASL_METADATA_URL, headers=HEADERS, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_instances(metadata: list, num_classes: int) -> pd.DataFrame:
    rows = []
    for label, entry in enumerate(metadata[:num_classes]):
        for inst in entry["instances"]:
            rows.append({
                "video_id": str(inst["video_id"]),
                "gloss": entry["gloss"],
                "label": label,
                "split": inst["split"],            # official split, never re-shuffled
                "signer_id": inst.get("signer_id", -1),
                "source": inst.get("source", ""),
                "url": inst["url"],
                "frame_start": int(inst.get("frame_start", 1)),
                "frame_end": int(inst.get("frame_end", -1)),
                "bbox": ",".join(str(int(b)) for b in inst.get("bbox", [])),
                "fps": inst.get("fps", 25),
                "path": "", "status": "pending", "reason": "",
            })
    df = pd.DataFrame(rows)
    assert df["video_id"].is_unique, "video_id values must be unique"
    assert set(df["split"]) <= set(config.SPLITS), f"unexpected splits: {set(df['split'])}"
    return df


# --------------------------------------------------------------------------- helpers
def is_youtube(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return "youtube.com" in host or "youtu.be" in host


def find_existing(video_id: str) -> Path | None:
    for p in sorted(config.VIDEOS_DIR.glob(f"{video_id}.*")):
        if p.suffix.lower() in VIDEO_EXTS and p.suffix.lower() != ".swf":
            return p
    return None


def decodes(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    try:
        ok, _ = cap.read()
        return bool(ok)
    finally:
        cap.release()


def convert_swf(swf: Path) -> Path:
    """Convert a Flash clip to mp4 with the ffmpeg binary bundled in imageio-ffmpeg."""
    import imageio_ffmpeg
    out = swf.with_suffix(".mp4")
    proc = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(swf), "-an", str(out)],
        capture_output=True, timeout=180,
    )
    if proc.returncode != 0 or not out.exists():
        out.unlink(missing_ok=True)
        raise RuntimeError("swf_conversion_failed")
    swf.unlink(missing_ok=True)
    return out


def download_direct(url: str, video_id: str, timeout: int) -> Path:
    u = urlparse(url)
    ext = Path(u.path).suffix.lower() or ".mp4"
    dest = config.VIDEOS_DIR / f"{video_id}{ext}"
    tmp = dest.with_name(dest.name + ".part")
    headers = {**HEADERS, "Referer": f"{u.scheme}://{u.netloc}/"}
    t0 = time.monotonic()
    with requests.get(url, headers=headers, stream=True, timeout=(10, timeout)) as r:
        if r.status_code != 200:
            raise RuntimeError(f"http_{r.status_code}")
        if "text/html" in r.headers.get("Content-Type", "").lower():
            raise RuntimeError("html_page_not_video")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)
                if time.monotonic() - t0 > 180:
                    raise RuntimeError("download_too_slow")
    if tmp.stat().st_size < 2048:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("file_too_small")
    tmp.replace(dest)
    return dest


class _SilentLogger:
    """yt-dlp prints an ERROR line per dead video even with quiet=True; failures are
    already recorded in the manifest, so keep the console readable."""
    def debug(self, msg): pass
    def info(self, msg): pass
    def warning(self, msg): pass
    def error(self, msg): pass


def download_youtube(url: str, video_id: str, fmt: str, max_mb: int) -> Path:
    import yt_dlp
    opts = {
        "logger": _SilentLogger(),
        "outtmpl": str(config.VIDEOS_DIR / f"{video_id}.%(ext)s"),
        "format": fmt, "quiet": True, "no_warnings": True, "noprogress": True,
        "noplaylist": True, "retries": 1, "fragment_retries": 1, "socket_timeout": 20,
        "max_filesize": max_mb * 1024 * 1024,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    p = find_existing(video_id)
    if p is None:
        raise RuntimeError("no_file_after_youtube_download")
    return p


def short_reason(exc: Exception) -> str:
    msg = str(exc).replace("\n", " ")
    if isinstance(exc, requests.exceptions.SSLError):
        return "ssl_error"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return "connection_error"
    if isinstance(exc, requests.exceptions.Timeout):
        return "timeout"
    low = msg.lower()
    if any(k in low for k in ("failed to resolve", "name or service not known", "connection", "timed out",
                              "network is unreachable")):
        return "connection_error"
    if "yt_dlp" in type(exc).__module__ or "ERROR:" in msg:
        m = re.sub(r"\s+", " ", re.sub(r"^ERROR:\s*(\[[^\]]+\]\s*[\w-]+:\s*)?", "", msg)).strip()
        return "youtube: " + m[:70]
    return msg[:80] if isinstance(exc, RuntimeError) else f"{type(exc).__name__}: {msg[:60]}"


# --------------------------------------------------------------------------- worker
def fetch_one(row: dict, args, yt_sem: threading.Semaphore) -> dict:
    vid, url = row["video_id"], row["url"]
    try:
        if is_youtube(url):
            with yt_sem:  # be gentle with YouTube
                path = download_youtube(url, vid, args.yt_format, args.max_mb)
        else:
            path = download_direct(url, vid, args.timeout)
        if path.suffix.lower() == ".swf":
            path = convert_swf(path)
        if not decodes(path):
            path.unlink(missing_ok=True)
            raise RuntimeError("undecodable_video")
        return {"video_id": vid, "status": "ok", "path": path.relative_to(config.DATA_DIR).as_posix(), "reason": ""}
    except Exception as exc:  # noqa: BLE001 - we want to log every failure mode
        return {"video_id": vid, "status": "failed", "path": "", "reason": short_reason(exc)}


# --------------------------------------------------------------------------- mirror
def index_mirror(root: Path) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in VIDEO_EXTS and p.suffix.lower() != ".swf":
            idx.setdefault(p.stem, p)
    print(f"Indexed {len(idx)} videos in {root}")
    return idx


def mirror_lookup(idx: dict[str, Path], vid: str) -> Path | None:
    return idx.get(vid) or idx.get(vid.lstrip("0")) or idx.get(vid.zfill(5))


# --------------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-classes", type=int, default=config.NUM_CLASSES)
    ap.add_argument("--metadata", type=Path, default=config.METADATA_PATH,
                    help="local WLASL_v0.3.json (downloaded from GitHub if missing)")
    ap.add_argument("--kaggle-dir", type=Path, default=None,
                    help="folder of already-downloaded videos named <video_id>.mp4 (any depth). "
                         "No downloading is done; videos are used in place.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--youtube-workers", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=30, help="per-read socket timeout (s)")
    ap.add_argument("--max-mb", type=int, default=150, help="skip YouTube videos bigger than this")
    ap.add_argument("--yt-format", default=YT_FORMAT)
    ap.add_argument("--skip-youtube", action="store_true")
    ap.add_argument("--retry-failed", action="store_true", help="retry instances that failed earlier")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N instances (testing)")
    return ap.parse_args()


def main():
    args = parse_args()
    config.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.metadata, args.kaggle_dir)
    df = build_instances(metadata, args.num_classes)
    if args.limit:
        df = df.head(args.limit).copy()
    print(f"{len(df)} instances in {df['label'].nunique()} classes: "
          f"{df['split'].value_counts().to_dict()}")

    prev = {}
    if config.MANIFEST_PATH.exists():
        old = utils.load_manifest()
        prev = old.set_index("video_id")[["status", "path", "reason"]].to_dict("index")

    results: dict[str, dict] = {}
    todo: list[dict] = []
    mirror = index_mirror(args.kaggle_dir) if args.kaggle_dir else None

    for row in df.to_dict("records"):
        vid = row["video_id"]
        if mirror is not None:
            p = mirror_lookup(mirror, vid)
            results[vid] = ({"status": "ok", "path": str(p), "reason": "mirror"} if p
                            else {"status": "failed", "path": "", "reason": "not_in_mirror"})
            continue
        existing = find_existing(vid)
        if existing is not None and decodes(existing):
            results[vid] = {"status": "ok", "path": existing.relative_to(config.DATA_DIR).as_posix(),
                            "reason": ""}
        elif prev.get(vid, {}).get("status") == "failed" and not args.retry_failed:
            results[vid] = {"status": "failed", "path": "", "reason": prev[vid]["reason"]}
        elif args.skip_youtube and is_youtube(row["url"]):
            results[vid] = {"status": "failed", "path": "", "reason": "skipped_youtube"}
        else:
            todo.append(row)

    if todo:
        print(f"Downloading {len(todo)} videos "
              f"({len(df) - len(todo)} already done / skipped). Ctrl+C is safe: re-run to resume.")
        yt_sem = threading.Semaphore(args.youtube_workers)
        ex = ThreadPoolExecutor(max_workers=args.workers)
        futs = [ex.submit(fetch_one, r, args, yt_sem) for r in todo]
        try:
            for fut in tqdm(as_completed(futs), total=len(futs), unit="video"):
                res = fut.result()
                results[res["video_id"]] = {k: res[k] for k in ("status", "path", "reason")}
        except KeyboardInterrupt:
            print("\nInterrupted - saving progress...")
            ex.shutdown(wait=False, cancel_futures=True)
        else:
            ex.shutdown()

    for col in ("status", "path", "reason"):
        df[col] = [results.get(v, {}).get(col, "pending" if col == "status" else "") for v in df["video_id"]]
    utils.save_manifest(df)

    # ---- report
    ok = df["status"].eq("ok")
    print(f"\nDownloaded/available: {ok.sum()} / {len(df)} ({100 * ok.mean():.1f}%)")
    print("Top failure reasons:")
    for reason, n in Counter(df.loc[~ok, "reason"]).most_common(8):
        print(f"  {n:5d}  {reason}")
    df["host"] = df["url"].map(lambda u: urlparse(u).netloc.replace("www.", ""))
    by_host = df.groupby("host")["status"].agg(total="size", ok=lambda s: int((s == "ok").sum()))
    print("\nSuccess by host (top 8 by volume):")
    print(by_host.sort_values("total", ascending=False).head(8).to_string())
    utils.write_dataset_counts(df)
    print(f"\nManifest: {config.MANIFEST_PATH}\nNext: python src/extract.py")


if __name__ == "__main__":
    main()
