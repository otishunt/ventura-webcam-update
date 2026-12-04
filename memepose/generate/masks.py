"""Person masks for M2's background-compositing augmentation (no image editing, no GPU).

    python -m memepose.generate.masks --config configs/delta.yaml \
        --synthetic-images /work/hdd/bjeg/meme-pose/work/synthetic/batch1b/synthetic_frames.csv

Runs MediaPipe's multiclass selfie segmenter on every real training crop (crops/frames.csv)
and, optionally, on the accepted edits and their unedited source crops of synthetic runs, so
the syn and ctl arms can be composited too. Writes to paths.masks:

  masks.npy    uint8 (N, R, R): person probability x 255 (R = --size, default 128)
  index.csv    path, coverage (mean person probability), row in masks.npy

Masks are keyed by image path, so evaluate.py can find them whichever arm loads the image.
The person's pixels are never changed: training swaps only the background (m2.aug.bg_p), so
the pose and expression, and therefore the label, are preserved by construction.
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config, parse_overrides

MODEL_NAME = "selfie_multiclass_256x256.tflite"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_multiclass_256x256/float32/latest/" + MODEL_NAME)

_SEG = None
_SIZE = 128


def _init(model_path: str, size: int) -> None:
    global _SEG, _SIZE
    from mediapipe.tasks.python import BaseOptions, vision
    _SEG = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE, output_confidence_masks=True,
        output_category_mask=False))
    _SIZE = size


def person_mask(path: str) -> np.ndarray:
    """(R, R) uint8 person probability of one image (category 0 of the model is background)."""
    import cv2
    import mediapipe as mp
    rgb = np.ascontiguousarray(np.asarray(_load_rgb(path)))
    res = _SEG.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    bg = res.confidence_masks[0].numpy_view().astype(np.float32)
    m = cv2.resize(1.0 - bg, (_SIZE, _SIZE), interpolation=cv2.INTER_AREA)
    return np.clip(np.round(m * 255), 0, 255).astype(np.uint8)


def _load_rgb(path: str):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB").copy()


def _work(paths: list[str]) -> list[np.ndarray | None]:
    out = []
    for p in paths:
        try:
            out.append(person_mask(p))
        except Exception:  # unreadable image: no mask, so it is never composited
            out.append(None)
    return out


def image_paths(cfg, synthetic_csvs: list[str]) -> list[str]:
    """Every image M2 can train on: real crops, plus accepted edits and their source crops."""
    root = cfg.path("crops")
    fr = pd.read_csv(root / "frames.csv", dtype=str)
    paths = [str(root / p) for p in fr.real_path.fillna("") if p]
    for csv in synthetic_csvs:
        syn = pd.read_csv(csv, dtype=str)
        syn = syn[syn.accepted.str.lower() == "true"]
        paths += [str(Path(csv).parent / p) for p in syn.image_path]
        if "gen_path" in syn.columns:
            paths += [str(root / p) for p in syn.gen_path.dropna()]
    return list(dict.fromkeys(paths))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--synthetic-images", nargs="*", default=[],
                    help="synthetic_frames.csv files whose accepted edits (and source crops) need masks")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--limit", type=int, help="first N images only (smoke test)")
    ap.add_argument("--set", nargs="*", action="extend")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, parse_overrides(a.set))
    model = cfg.path("mediapipe_models") / MODEL_NAME
    if not model.exists():
        raise SystemExit(f"{model} missing: curl -fL -o {model} {MODEL_URL}")
    out = cfg.path("masks")
    out.mkdir(parents=True, exist_ok=True)
    paths = image_paths(cfg, a.synthetic_images)[: a.limit]
    workers = a.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    chunks = [paths[i:i + 200] for i in range(0, len(paths), 200)]
    print(f"{len(paths)} images, {workers} workers", flush=True)
    t0 = time.time()
    masks = np.zeros((len(paths), a.size, a.size), np.uint8)
    ok = np.zeros(len(paths), bool)
    i = 0
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(model), a.size)) as ex:
        for res in ex.map(_work, chunks):
            for m in res:
                if m is not None:
                    masks[i], ok[i] = m, True
                i += 1
            print(f"  {i}/{len(paths)} ({time.time() - t0:.0f} s)", flush=True)
    cov = masks.reshape(len(paths), -1).mean(1) / 255
    cov[~ok] = np.nan
    tmp = out / "masks.tmp.npy"
    np.save(tmp, masks)
    os.replace(tmp, out / "masks.npy")
    pd.DataFrame({"path": paths, "coverage": cov.round(4), "row": np.arange(len(paths))}).to_csv(
        out / "index.csv", index=False)
    c = cov[ok]
    print(f"wrote {ok.sum()} masks ({(~ok).sum()} unreadable) to {out}; coverage "
          f"p5/p50/p95 = {np.percentile(c, 5):.2f}/{np.median(c):.2f}/{np.percentile(c, 95):.2f}, "
          f"<0.05: {(c < 0.05).sum()}, >0.97: {(c > 0.97).sum()}")


if __name__ == "__main__":
    main()
