"""Background pool for M2's compositing augmentation: indoor scenes from Places365 (public
research dataset; no people from this project), packed into one uint8 array.

    python -m memepose.generate.backgrounds --places /work/hdd/bjeg/meme-pose/places365 \
        --out /work/hdd/bjeg/meme-pose/work/backgrounds/places_indoor.npy --n 6000

Needs, under --places: val_256/ (from val_256.tar), places365_val.txt and
categories_places365.txt (from filelist_places365-standard.tar) and IO_places365.txt
(github.com/CSAILVision/places365; 1 = indoor, 2 = outdoor). Webcam users sit indoors, so
only indoor categories are kept (--all-scenes keeps outdoor ones too).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def indoor_files(root: Path, all_scenes: bool = False) -> list[Path]:
    io = {}
    for line in (root / "IO_places365.txt").read_text().split("\n"):
        parts = line.split()
        if len(parts) == 2:
            io[parts[0]] = int(parts[1])
    idx = {}
    for line in (root / "categories_places365.txt").read_text().split("\n"):
        parts = line.split()
        if len(parts) == 2:
            idx[int(parts[1])] = parts[0]
    files = []
    for line in (root / "places365_val.txt").read_text().split("\n"):
        parts = line.split()
        if len(parts) == 2 and (all_scenes or io.get(idx[int(parts[1])]) == 1):
            files.append(root / "val_256" / parts[0])
    return files


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--places", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--all-scenes", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    files = indoor_files(Path(a.places), a.all_scenes)
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(len(files), min(a.n, len(files)), replace=False)
    arr = np.zeros((len(pick), a.size, a.size, 3), np.uint8)
    for j, i in enumerate(pick):
        with Image.open(files[i]) as im:
            arr[j] = np.asarray(im.convert("RGB").resize((a.size, a.size), Image.BILINEAR))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    print(f"{len(files)} candidate scenes, wrote {len(arr)} backgrounds ({arr.nbytes / 1e9:.1f} GB) to {out}")


if __name__ == "__main__":
    main()
