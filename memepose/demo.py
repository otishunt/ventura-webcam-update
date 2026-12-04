"""Live demo: webcam -> MediaPipe -> upper-body crop -> M2 -> smoother -> meme image.

    python -m memepose.demo --model runs/final/m2_dinov2_s_all_syn_b1b_s0      # a run dir or model.pt
    python -m memepose.demo --model a.pt b.pt          # several models: probabilities are averaged
    python -m memepose.demo --model ... --video some.mp4 --log probs.csv     # offline, same code

Every step is the one used to build the training data and score the models:
  - landmarks: memepose.extract.Extractor (VIDEO mode, the same MediaPipe models and settings)
  - crop:      memepose.generate.frames.crop_box + cut (same box, black out-of-frame bands,
               m2 train_size px, BGR -> RGB as the JPEG crops were read)
  - smoother:  memepose.smoothing.Smoother from the config. It was tuned on 30 fps recordings, so
               it is stepped once per 1/30 s of wall-clock time, holding the latest prediction in
               between (exactly what evaluation's hold_forward does). Its timing then does not
               depend on how fast this machine runs.
The model sees the raw camera frame (recordings were saved unmirrored); only the preview is
mirrored, like the recorder's. Nothing is recorded or saved except the optional --log of
probabilities.

Keys: q / Esc quit, d toggle the debug overlay (fps, top classes, crop box), m toggle mirroring.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, load_config, parse_overrides
from .generate.frames import crop_box, cut
from .landmarks_io import ClipLandmarks
from .smoothing import Smoother

REF_FPS = 30.0  # frame rate of the recordings the smoother was tuned on


class LivePipeline:
    """One camera frame in, (probabilities, shown class, crop box) out. No I/O, so it is testable
    with stub landmarkers and a stub model."""

    def __init__(self, extractor, models: list, smoother: Smoother, n_classes: int, no_meme: int,
                 crop_size: int, tta_flip: bool = False, ref_fps: float = REF_FPS):
        self.ex, self.models, self.smoother = extractor, models, smoother
        self.n_classes, self.no_meme, self.crop_size = n_classes, no_meme, crop_size
        self.tta_flip, self.ref_fps = tta_flip, ref_fps
        self.last_t: float | None = None
        self.last_ts_ms = -1

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        ps = [m.predict_image(rgb) for m in self.models]
        if self.tta_flip:  # every meme counts mirrored too
            flipped = np.ascontiguousarray(rgb[:, ::-1])
            ps += [m.predict_image(flipped) for m in self.models]
        return np.mean(ps, 0)

    def smoother_steps(self, t_ms: float) -> int:
        """How many 1/ref_fps ticks have passed since the previous frame (at least 1)."""
        if self.last_t is None:
            n = 1
        else:
            n = int(round((t_ms - self.last_t) * self.ref_fps / 1000.0))
            n = min(max(n, 1), int(self.ref_fps))  # a stall of >1 s counts as 1 s
        self.last_t = t_ms
        return n

    def step(self, bgr: np.ndarray, t_ms: float) -> dict:
        import cv2
        H, W = bgr.shape[:2]
        lm = ClipLandmarks.empty(1, W, H, self.ref_fps)  # fresh row: nothing carries over
        ts = max(int(t_ms), self.last_ts_ms + 1)  # MediaPipe VIDEO mode needs increasing stamps
        self.last_ts_ms = ts
        self.ex.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), ts, lm, 0)
        box = crop_box(lm, 0)
        if box is None:  # nobody in view
            p = np.zeros(self.n_classes, np.float32)
            p[self.no_meme] = 1.0
        else:
            crop = cv2.cvtColor(cut(bgr, box, self.crop_size), cv2.COLOR_BGR2RGB)
            p = self.predict(crop)
        shown = self.no_meme
        for _ in range(self.smoother_steps(t_ms)):
            shown = self.smoother.step(p)
        return {"probs": p, "shown": shown, "box": box}


# ---------------------------------------------------------------------- display
def load_meme_images(recorder_root: Path, classes: list[str]) -> dict[str, tuple[str, object]]:
    """class id -> (display name, BGR image or None) from the recorder's memes.yaml."""
    import cv2
    import yaml
    cfg_dir = recorder_root / "config"
    out = {c: (c.replace("_", " "), None) for c in classes}
    path = cfg_dir / "memes.yaml"
    if not path.exists():
        return out
    data = yaml.safe_load(path.read_text())
    items = data.get("memes", data) if isinstance(data, dict) else data
    for m in items or []:
        if not isinstance(m, dict) or m.get("id") not in out:
            continue
        img = None
        if m.get("image") and (cfg_dir / "meme_images" / m["image"]).exists():
            img = cv2.imread(str(cfg_dir / "meme_images" / m["image"]))
        out[m["id"]] = (m.get("name") or m["id"], img)
    return out


def fit_into(img: np.ndarray, W: int, H: int) -> np.ndarray:
    """Letterbox img into a black W x H canvas."""
    import cv2
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    r = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H, W, 3), np.uint8)
    y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    return canvas


def compose(frame: np.ndarray, out: dict, classes: list[str], memes: dict, no_meme: int,
            mirror: bool, debug: bool, fps: float) -> np.ndarray:
    import cv2
    H, W = frame.shape[:2]
    view = frame[:, ::-1].copy() if mirror else frame.copy()
    if debug and out["box"] is not None:
        cx, cy, side = out["box"]
        if mirror:
            cx = W - cx
        h = side / 2
        cv2.rectangle(view, (int(cx - h), int(cy - h)), (int(cx + h), int(cy + h)), (0, 200, 255), 2)
    shown = out["shown"]
    if shown != no_meme:
        name, img = memes[classes[shown]]
        if img is not None:
            screen = fit_into(img, W, H)
        else:
            screen = np.zeros_like(view)
            cv2.putText(screen, name, (40, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
        pip = cv2.resize(view, (W // 4, H // 4))  # keep the person visible so they can hold the pose
        screen[H - pip.shape[0] - 16:H - 16, W - pip.shape[1] - 16:W - 16] = pip
        cv2.putText(screen, name, (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
        cv2.putText(screen, name, (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
        view = screen
    if debug:
        p = out["probs"]
        lines = [f"{fps:4.1f} fps"] + [f"{classes[k]:<16} {p[k]:.2f}" for k in np.argsort(-p)[:4]]
        for i, t in enumerate(lines):
            y = H - 20 - 28 * (len(lines) - 1 - i) if shown != no_meme else 30 + 28 * i
            cv2.putText(view, t, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(view, t, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    return view


# ---------------------------------------------------------------------- main
def resolve_model_paths(specs: list[str]) -> list[Path]:
    """Accept model.pt files or run directories (uses <run>/fold0/model.pt, the --split all model)."""
    paths = []
    for s in specs:
        p = Path(s)
        if p.is_dir():
            p = p / "fold0" / "model.pt"
        if not p.exists():
            raise SystemExit(f"model not found: {p}")
        paths.append(p)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "mac.yaml"))
    ap.add_argument("--model", nargs="+", required=True, help="model.pt file(s) or run dir(s)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="run on a video file instead of the webcam (offline check)")
    ap.add_argument("--tta-flip", action="store_true", help="also score the mirrored crop and average")
    ap.add_argument("--log", help="CSV of per-frame probabilities and the shown class")
    ap.add_argument("--no-window", action="store_true", help="no display (with --video and --log)")
    ap.add_argument("--set", nargs="*", action="extend")
    a = ap.parse_args(argv)

    import cv2

    from .extract import Extractor
    from .models.frame import FrameModel

    cfg = load_config(a.config, parse_overrides(a.set))
    classes, nm = cfg.class_names, cfg.no_meme_idx
    models = [FrameModel.load(p, cfg) for p in resolve_model_paths(a.model)]
    for m in models:
        if list(m.classes) != list(classes):
            raise SystemExit(f"model classes {m.classes} differ from the config's {classes}")
    print(f"{len(models)} model(s) on {models[0].device}, backbone {models[0].m2['backbone']}", flush=True)
    from .generate.frames import load_gen_config
    crop_size = int(load_gen_config()["frames"]["train_size"])
    ex_cfg = cfg["extraction"]
    extractor = Extractor(cfg.path("mediapipe_models"), pose_model=ex_cfg["pose_model"],
                          num_hands=ex_cfg["num_hands"], min_det=ex_cfg["min_detection_confidence"],
                          min_track=ex_cfg["min_tracking_confidence"], mode="video")
    pipe = LivePipeline(extractor, models, Smoother.from_config(cfg), len(classes), nm, crop_size,
                        tta_flip=a.tta_flip)
    memes = load_meme_images(cfg.path("recorder_root"), classes)

    if a.video:
        cap = cv2.VideoCapture(a.video)
        vid_fps = cap.get(cv2.CAP_PROP_FPS) or REF_FPS
    else:
        cap = cv2.VideoCapture(a.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # the recorder asked for 1280x720 @ 30
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit("cannot open the camera (macOS: allow camera access for this terminal "
                         "in System Settings > Privacy & Security > Camera)" if not a.video else
                         f"cannot open {a.video}")
    log_f = open(a.log, "w") if a.log else None
    if log_f:
        log_f.write("frame,t_ms," + ",".join(classes) + ",shown\n")
    win = "memepose demo"
    mirror, debug = True, True
    t0, i, fps, t_prev = time.monotonic(), 0, 0.0, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = i * 1000.0 / vid_fps if a.video else (time.monotonic() - t0) * 1000.0
            out = pipe.step(frame, t_ms)
            now = time.monotonic()
            if t_prev is not None:
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1 / max(now - t_prev, 1e-6)
            t_prev = now
            if log_f:
                log_f.write(f"{i},{t_ms:.1f}," + ",".join(f"{v:.4f}" for v in out["probs"])
                            + f",{classes[out['shown']]}\n")
            if not a.no_window:
                cv2.imshow(win, compose(frame, out, classes, memes, nm, mirror, debug, fps))
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("d"):
                    debug = not debug
                if k == ord("m"):
                    mirror = not mirror
            i += 1
    finally:
        cap.release()
        extractor.close()
        if log_f:
            log_f.close()
        cv2.destroyAllWindows()
    print(f"{i} frames, {fps:.1f} fps at the end", flush=True)


if __name__ == "__main__":
    sys.exit(main())
