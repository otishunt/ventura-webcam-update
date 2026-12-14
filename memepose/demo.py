"""Live demo: webcam -> MediaPipe -> upper-body crop (M2) or landmark window (M1) -> smoother -> meme image.

    python -m memepose.demo --model runs/final/m2_dinov2_s_all_syn_b1b_s0      # a run dir or model.pt
    python -m memepose.demo --model runs/final/m1_all_aug_s0                   # M1 (landmark GRU) works too
    python -m memepose.demo --model a.pt b.pt          # several models: probabilities are averaged
    python -m memepose.demo --model ... --video some.mp4 --log probs.csv     # offline, same code

Every step is the one used to build the training data and score the models:
  - landmarks: memepose.extract.Extractor (VIDEO mode, the same MediaPipe models and settings)
  - crop:      memepose.generate.frames.crop_box + cut (same box, black out-of-frame bands,
               m2 train_size px, BGR -> RGB as the JPEG crops were read)
  - M1:        memepose.features.compute_features over a rolling buffer of landmarks sampled on
               the same 30 Hz clock (the latest landmarks are repeated when the camera is slower),
               so a window always spans ~1 s as in training. Short detection gaps inside the
               window are interpolated as offline; only the newest frames lack a future neighbour.
  - smoother:  memepose.smoothing.Smoother from the config. It was tuned on 30 fps recordings, so
               it is stepped once per 1/30 s of wall-clock time, holding the latest prediction in
               between (exactly what evaluation's hold_forward does). Its timing then does not
               depend on how fast this machine runs.
The model sees the raw camera frame (recordings were saved unmirrored); only the preview is
mirrored, like the recorder's. Nothing is recorded or saved except the optional --log of
probabilities.

Keys: q / Esc quit, d toggle the debug overlay (fps, top classes, crop box), m toggle mirroring,
f toggle fullscreen. --present starts fullscreen with the debug overlay off (for the talk).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import constants as C
from .config import REPO_ROOT, load_config, parse_overrides
from .generate.frames import crop_box, cut
from .landmarks_io import ClipLandmarks
from .smoothing import Smoother

REF_FPS = 30.0  # frame rate of the recordings the smoother was tuned on
# Every recording was made sitting at a laptop: the camera frame ends just below the shoulders
# (median 0.24 shoulder-widths, 90% within 0.67, over 11,786 training frames), so the models never
# saw a torso or hanging arms. A standing person shows both, and their crop grows to the hips.
SEATED_CUT = 0.67  # default --seated-cut: shoulder-widths below the shoulder line
MAX_GAP = 5     # compute_features' default gap interpolation, kept as slack in the M1 buffer


class WindowModel:
    """M1 (memepose.models.temporal.TemporalModel) behind a one-window interface."""

    def __init__(self, tm, classes: list[str]):
        self.tm, self.classes, self.length = tm, list(classes), int(tm.length)
        self.device = tm.device

    def predict_window(self, F: np.ndarray) -> np.ndarray:
        """(length, D) features ending at the current frame -> (C,) probabilities."""
        import torch
        self.tm.net.eval()
        x = torch.from_numpy(self.tm.std(F[None]).astype(np.float32)).to(self.device)
        with torch.no_grad():
            return torch.softmax(self.tm.net(x), -1)[0].cpu().numpy()


def load_any_model(path: Path, cfg):
    """model.pt of M2 (FrameModel) or M1 (TemporalModel, wrapped in WindowModel)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "m1" in ck:
        from .models.temporal import TemporalModel
        return WindowModel(TemporalModel.load(path, cfg), ck["classes"])
    from .models.frame import FrameModel
    return FrameModel.load(path, cfg)


def describe(m) -> str:
    if isinstance(m, WindowModel):
        return f"M1 {m.tm.m1['arch']} ({m.length}-frame window)"
    return f"M2 {m.m2['backbone']}"


class LivePipeline:
    """One camera frame in, (probabilities, shown class, crop box) out. No I/O, so it is testable
    with stub landmarkers and a stub model."""

    def __init__(self, extractor, models: list, smoother: Smoother, n_classes: int, no_meme: int,
                 crop_size: int, tta_flip: bool = False, ref_fps: float = REF_FPS,
                 seated_cut: float | None = None):
        self.ex, self.models, self.smoother = extractor, models, smoother
        self.n_classes, self.no_meme, self.crop_size = n_classes, no_meme, crop_size
        self.tta_flip, self.ref_fps = tta_flip, ref_fps
        self.seated_cut = seated_cut
        self.last_t: float | None = None
        self.last_ts_ms = -1
        self.frame_models = [m for m in models if hasattr(m, "predict_image")]
        self.window_models = [m for m in models if hasattr(m, "predict_window")]
        self.buf_len = max([m.length for m in self.window_models], default=0) + MAX_GAP
        self.buf: ClipLandmarks | None = None  # M1: landmarks on the 30 Hz clock, newest last

    def push_landmarks(self, row: ClipLandmarks, n: int) -> None:
        """Append the newest landmarks n times (n clock ticks passed); the first frame fills the
        buffer, as offline windows at a clip's start repeat its first frame."""
        if self.buf is None:
            self.buf = ClipLandmarks.empty(self.buf_len, row.width, row.height, self.ref_fps)
            n = self.buf_len
        n = min(n, self.buf_len)
        for f in ("t_ms", "face", "blend", "face_mat", "pose", "hands", "hand_score"):
            a = getattr(self.buf, f)
            a[:-n] = a[n:].copy()
            a[-n:] = getattr(row, f)[0]

    def predict(self, rgb: np.ndarray | None) -> np.ndarray:
        ps = []
        if self.frame_models:
            ps += [m.predict_image(rgb) for m in self.frame_models]
            if self.tta_flip:  # every meme counts mirrored too
                flipped = np.ascontiguousarray(rgb[:, ::-1])
                ps += [m.predict_image(flipped) for m in self.frame_models]
        if self.window_models:
            from .features import compute_features, flip_features
            F = compute_features(self.buf, max_gap=MAX_GAP)
            for m in self.window_models:
                w = F[-m.length:]
                ps.append(m.predict_window(w))
                if self.tta_flip:
                    ps.append(m.predict_window(flip_features(w)))
        return np.mean(ps, 0)

    def seated_view(self, bgr: np.ndarray, lm: ClipLandmarks) -> tuple[np.ndarray, float | None]:
        """Show the models a standing person the way a seated laptop recording would: everything
        more than seated_cut shoulder-widths below the shoulders is out of frame (black), and pose
        joints and hands there count as not visible. A no-op when the frame already ends above
        that line, as it did in 90% of training frames."""
        if not self.seated_cut:
            return bgr, None
        p = lm.pose[0]
        if np.isnan(p[0, 0]) or p[C.L_SHOULDER, 3] < .3 or p[C.R_SHOULDER, 3] < .3:
            return bgr, None
        H, W = bgr.shape[:2]
        sh_y = (p[C.L_SHOULDER, 1] + p[C.R_SHOULDER, 1]) / 2 * H
        sw = float(np.linalg.norm((p[C.L_SHOULDER, :2] - p[C.R_SHOULDER, :2]) * [W, H]))
        y_cut = sh_y + self.seated_cut * sw
        if y_cut >= H:
            return bgr, None
        low = p[:, 1] * H > y_cut
        low[[C.L_SHOULDER, C.R_SHOULDER]] = False
        p[low, 3] = 0.0  # crop_box and M1's visibility features then treat them as out of frame
        for s in (0, 1):
            h = lm.hands[0, s]
            if not np.isnan(h[0, 0]) and np.median(h[:, 1]) * H > y_cut:
                lm.hands[0, s] = np.nan
                lm.hand_score[0, s] = np.nan
        out = bgr.copy()
        out[int(round(y_cut)):] = 0
        return out, float(y_cut)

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
        bgr, y_cut = self.seated_view(bgr, lm)
        n_ticks = self.smoother_steps(t_ms)
        if self.window_models:
            self.push_landmarks(lm, n_ticks)
        box = crop_box(lm, 0)
        if box is None:  # nobody in view
            p = np.zeros(self.n_classes, np.float32)
            p[self.no_meme] = 1.0
        else:
            crop = (cv2.cvtColor(cut(bgr, box, self.crop_size), cv2.COLOR_BGR2RGB)
                    if self.frame_models else None)
            p = self.predict(crop)
        shown = self.no_meme
        for _ in range(n_ticks):
            shown = self.smoother.step(p)
        cand, frac = self.smoother.progress()
        return {"probs": p, "shown": shown, "box": box, "cand": cand, "frac": frac, "y_cut": y_cut}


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
    if debug and out.get("y_cut") is not None:
        yc = int(out["y_cut"])
        cv2.line(view, (0, yc), (W, yc), (255, 0, 255), 2)
        cv2.putText(view, "seated cut", (8, yc - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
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


def _text(img, s, org, scale, color, thick=2):
    import cv2
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _centered(img, s, y, scale, color, thick=2):
    import cv2
    (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    _text(img, s, (max(8, (img.shape[1] - tw) // 2), y), scale, color, thick)


def compose_side(frame: np.ndarray, out: dict, classes: list[str], memes: dict, no_meme: int,
                 mirror: bool, debug: bool, fps: float) -> np.ndarray:
    """Camera on the left, a meme panel on the right: the meme appears there when it fires,
    and while a pose is building the panel shows which meme and how close it is."""
    import cv2
    H, W = frame.shape[:2]
    out_cam = dict(out, shown=no_meme)  # the camera half never gets replaced
    cam = compose(frame, out_cam, classes, memes, no_meme, mirror, debug, fps)
    PW = W // 2
    panel = np.full((H, PW, 3), 24, np.uint8)
    shown = out["shown"]
    if shown != no_meme:
        name, img = memes[classes[shown]]
        if img is not None:
            panel = fit_into(img, PW, H - 90)
            panel = np.vstack([panel, np.zeros((90, PW, 3), np.uint8)])
        _centered(panel, name, H - 32, 1.2, (255, 255, 255), 3)
        cv2.rectangle(panel, (0, 0), (PW - 1, H - 1), (0, 220, 0), 8)
    else:
        _centered(panel, "strike a meme pose", H // 2 - 60, 1.1, (200, 200, 200), 2)
        cand, frac = out.get("cand", no_meme), out.get("frac", 0.0)
        if cand != no_meme:
            _centered(panel, memes[classes[cand]][0], H // 2 + 10, 1.1, (0, 220, 255), 2)
            x0, x1, y = 40, PW - 40, H // 2 + 40
            cv2.rectangle(panel, (x0, y), (x1, y + 22), (90, 90, 90), 2)
            cv2.rectangle(panel, (x0, y), (x0 + int((x1 - x0) * frac), y + 22), (0, 220, 255), -1)
    return np.hstack([cam, panel])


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
    ap.add_argument("--present", action="store_true", help="start fullscreen with the debug overlay off")
    ap.add_argument("--seated-cut", type=float, default=SEATED_CUT,
                    help="for standing people: hide everything this many shoulder-widths below the "
                         "shoulders, as a seated laptop recording would (0 = off)")
    ap.add_argument("--layout", choices=["side", "replace"], default="side",
                    help="side: meme panel next to the camera (default); replace: meme fills the "
                         "screen with the camera in a corner")
    ap.add_argument("--set", nargs="*", action="extend")
    a = ap.parse_args(argv)

    import cv2

    from .extract import Extractor

    cfg = load_config(a.config, parse_overrides(a.set))
    classes, nm = cfg.class_names, cfg.no_meme_idx
    models = [load_any_model(p, cfg) for p in resolve_model_paths(a.model)]
    for m in models:
        if list(m.classes) != list(classes):
            raise SystemExit(f"model classes {m.classes} differ from the config's {classes}")
    print(f"{len(models)} model(s) on {models[0].device}: "
          + ", ".join(sorted(set(describe(m) for m in models))), flush=True)
    from .generate.frames import load_gen_config
    crop_size = int(load_gen_config()["frames"]["train_size"])
    ex_cfg = cfg["extraction"]
    extractor = Extractor(cfg.path("mediapipe_models"), pose_model=ex_cfg["pose_model"],
                          num_hands=ex_cfg["num_hands"], min_det=ex_cfg["min_detection_confidence"],
                          min_track=ex_cfg["min_tracking_confidence"], mode="video")
    pipe = LivePipeline(extractor, models, Smoother.from_config(cfg), len(classes), nm, crop_size,
                        tta_flip=a.tta_flip, seated_cut=a.seated_cut or None)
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
    if a.log and Path(a.log).exists():  # never overwrite an earlier run: add the time instead
        lp = Path(a.log)
        a.log = str(lp.with_name(f"{lp.stem}-{time.strftime('%H%M%S')}{lp.suffix}"))
        print(f"{lp} exists, logging to {a.log}", flush=True)
    log_f = open(a.log, "w") if a.log else None
    if log_f:
        log_f.write("frame,t_ms," + ",".join(classes) + ",shown,box_cx,box_cy,box_side,y_cut\n")
    win = "memepose demo"
    mirror, debug, full = True, not a.present, a.present
    if not a.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        if full:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    misses = 0
    t0, i, fps, t_prev = time.monotonic(), 0, 0.0, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if a.video or misses >= 50:  # end of file, or the camera is really gone
                    break
                misses += 1  # a webcam can drop a frame or two: wait instead of quitting
                time.sleep(0.02)
                continue
            misses = 0
            t_ms = i * 1000.0 / vid_fps if a.video else (time.monotonic() - t0) * 1000.0
            out = pipe.step(frame, t_ms)
            now = time.monotonic()
            if t_prev is not None:
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1 / max(now - t_prev, 1e-6)
            t_prev = now
            if log_f:
                log_f.write(f"{i},{t_ms:.1f}," + ",".join(f"{v:.4f}" for v in out["probs"])
                            + f",{classes[out['shown']]},"
                            + (",".join(f"{v:.0f}" for v in out["box"]) if out["box"] else ",,")
                            + f",{'' if out['y_cut'] is None else round(out['y_cut'])}\n")
            if not a.no_window:
                draw = compose_side if a.layout == "side" else compose
                cv2.imshow(win, draw(frame, out, classes, memes, nm, mirror, debug, fps))
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("d"):
                    debug = not debug
                if k == ord("m"):
                    mirror = not mirror
                if k == ord("f"):
                    full = not full
                    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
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
