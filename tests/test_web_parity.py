"""The browser demo (web/pipeline.js) against the Python pipeline it ports, on random inputs.

Runs web/parity_cli.mjs under Node; skipped when Node is not installed."""
import base64
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from memepose import constants as C
from memepose.demo import LivePipeline
from memepose.landmarks_io import ClipLandmarks
from memepose.smoothing import Smoother

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
CLI = Path(__file__).resolve().parents[1] / "web" / "parity_cli.mjs"


def run_js(op: str, cases: list) -> list:
    r = subprocess.run([NODE, str(CLI)], input=json.dumps({"op": op, "cases": cases}),
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def random_lm(rng, W, H) -> ClipLandmarks:
    lm = ClipLandmarks.empty(1, W, H, 30.0)
    if rng.random() < 0.85:
        lm.face[0] = rng.uniform(0.2, 0.8, (478, 3))
    if rng.random() < 0.85:
        lm.pose[0, :, :3] = rng.uniform(-0.2, 1.4, (33, 3))  # some joints below/outside the frame
        lm.pose[0, :, 3] = rng.uniform(0, 1, 33)
        lm.pose[0, [C.L_SHOULDER, C.R_SHOULDER], 1] = rng.uniform(0.3, 0.8, 2)
    for s in (0, 1):
        if rng.random() < 0.5:
            lm.hands[0, s] = rng.uniform(0.0, 1.2, (21, 3))
            lm.hand_score[0, s] = 0.9
    return lm


def to_js(lm: ClipLandmarks) -> dict:
    pts = lambda a: [{"x": float(q[0]), "y": float(q[1]), "z": float(q[2])} for q in a]
    face = None if np.isnan(lm.face[0, 0, 0]) else pts(lm.face[0])
    pose = None
    if not np.isnan(lm.pose[0, 0, 0]):
        pose = [dict(q, visibility=float(v)) for q, v in zip(pts(lm.pose[0]), lm.pose[0, :, 3])]
    hands = [None if np.isnan(lm.hands[0, s, 0, 0]) else pts(lm.hands[0, s]) for s in (0, 1)]
    return {"face": face, "pose": pose, "hands": hands}


def test_seated_cut_and_crop_box():
    from memepose.generate.frames import crop_box
    rng = np.random.default_rng(1)
    W, H = 1280, 720
    cases, refs = [], []
    for i in range(300):
        lm = random_lm(rng, W, H)
        cut = [0.0, 0.67, 1.5][i % 3]
        js = to_js(lm)
        _, y_cut = LivePipeline.seated_view(SimpleNamespace(seated_cut=cut or None),
                                            np.zeros((H, W, 3), np.uint8), lm)
        refs.append((y_cut, crop_box(lm, 0), lm))
        cases.append({"lm": js, "W": W, "H": H, "cut": cut})
    got = run_js("box", cases)
    n_cut = 0
    for (y_cut, box, lm), g in zip(refs, got):
        if y_cut is None:
            assert g["yCut"] is None
        else:
            n_cut += 1
            assert g["yCut"] == pytest.approx(y_cut, rel=1e-6)  # Python's landmarks are float32
            assert [v["visibility"] for v in g["lm"]["pose"]] == pytest.approx(list(lm.pose[0, :, 3]))
            assert [h is None for h in g["lm"]["hands"]] == [bool(np.isnan(lm.hands[0, s, 0, 0])) for s in (0, 1)]
        if box is None:
            assert g["box"] is None
        else:
            assert g["box"] == pytest.approx(list(box), rel=1e-6)
    assert n_cut > 20  # the seated-cut branch was exercised


@pytest.mark.parametrize("seed", [0, 1])
def test_cut_matches_cv2_inter_area(seed):
    from memepose.generate.frames import cut
    rng = np.random.default_rng(seed)
    W, H, size = 480, 360, 256
    frame = rng.integers(0, 256, (H, W, 3), np.uint8)
    frame = cv2.GaussianBlur(frame, (0, 0), 2.0)  # camera-like: neighbouring pixels correlate
    rgba = np.dstack([frame, np.full((H, W), 255, np.uint8)])
    cases, refs = [], []
    for i in range(24):
        # sides from below 256 (upscaling) to far beyond the frame; centers near the edges too
        side = float(rng.uniform(60, 900)) if i else 2 * 256.5  # also an exact even half-side
        box = (float(rng.uniform(-50, W + 50)), float(rng.uniform(-50, H + 50)), side)
        y_cut = float(rng.uniform(H * 0.5, H)) if i % 3 == 0 else None
        f = frame.copy()
        if y_cut is not None:
            f[int(round(y_cut)):] = 0
        refs.append(cut(f, box, size))
        cases.append({"rgba": base64.b64encode(rgba.tobytes()).decode(), "W": W, "H": H,
                      "box": list(box), "size": size, "yCut": y_cut})
    n_up = 0
    for c, ref, g in zip(cases, refs, run_js("cut", cases)):
        got = np.frombuffer(base64.b64decode(g), np.uint8).reshape(size, size, 3)
        d = np.abs(got.astype(int) - ref.astype(int))
        if 2 * round(c["box"][2] / 2) >= size:  # downscaling (every real 720p crop): exact but
            assert d.max() <= 1 and (d > 0).mean() < 1e-4, (d > 0).mean()  # float32 .5 ties
        else:  # upscaling: cv2 uses 11-bit fixed-point weights, so +-1 grey level
            n_up += 1
            assert d.max() <= 1 and d.mean() < 0.1, (d.max(), d.mean())
    assert 0 < n_up < len(cases)


def test_to_input_matches_torch():
    from memepose.models.frame import to_input
    rng = np.random.default_rng(2)
    cases, refs = [], []
    for s in (256, 224, 300):
        rgb = rng.integers(0, 256, (s, s, 3), np.uint8)
        refs.append(to_input(rgb[None], "cpu", 224)[0].numpy())
        cases.append({"rgb": base64.b64encode(rgb.tobytes()).decode(), "s": s, "out": 224})
    for ref, g in zip(refs, run_js("input", cases)):
        got = np.frombuffer(base64.b64decode(g), np.float32).reshape(3, 224, 224)
        assert np.abs(got - ref).max() < 1e-4


def test_smoother_and_clock():
    rng = np.random.default_rng(3)
    n_cls, nm = 5, 4
    cases, refs = [], []
    for _ in range(40):
        T = 300
        k = rng.integers(0, n_cls, T)
        k = np.repeat(k[::30], 30)[:T]  # runs of the same class, so memes actually trigger
        probs = rng.dirichlet(np.ones(n_cls) * 0.3, T)
        probs[np.arange(T), k] += rng.uniform(0.5, 4, T)
        probs /= probs.sum(1, keepdims=True)
        opts = dict(on_threshold=0.7, off_threshold=0.5, on_frames=int(rng.integers(1, 12)), off_frames=3)
        s = Smoother(no_meme=nm, **opts)
        shown, prog = [], []
        for p in probs:
            shown.append(s.step(p))
            prog.append(list(s.progress()))
        refs.append((shown, prog))
        cases.append({"noMeme": nm, "probs": probs.tolist(),
                      "opts": {"onThreshold": 0.7, "offThreshold": 0.5,
                               "onFrames": opts["on_frames"], "offFrames": 3}})
    got = run_js("smoother", cases)
    assert sum(len(set(r[0])) > 1 for r in refs) > 20  # memes were shown
    for (shown, prog), g in zip(refs, got):
        assert g["shown"] == shown
        assert np.allclose(g["prog"], prog)

    t = np.cumsum(rng.choice([0, 16.67, 33.3, 50.0, 100.0, 2500.0], 200)).tolist()
    ref = []
    stub = SimpleNamespace(last_t=None, ref_fps=30.0)
    for x in t:
        ref.append(LivePipeline.smoother_steps(stub, x))
    assert run_js("clock", [{"t": t}])[0] == ref
