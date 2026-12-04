"""Live demo core (memepose.demo.LivePipeline) with stub landmarkers and a stub model."""
import numpy as np
import pytest

from memepose import constants as C
from memepose.smoothing import Smoother

cv2 = pytest.importorskip("cv2")

N_CLASSES, NO_MEME = 4, 3


class StubExtractor:
    """Writes a person (face + shoulders) into the row when `present`, nothing otherwise."""
    def __init__(self):
        self.present, self.stamps = True, []

    def process(self, rgb, t_ms, out, i):
        self.stamps.append(t_ms)
        if not self.present:
            return
        out.face[i] = 0.5
        out.face[i, C.FACE_EYE_OUTER_L, :2] = (0.45, 0.4)
        out.face[i, C.FACE_EYE_OUTER_R, :2] = (0.55, 0.4)
        out.pose[i] = (0.5, 0.6, 0.0, 0.9)
        out.pose[i, C.L_SHOULDER, :2] = (0.35, 0.65)
        out.pose[i, C.R_SHOULDER, :2] = (0.65, 0.65)


class StubModel:
    def __init__(self, k=0):
        self.k, self.seen = k, []

    def predict_image(self, rgb):
        self.seen.append(rgb.copy())
        p = np.full(N_CLASSES, 0.02, np.float32)
        p[self.k] = 1 - 0.02 * (N_CLASSES - 1)
        return p


def make(tta=False, on_frames=6):
    from memepose.demo import LivePipeline
    sm = Smoother(no_meme=NO_MEME, on_threshold=0.8, off_threshold=0.6, on_frames=on_frames, off_frames=3)
    ex, m = StubExtractor(), StubModel()
    return LivePipeline(ex, [m], sm, N_CLASSES, NO_MEME, crop_size=64, tta_flip=tta), ex, m


def test_crop_matches_training_and_is_rgb():
    pipe, ex, m = make()
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[..., 0] = 255  # pure blue in BGR
    out = pipe.step(frame, 0.0)
    assert out["box"] is not None and m.seen[0].shape == (64, 64, 3)
    centre = m.seen[0][32, 32]
    assert centre[2] == 255 and centre[0] == 0  # handed to the model as RGB, like the JPEG crops


def test_smoother_runs_on_wall_clock_not_frame_count():
    # on_frames=6 ticks at 30 fps = 200 ms. At 10 fps the first frame is 1 tick and each later
    # one 3, so the meme shows on the 3rd frame (7 ticks), not the 6th as frame counting would.
    pipe, ex, m = make()
    shown = [pipe.step(np.zeros((240, 320, 3), np.uint8), t)["shown"] for t in (0, 100, 200)]
    assert shown == [NO_MEME, NO_MEME, 0]


def test_nobody_in_view_is_no_meme_and_stamps_increase():
    pipe, ex, m = make(on_frames=1)
    frame = np.zeros((240, 320, 3), np.uint8)
    assert pipe.step(frame, 0)["shown"] == 0
    ex.present = False
    outs = [pipe.step(frame, t) for t in (0, 0, 1000)]  # equal stamps must still increase
    assert outs[-1]["box"] is None and outs[-1]["probs"][NO_MEME] == 1.0 and outs[-1]["shown"] == NO_MEME
    assert np.all(np.diff(ex.stamps) > 0)


def test_tta_flip_scores_the_mirror_image():
    pipe, ex, m = make(tta=True)
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[:, :160] = 200  # left half bright
    pipe.step(frame, 0)
    a, b = m.seen
    assert np.array_equal(a[:, ::-1], b)


def test_meme_images_from_recorder_config(tmp_path):
    from memepose.demo import fit_into, load_meme_images
    d = tmp_path / "config"
    (d / "meme_images").mkdir(parents=True)
    cv2.imwrite(str(d / "meme_images" / "a.jpg"), np.full((40, 80, 3), 128, np.uint8))
    (d / "memes.yaml").write_text("memes:\n  - id: arms_raised\n    name: Up\n    image: a.jpg\n"
                                  "  - id: timeout\n    name: T\n    image: missing.jpg\n")
    memes = load_meme_images(tmp_path, ["arms_raised", "timeout", "no_meme"])
    assert memes["arms_raised"][0] == "Up" and memes["arms_raised"][1].shape == (40, 80, 3)
    assert memes["timeout"] == ("T", None) and memes["no_meme"][1] is None
    assert fit_into(memes["arms_raised"][1], 100, 100).shape == (100, 100, 3)
