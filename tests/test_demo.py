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


class MovingExtractor(StubExtractor):
    """Like StubExtractor, but the person drifts sideways a little every frame."""
    def process(self, rgb, t_ms, out, i):
        super().process(rgb, t_ms, out, i)
        if self.present:
            dx = 0.002 * len(self.stamps)
            out.face[i, :, 0] += dx
            out.pose[i, :, 0] += dx


class StubWindowModel:
    length = 30

    def __init__(self):
        self.seen = []

    def predict_window(self, F):
        self.seen.append(F.copy())
        p = np.full(N_CLASSES, 0.02, np.float32)
        p[1] = 1 - 0.02 * (N_CLASSES - 1)
        return p


def test_m1_window_matches_offline_features():
    # At 30 fps, the live window at frame t must equal the offline causal window at frame t.
    from memepose.data import sliding_windows
    from memepose.demo import LivePipeline
    from memepose.features import compute_features
    from memepose.landmarks_io import ClipLandmarks
    sm = Smoother(no_meme=NO_MEME, on_threshold=0.8, off_threshold=0.6, on_frames=6, off_frames=3)
    ex, wm = MovingExtractor(), StubWindowModel()
    pipe = LivePipeline(ex, [wm], sm, N_CLASSES, NO_MEME, crop_size=64)
    frame = np.zeros((240, 320, 3), np.uint8)
    T = 45
    outs = [pipe.step(frame, t * 1000 / 30) for t in range(T)]
    assert outs[-1]["shown"] == 1
    ex2 = MovingExtractor()  # replay the same rows into one offline clip
    clip = ClipLandmarks.empty(T, 320, 240, 30.0)
    for t in range(T):
        ex2.process(None, t, clip, t)
    W = sliding_windows(compute_features(clip), 30)
    for t in (0, 10, 29, 44):
        assert wm.seen[t].shape == W[t].shape
        np.testing.assert_allclose(wm.seen[t], W[t], atol=1e-5)


def test_m1_buffer_repeats_landmarks_when_camera_is_slow():
    from memepose.demo import LivePipeline
    sm = Smoother(no_meme=NO_MEME, on_threshold=0.8, off_threshold=0.6, on_frames=6, off_frames=3)
    ex, wm = MovingExtractor(), StubWindowModel()
    pipe = LivePipeline(ex, [wm], sm, N_CLASSES, NO_MEME, crop_size=64)
    frame = np.zeros((240, 320, 3), np.uint8)
    pipe.step(frame, 0)
    pipe.step(frame, 100)  # 10 fps: 3 ticks, so the newest landmarks fill the last 3 rows
    x = pipe.buf.pose[:, C.L_SHOULDER, 0]
    assert np.all(x[-3:] == x[-1]) and x[-4] != x[-1]


def test_side_layout_shows_meme_panel_and_progress():
    from memepose.demo import compose_side
    classes = ["a", "b", "c", "no_meme"]
    memes = {"a": ("A", np.full((50, 50, 3), 200, np.uint8)), "b": ("B", None),
             "c": ("C", None), "no_meme": ("no meme", None)}
    frame = np.zeros((240, 320, 3), np.uint8)
    p = np.array([0.9, 0.05, 0.03, 0.02], np.float32)
    base = {"probs": p, "box": None}
    idle = compose_side(frame, dict(base, shown=NO_MEME, cand=0, frac=0.5), classes, memes,
                        NO_MEME, True, False, 30.0)
    fired = compose_side(frame, dict(base, shown=0, cand=NO_MEME, frac=0.0), classes, memes,
                         NO_MEME, True, False, 30.0)
    assert idle.shape == fired.shape == (240, 320 + 160, 3)
    assert np.array_equal(idle[:, :320], frame) and np.array_equal(fired[:, :320], frame)
    assert (fired[:, 320:] == 200).sum() > (idle[:, 320:] == 200).sum()  # the meme image is in the panel


def test_smoother_progress_counts_toward_trigger():
    sm = Smoother(no_meme=NO_MEME, on_threshold=0.8, off_threshold=0.6, on_frames=4, off_frames=3)
    p = np.array([0.9, 0.05, 0.03, 0.02], np.float32)
    sm.step(p)
    sm.step(p)
    assert sm.progress() == (0, 0.5)
    sm.step(p)
    sm.step(p)
    assert sm.shown == 0 and sm.progress() == (NO_MEME, 0.0)


class PersonExtractor:
    """Face + shoulders at shoulder_y; hanging wrists 0.35 of the frame lower (visible)."""
    def __init__(self, shoulder_y):
        self.sy, self.stamps = shoulder_y, []

    def process(self, rgb, t_ms, out, i):
        self.stamps.append(t_ms)
        sy = self.sy
        out.face[i] = (0.5, sy - 0.15, 0.0)
        out.face[i, C.FACE_EYE_OUTER_L, :2] = (0.47, sy - 0.17)
        out.face[i, C.FACE_EYE_OUTER_R, :2] = (0.53, sy - 0.17)
        out.pose[i] = (0.5, sy, 0.0, 0.1)
        out.pose[i, C.L_SHOULDER] = (0.42, sy, 0.0, 0.9)
        out.pose[i, C.R_SHOULDER] = (0.58, sy, 0.0, 0.9)
        out.pose[i, C.L_WRIST] = (0.40, sy + 0.35, 0.0, 0.9)
        out.pose[i, C.R_WRIST] = (0.60, sy + 0.35, 0.0, 0.9)


def make_person(shoulder_y, cut):
    from memepose.demo import LivePipeline
    sm = Smoother(no_meme=NO_MEME, on_threshold=0.8, off_threshold=0.6, on_frames=6, off_frames=3)
    ex, m = PersonExtractor(shoulder_y), StubModel()
    return LivePipeline(ex, [m], sm, N_CLASSES, NO_MEME, crop_size=64, seated_cut=cut), m


def test_seated_cut_hides_hanging_arms_of_a_standing_person():
    frame = np.full((480, 640, 3), 255, np.uint8)
    off, m_off = make_person(0.35, None)
    on, m_on = make_person(0.35, 0.67)
    a, b = off.step(frame, 0), on.step(frame, 0)
    assert b["y_cut"] is not None and a["y_cut"] is None
    assert b["box"][2] < a["box"][2]  # the crop no longer stretches down to the hips
    assert (m_on.seen[0][-1] == 0).all() and (m_off.seen[0][-1] == 255).all()  # below the cut is black


def test_seated_cut_is_a_no_op_for_a_seated_person():
    frame = np.full((480, 640, 3), 255, np.uint8)
    off, m_off = make_person(0.9, None)
    on, m_on = make_person(0.9, 0.67)
    a, b = off.step(frame, 0), on.step(frame, 0)
    assert b["y_cut"] is None and a["box"] == b["box"]
    assert np.array_equal(m_off.seen[0], m_on.seen[0])
