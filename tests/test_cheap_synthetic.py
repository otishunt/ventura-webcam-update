"""Background swap (M2) and near-miss windows (M1): the two cheap, label-preserving
alternatives to image editing."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _compositor(S=32, R=16):
    from memepose.models.frame import Compositor
    masks = np.zeros((2, R, R), np.uint8)
    masks[0, :, : R // 2] = 255            # person fills the left half
    bgs = np.full((3, S, S, 3), 200, np.uint8)
    return Compositor(masks, {"a": 0}, bgs)


def test_compositor_keeps_person_and_black_bands():
    comp = _compositor()
    x = torch.full((1, 3, 32, 32), 0.5)
    x[..., -4:, :] = 0.0                    # out-of-frame band at the bottom
    out = comp.apply(x.clone(), np.array([0]), torch.Generator().manual_seed(0),
                     {"bg_blur_p": 0.0, "bg_brightness": (1.0, 1.0)})
    assert torch.allclose(out[..., :20, :12], x[..., :20, :12], atol=1e-4)      # person kept
    assert torch.allclose(out[..., :20, 22:], torch.full_like(out[..., :20, 22:], 200 / 255), atol=1e-3)
    assert torch.all(out[..., -4:, :] == 0)                                     # band stays black


def test_augment_unchanged_when_bg_off():
    from memepose.models.frame import augment
    comp = _compositor()
    batch = np.random.default_rng(0).integers(0, 255, (4, 32, 32, 3), dtype=np.uint8)
    aug = {"flip_p": 0.5, "scale": (0.8, 1.0), "shift": 0.08, "color": 0.3, "gray_p": 0.05}
    a = augment(batch, "cpu", 32, dict(aug, bg_p=0.0), torch.Generator().manual_seed(1), comp, list("abcd"))
    b = augment(batch, "cpu", 32, aug, torch.Generator().manual_seed(1))
    assert torch.equal(a, b)
    c = augment(batch, "cpu", 32, dict(aug, bg_p=1.0), torch.Generator().manual_seed(1), comp, list("abcd"))
    assert c.shape == a.shape and torch.isfinite(c).all()


def test_nearmiss_windows_are_partial_and_no_meme():
    from memepose.data import Standardizer, WindowDataset
    T, D, nm = 40, 3, 5
    f = np.zeros((T, D), np.float32)
    f[20:] = 10.0                                   # the meme pose from frame 20
    lab = np.full(T, nm, np.int8)
    lab[20:] = 2
    std = Standardizer(np.zeros(D, np.float32), np.ones(D, np.float32))
    aug = {"flip_p": 0.0, "noise_std": 0.0, "time_scale": (1.0, 1.0), "feature_dropout_p": 0.0,
           "nearmiss_p": 1.0, "nearmiss_alpha": (0.2, 0.3)}
    ds = WindowDataset([f], [lab], [1], 5, std, aug, seed=0, no_meme=nm)
    for i in range(len(ds)):
        x, y = ds[i]
        assert y == nm
        if lab[ds.index[i, 1]] == 2:
            assert x.max() <= 3.0 + 1e-5            # at most 30% of the way to the meme
    off = WindowDataset([f], [lab], [1], 5, std, dict(aug, nearmiss_p=0.0), seed=0, no_meme=nm)
    assert sorted({off[i][1] for i in range(len(off))}) == [2, nm]


def test_indoor_background_list(tmp_path):
    from memepose.generate.backgrounds import indoor_files
    (tmp_path / "IO_places365.txt").write_text("/a/kitchen 1\n/b/beach 2\n")
    (tmp_path / "categories_places365.txt").write_text("/a/kitchen 0\n/b/beach 1\n")
    (tmp_path / "places365_val.txt").write_text("x1.jpg 0\nx2.jpg 1\nx3.jpg 0\n")
    assert [p.name for p in indoor_files(tmp_path)] == ["x1.jpg", "x3.jpg"]
