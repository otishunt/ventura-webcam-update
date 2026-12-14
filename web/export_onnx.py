"""Export an M2 model.pt to ONNX for the browser demo (web/), and check it against PyTorch.

    python web/export_onnx.py runs/final/m2_dinov2_s_all_syn_b1b_bg_s0 web/model/vit_bg_s0.onnx

The graph takes the normalized crop (1, 3, 224, 224) float32, as memepose.models.frame.to_input
makes it, and returns softmax probabilities (1, C). Resizing and normalizing happen in
web/pipeline.js (tested against cv2/torch in tests/test_web_parity.py). Also writes
<out>.json with the class list, so the page cannot get the order wrong.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memepose.config import REPO_ROOT, load_config  # noqa: E402
from memepose.demo import resolve_model_paths  # noqa: E402
from memepose.models.frame import FrameModel  # noqa: E402


class WithSoftmax(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.softmax(self.net(x), -1)


def freeze_pos_encoding(net, size: int) -> None:
    """DINOv2 bicubically resizes its position embeddings to the input's patch grid on every
    call. Traced to ONNX that Resize does not match torch's bicubic (outputs differed by 0.03),
    and the input size is fixed anyway: compute it once in torch and export it as a constant."""
    emb = getattr(getattr(net, "body", None), "embeddings", None)
    if emb is None or not hasattr(emb, "interpolate_pos_encoding"):
        return
    with torch.no_grad():
        n = (size // emb.patch_embeddings.patch_size[0]) ** 2
        dummy = torch.zeros(1, n + 1, emb.position_embeddings.shape[-1])
        pos = emb.interpolate_pos_encoding(dummy, size, size).detach().clone()
    emb.interpolate_pos_encoding = lambda embeddings, height, width: pos


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="model.pt or run dir")
    ap.add_argument("out", help="output .onnx")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args(argv)

    cfg = load_config(REPO_ROOT / "configs" / "mac.yaml")
    m = FrameModel.load(resolve_model_paths([a.model])[0], cfg)
    net = WithSoftmax(m.net.float().cpu().eval())
    size = m.size
    freeze_pos_encoding(m.net, size)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Reference outputs first: after torch.onnx.export the same module object gave outputs
    # 0.03 away from a fresh load (and from the exported graph), so it is no reference then.
    rng = np.random.default_rng(0)
    xs = [rng.standard_normal((1, 3, size, size)).astype(np.float32) for _ in range(8)]
    with torch.no_grad():
        refs = [net(torch.from_numpy(xi)).numpy() for xi in xs]
    torch.onnx.export(net, (torch.from_numpy(xs[0]),), str(out), input_names=["pixels"],
                      output_names=["probs"], opset_version=a.opset, dynamo=False)
    meta = {"classes": list(m.classes), "image_size": size, "backbone": m.m2["backbone"],
            "source": str(a.model)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))

    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    worst = max(float(np.abs(ref - sess.run(None, {"pixels": xi})[0]).max())
                for xi, ref in zip(xs, refs))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), classes {meta['classes']}")
    print(f"max |onnx - torch| over 8 inputs: {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("ONNX output differs from PyTorch")


if __name__ == "__main__":
    main()
