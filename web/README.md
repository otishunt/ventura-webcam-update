# Browser demo

The live meme-pose demo as a static web page. It runs the background-swap ViT model
(`vit-bg`, seed 0) in the browser, so there's nothing to install and no video leaves the
visitor's device.

```
webcam -> MediaPipe Tasks (JS) -> seated cut + crop box -> 256 px crop (cv2 INTER_AREA)
       -> 224 px input (torch antialiased bilinear) -> DINOv2 ViT-S (ONNX Runtime Web) -> smoother
```

| file | what |
|---|---|
| `index.html`, `style.css`, `app.js` | the page: camera, UI, MediaPipe, ONNX Runtime (both from jsDelivr, pinned) |
| `pipeline.js` | per-frame math ported from Python: `crop_box`, `seated_view`, `cut`, `to_input`, `Smoother`, `smoother_steps` |
| `export_onnx.py` | `model.pt` to ONNX (probabilities out), checked against PyTorch |
| `build.sh` | fills `model/` (git-ignored): `vit.onnx` (83 MB), `vit.json` (classes), the three MediaPipe `.task` files used for training, `memes.json` |
| `parity_cli.mjs` | Node helper for `tests/test_web_parity.py` |

## Build and try it locally

```bash
bash web/build.sh                       # default: runs/final/m2_dinov2_s_all_syn_b1b_bg_s0
cd web && python3 -m http.server 8000   # then open http://localhost:8000
```

`localhost` counts as a secure origin, so the camera works there. Any other host needs HTTPS.

URL options: `?debug` (overlay on), `?autostart`, `?on=0.8&off=0.6` (smoother thresholds,
default 0.7/0.5 as in `scripts/demo.sh vit-bg`), `?delegate=CPU` (MediaPipe on CPU), and
`?models=<url>/` to load `model/` from somewhere else (it must send CORS headers).
Keys: `d` debug overlay, `m` mirror the preview.

## How close it is to the Python demo

- `tests/test_web_parity.py` runs `pipeline.js` under Node against the Python functions on
  random inputs:
  - crop box and seated cut match to float32 precision
  - the 256 px crop matches cv2 exactly when downscaling, which covers every normal 720p
    crop (at most 1 grey level on float .5 ties). Crops under 256 px, from someone far from
    the camera, are within 1 grey level, because cv2 uses fixed-point weights there.
  - the 224 px input matches torch to 1e-4
  - smoother and clock decisions are identical
- The ONNX model matches PyTorch to 1e-6 (checked by `export_onnx.py`). End to end, from a
  frame and its landmarks to probabilities, ONNX Runtime Web matches the Python demo to
  1e-6, both on its WASM backend under Node and on WebGPU in headless Chrome.
- **Differences from `scripts/demo.sh vit-bg`:**
  - one model, not the 3-seed ensemble (a third of the download and compute)
  - MediaPipe runs on the GPU delegate by default, where landmarks can differ slightly from
    the CPU ones used for training (`?delegate=CPU` to compare)
  - the meme reference images aren't shipped (copyright); the page shows names and
    instructions

Speed: about 20 fps with WebGPU (Chrome and Edge, Safari 26). Without WebGPU, the ViT runs
on single-threaded WASM at about 240 ms per frame (about 4 fps). The smoother counts
wall-clock time, so the half-second trigger delay doesn't change.

## Hosting

`web/` plus a built `model/` is a static site of about 105 MB, with no file over 100 MB.

- **Don't commit `model/` to this repository.** It's a data-free code repo by the team's
  rules.
- To host it, copy `web/` (with `model/`) into a separate repo and turn on GitHub Pages,
  or deploy that folder to Netlify, Vercel or Cloudflare Pages.
- Or keep the page on GitHub Pages and put `model/` on a host that sends CORS headers, such
  as a Hugging Face model repo. Then link to `...?models=https://huggingface.co/<user>/<repo>/resolve/main/`.

The weights were trained on the four team members' recordings. Publishing them needs every
member's agreement, which was given on 2026-12-08.

## Smoke test without a person on camera

Start Chrome headless with `--use-fake-device-for-media-stream --use-fake-ui-for-media-stream`
(a synthetic test pattern stands in for the camera) and open `?autostart`. `window.demo.state`
gives the backend, fps and latest probabilities. `await window.demo.selfTest()` runs a fixed
gradient crop through the model on the live backend, for comparing with PyTorch.
