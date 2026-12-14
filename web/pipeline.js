// Browser port of the live demo's per-frame pipeline (memepose/demo.py LivePipeline, M2 path).
// Pure functions, no DOM: tests/test_web_parity.py runs them under Node against the Python
// originals, so a change here that drifts from training is caught.
//
//   landmarks (MediaPipe) -> seatedCut -> cropBox -> cutResizeArea (cv2 INTER_AREA, 256 px)
//   -> toInput (torch bilinear antialias to 224, ImageNet normalize) -> model -> Smoother

// memepose/constants.py
export const L_SHOULDER = 11, R_SHOULDER = 12, L_ELBOW = 13, R_ELBOW = 14, L_WRIST = 15, R_WRIST = 16;
export const FACE_EYE_OUTER_L = 263, FACE_EYE_OUTER_R = 33, FACE_NOSE_TIP = 1, FACE_FOREHEAD = 10, FACE_CHIN = 152;
export const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
export const REF_FPS = 30;
export const SEATED_CUT = 0.67;

// Python's round(): half to even (int(round(x)) in frames.cut and demo.smoother_steps).
export function pyRound(x) {
  const r = Math.round(x);
  return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r;
}

// Landmarks as plain arrays of {x, y, z, visibility}, normalized to the frame:
//   lm = {face: [478] | null, pose: [33] | null, hands: [left|null, right|null]}

// demo.LivePipeline.seated_view: everything more than `cut` shoulder-widths below the shoulder
// line is out of frame. Mutates lm (pose visibility 0, hands dropped); returns y_cut in pixels
// or null when it does not apply. The caller blacks out the rows from round(y_cut) down.
export function seatedCut(lm, W, H, cut = SEATED_CUT) {
  const p = lm.pose;
  if (!cut || !p || vis(p[L_SHOULDER]) < 0.3 || vis(p[R_SHOULDER]) < 0.3) return null;
  const shY = (p[L_SHOULDER].y + p[R_SHOULDER].y) / 2 * H;
  const sw = Math.hypot((p[L_SHOULDER].x - p[R_SHOULDER].x) * W, (p[L_SHOULDER].y - p[R_SHOULDER].y) * H);
  const yCut = shY + cut * sw;
  if (yCut >= H) return null;
  p.forEach((q, j) => {
    if (j !== L_SHOULDER && j !== R_SHOULDER && q.y * H > yCut) q.visibility = 0;
  });
  lm.hands = lm.hands.map(h => (h && median(h.map(q => q.y)) * H > yCut) ? null : h);
  return yCut;
}

function vis(q) { return q.visibility ?? 1.0; }  // extract.py: missing visibility counts as 1

function median(a) {
  const s = [...a].sort((u, v) => u - v), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// generate/frames.crop_box: square (cx, cy, side) in pixels over face, shoulders, visible arms
// and hands; null when nobody is in view.
export function cropBox(lm, W, H, margin = 1.25) {
  const xs = [], ys = [];
  const add = q => { xs.push(q.x * W); ys.push(q.y * H); };
  let eyeD = NaN, sw = NaN;
  const f = lm.face;
  if (f) {
    [FACE_EYE_OUTER_L, FACE_EYE_OUTER_R, FACE_NOSE_TIP, FACE_CHIN, FACE_FOREHEAD].forEach(j => add(f[j]));
    eyeD = Math.hypot((f[FACE_EYE_OUTER_L].x - f[FACE_EYE_OUTER_R].x) * W,
                      (f[FACE_EYE_OUTER_L].y - f[FACE_EYE_OUTER_R].y) * H);
  }
  const p = lm.pose;
  if (p) {
    for (const [j, vmin] of [[L_SHOULDER, .3], [R_SHOULDER, .3], [L_ELBOW, .5], [R_ELBOW, .5],
                             [L_WRIST, .5], [R_WRIST, .5]]) {
      const q = p[j];
      if (vis(q) >= vmin && q.x >= 0 && q.x <= 1 && q.y >= 0 && q.y <= 1) add(q);
    }
    if (vis(p[L_SHOULDER]) >= .3 && vis(p[R_SHOULDER]) >= .3)
      sw = Math.hypot((p[L_SHOULDER].x - p[R_SHOULDER].x) * W, (p[L_SHOULDER].y - p[R_SHOULDER].y) * H);
  }
  for (const h of lm.hands) if (h) h.forEach(add);
  if (!xs.length) return null;
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  let side = Math.max(x1 - x0, y1 - y0) * margin;
  if (!Number.isNaN(sw)) side = Math.max(side, 2.4 * sw);
  if (!Number.isNaN(eyeD)) side = Math.max(side, 6.0 * eyeD);
  return [(x0 + x1) / 2, (y0 + y1) / 2, side];
}

// cv2.resize INTER_AREA weights along one axis, src n -> dst m (downscaling, n >= m): for
// each output pixel, the source pixels it covers and their overlap fractions.
function areaTaps(n, m) {
  const scale = n / m, taps = [];
  for (let d = 0; d < m; d++) {
    const f1 = d * scale, f2 = f1 + scale, cell = Math.min(scale, n - f1);
    const s1 = Math.ceil(f1), s2 = Math.floor(f2), t = [];
    if (s1 - f1 > 1e-3) t.push([s1 - 1, (s1 - f1) / cell]);
    for (let s = s1; s < s2; s++) t.push([s, 1 / cell]);
    if (f2 - s2 > 1e-3 && s2 < n) t.push([s2, Math.min(Math.min(f2 - s2, 1), cell) / cell]);
    taps.push(t);
  }
  return taps;
}

// cv2.resize INTER_AREA when upscaling (a crop smaller than 256 px: someone small or far
// away): OpenCV then uses its own two-tap interpolation, not INTER_LINEAR's.
function areaUpTaps(n, m) {
  const scale = n / m, inv = m / n, taps = [];
  for (let d = 0; d < m; d++) {
    let s = Math.floor(d * scale), fx = Math.fround((d + 1) - (s + 1) * inv);
    fx = fx <= 0 ? 0 : fx - Math.floor(fx);
    if (s < 0) { fx = 0; s = 0; }
    if (s >= n - 1) { fx = 0; s = n - 1; }
    taps.push(fx ? [[s, 1 - fx], [s + 1, fx]] : [[s, 1]]);
  }
  return taps;
}

// Separable resample of an RGB float image with per-axis taps.
function resample(src, w, h, tx, ty) {
  const mw = tx.length, mh = ty.length, tmp = new Float32Array(h * mw * 3);
  for (let y = 0; y < h; y++)
    for (let d = 0; d < mw; d++) {
      let r = 0, g = 0, b = 0;
      for (const [s, wt] of tx[d]) { const i = (y * w + s) * 3; r += src[i] * wt; g += src[i + 1] * wt; b += src[i + 2] * wt; }
      const o = (y * mw + d) * 3; tmp[o] = r; tmp[o + 1] = g; tmp[o + 2] = b;
    }
  const out = new Float32Array(mh * mw * 3);
  for (let d = 0; d < mh; d++)
    for (const [s, wt] of ty[d])
      for (let x = 0, si = s * mw * 3, oi = d * mw * 3; x < mw * 3; x++) out[oi + x] += tmp[si + x] * wt;
  return out;
}

// generate/frames.cut: square crop of the box, BLACK outside the camera frame (and, with the
// seated cut, below yCut), resized to size x size like cv2 INTER_AREA. rgba is the frame's
// ImageData.data (W x H). Returns uint8 RGB, size*size*3, rounded as cv2 saturate_cast does.
export function cutResizeArea(rgba, W, H, box, size, yCut = null) {
  const [cx, cy, side] = box;
  const h = pyRound(side / 2), x0 = pyRound(cx) - h, y0 = pyRound(cy) - h, n = Math.max(2 * h, 1);
  const yEnd = yCut == null ? H : Math.min(H, pyRound(yCut));  // seated_view: out[round(y_cut):] = 0
  const crop = new Float32Array(n * n * 3);
  for (let y = 0; y < n; y++) {
    const sy = y0 + y;
    if (sy < 0 || sy >= yEnd) continue;
    for (let x = 0; x < n; x++) {
      const sx = x0 + x;
      if (sx < 0 || sx >= W) continue;
      const i = (sy * W + sx) * 4, o = (y * n + x) * 3;
      crop[o] = rgba[i]; crop[o + 1] = rgba[i + 1]; crop[o + 2] = rgba[i + 2];
    }
  }
  const taps = n >= size ? areaTaps(n, size) : areaUpTaps(n, size);
  const f = resample(crop, n, n, taps, taps), out = new Uint8Array(f.length);
  for (let i = 0; i < f.length; i++) out[i] = Math.min(255, Math.max(0, Math.round(f[i])));
  return out;
}

// torch F.interpolate(mode="bilinear", antialias=True, align_corners=False) weights
// (aten upsample_bilinear2d_aa: triangle filter widened by the scale when downscaling).
function aaTaps(n, m) {
  const scale = n / m, support = scale >= 1 ? scale : 1, inv = scale >= 1 ? 1 / scale : 1, taps = [];
  for (let d = 0; d < m; d++) {
    const center = scale * (d + 0.5);
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), n);
    let t = [], tot = 0;
    for (let j = xmin; j < xmax; j++) {
      const w = Math.max(0, 1 - Math.abs((j - center + 0.5) * inv));
      t.push([j, w]); tot += w;
    }
    if (tot) t = t.map(([j, w]) => [j, w / tot]);
    taps.push(t);
  }
  return taps;
}

// models/frame.to_input: uint8 RGB crop (s x s) -> float32 CHW (3, out, out), /255, resized
// with antialias, ImageNet-normalized: the model's input tensor.
export function toInput(rgb, s, out = 224) {
  let f = Float32Array.from(rgb, v => v / 255);
  if (s !== out) { const t = aaTaps(s, out); f = resample(f, s, s, t, t); }
  const chw = new Float32Array(3 * out * out), P = out * out;
  for (let i = 0; i < P; i++)
    for (let c = 0; c < 3; c++) chw[c * P + i] = (f[i * 3 + c] - MEAN[c]) / STD[c];
  return chw;
}

// memepose/smoothing.Smoother (hysteresis), same rules and state.
export class Smoother {
  constructor(noMeme, { onThreshold = 0.6, offThreshold = 0.4, onFrames = 4, offFrames = 3 } = {}) {
    Object.assign(this, { noMeme, onThreshold, offThreshold, onFrames, offFrames });
    this.reset();
  }
  reset() { this.shown = this.noMeme; this.cand = this.noMeme; this.candN = 0; this.lowN = 0; }
  step(p) {
    let k = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[k]) k = i;  // np.argmax: first maximum
    if (k !== this.noMeme && p[k] >= this.onThreshold) {
      this.candN = k === this.cand ? this.candN + 1 : 1;
      this.cand = k;
    } else { this.cand = this.noMeme; this.candN = 0; }
    if (this.cand !== this.noMeme && this.candN >= this.onFrames && this.cand !== this.shown) {
      this.shown = this.cand; this.lowN = 0;
    } else if (this.shown !== this.noMeme) {
      this.lowN = p[this.shown] < this.offThreshold ? this.lowN + 1 : 0;
      if (this.lowN >= this.offFrames) { this.shown = this.noMeme; this.lowN = 0; }
    }
    return this.shown;
  }
  progress() {
    if (this.cand === this.noMeme || this.cand === this.shown) return [this.noMeme, 0];
    return [this.cand, Math.min(1, this.candN / Math.max(this.onFrames, 1))];
  }
}

// demo.LivePipeline.smoother_steps: the smoother was tuned on 30 fps recordings, so it steps
// once per 1/30 s of wall-clock time, holding the latest prediction in between.
export class Clock {
  constructor(refFps = REF_FPS) { this.refFps = refFps; this.last = null; }
  ticks(tMs) {
    let n = 1;
    if (this.last !== null)
      n = Math.min(Math.max(pyRound((tMs - this.last) * this.refFps / 1000), 1), this.refFps);
    this.last = tMs;
    return n;
  }
}
