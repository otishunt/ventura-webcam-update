// Browser live demo: webcam -> MediaPipe -> crop -> DINOv2 ViT (ONNX) -> smoother -> meme.
// The per-frame math lives in pipeline.js (tested against Python); this file is I/O and UI.
// Nothing is recorded, saved or uploaded: frames stay in this page's memory.
import { FilesetResolver, FaceLandmarker, PoseLandmarker, HandLandmarker }
  from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.bundle.min.mjs";
import { cropBox, seatedCut, cutResizeArea, toInput, Smoother, Clock, SEATED_CUT } from "./pipeline.js";

const q = new URLSearchParams(location.search);
const BASE = q.get("models") ?? "model/";          // where vit.onnx and the .task files live
const DELEGATE = (q.get("delegate") ?? "GPU").toUpperCase();
// scripts/demo.sh vit-bg: smoother 0.7 / 0.5 (tuned for this model), 14 on-frames, 3 off-frames
const SMOOTHER = { onThreshold: +(q.get("on") ?? 0.7), offThreshold: +(q.get("off") ?? 0.5),
                   onFrames: 14, offFrames: 3 };
const CROP_STORE = 256;  // configs/generation.yaml frames.train_size: crops were saved at 256 px
const MP_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";

const $ = id => document.getElementById(id);
const cam = $("cam"), camCtx = cam.getContext("2d");
const grab = document.createElement("canvas"), grabCtx = grab.getContext("2d", { willReadFrequently: true });
const video = document.createElement("video");
video.playsInline = true; video.muted = true;

let meta, memes, session, face, pose, hands, smoother, clock, backend = "";
let classes = [], noMeme = 0, mirror = true, debug = false;
let last = { probs: null, shown: -1, box: null, yCut: null, cand: -1, frac: 0 }, fps = 0;

function status(msg) { $("status").textContent = msg; }

async function fetchWithProgress(url, onFrac) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const total = +r.headers.get("content-length") || 0, reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (total) onFrac(got / total);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  return buf;
}

async function loadModels() {
  [meta, memes] = await Promise.all([
    fetch(BASE + "vit.json").then(r => r.json()), fetch(BASE + "memes.json").then(r => r.json())]);
  classes = meta.classes; noMeme = classes.indexOf("no_meme");
  renderMemeList();

  status("Downloading the model…");
  const bytes = await fetchWithProgress(BASE + "vit.onnx", f => $("load-fill").style.width = `${80 * f}%`);
  status("Starting the model…");
  for (const ep of (navigator.gpu ? ["webgpu", "wasm"] : ["wasm"])) {
    try { session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] }); backend = ep; break; }
    catch (e) { console.warn(`ONNX Runtime ${ep} failed`, e); }
  }
  if (!session) throw new Error("could not start ONNX Runtime");

  status("Loading MediaPipe…");
  const files = await FilesetResolver.forVisionTasks(MP_WASM);
  const opts = (task, extra) => ({ baseOptions: { modelAssetPath: BASE + task, delegate: DELEGATE },
                                   runningMode: "VIDEO", ...extra });
  // extract.Extractor: min detection/presence 0.5, tracking 0.5, one face, one pose, two hands
  [face, pose, hands] = await Promise.all([
    FaceLandmarker.createFromOptions(files, opts("face_landmarker.task", {
      numFaces: 1, minFaceDetectionConfidence: .5, minFacePresenceConfidence: .5, minTrackingConfidence: .5 })),
    PoseLandmarker.createFromOptions(files, opts("pose_landmarker_full.task", {
      numPoses: 1, minPoseDetectionConfidence: .5, minPosePresenceConfidence: .5, minTrackingConfidence: .5 })),
    HandLandmarker.createFromOptions(files, opts("hand_landmarker.task", {
      numHands: 2, minHandDetectionConfidence: .5, minHandPresenceConfidence: .5, minTrackingConfidence: .5 })),
  ]);
  $("load-fill").style.width = "100%";
}

const pts = a => a.map(p => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility }));

// extract.Extractor.process: first face, first pose, hands slotted left/right by handedness
// (the more confident one wins when both claim the same side).
function landmarks(src, ts) {
  const f = face.detectForVideo(src, ts), p = pose.detectForVideo(src, ts), h = hands.detectForVideo(src, ts);
  const lm = { face: f.faceLandmarks?.[0] ? pts(f.faceLandmarks[0]) : null,
               pose: p.landmarks?.[0] ? pts(p.landmarks[0]) : null, hands: [null, null] };
  const score = [-1, -1], handed = h.handedness ?? h.handednesses ?? [];
  (h.landmarks ?? []).forEach((l, i) => {
    const c = handed[i]?.[0];
    if (!c) return;
    const s = c.categoryName.toLowerCase() === "left" ? 0 : 1;
    if (c.score > score[s]) { lm.hands[s] = pts(l); score[s] = c.score; }
  });
  return lm;
}

async function predict(rgba, W, H, box, yCut) {
  const crop = cutResizeArea(rgba, W, H, box, CROP_STORE, yCut);
  const x = toInput(crop, CROP_STORE, meta.image_size);
  const out = await session.run({ pixels: new ort.Tensor("float32", x, [1, 3, meta.image_size, meta.image_size]) });
  return out.probs.data;
}

// One camera frame through the whole pipeline (demo.LivePipeline.step).
async function step(t0, lastTs) {
  const W = video.videoWidth, H = video.videoHeight;
  if (grab.width !== W) { grab.width = W; grab.height = H; }
  grabCtx.drawImage(video, 0, 0, W, H);  // landmarks and crop read the very same frame
  const t = performance.now() - t0, ts = Math.max(Math.floor(t), lastTs + 1);
  const lm = landmarks(grab, ts);
  const yCut = seatedCut(lm, W, H, SEATED_CUT);
  const box = cropBox(lm, W, H);
  let probs;
  if (!box) { probs = new Float32Array(classes.length); probs[noMeme] = 1; }
  else probs = await predict(grabCtx.getImageData(0, 0, W, H).data, W, H, box, yCut);
  let shown = smoother.shown;
  for (let n = clock.ticks(t); n > 0; n--) shown = smoother.step(probs);
  const [cand, frac] = smoother.progress();
  last = { probs, shown, box, yCut, cand, frac };
  return ts;
}

async function processLoop() {
  const t0 = performance.now();
  let lastTs = -1, tPrev = null;
  for (;;) {
    await new Promise(r => video.requestVideoFrameCallback ? video.requestVideoFrameCallback(r) : requestAnimationFrame(r));
    try { lastTs = await step(t0, lastTs); }
    catch (e) { console.error(e); status(`Error: ${e.message}`); return; }
    const now = performance.now();
    if (tPrev !== null) { const f = 1000 / Math.max(now - tPrev, 1); fps = fps ? 0.9 * fps + 0.1 * f : f; }
    tPrev = now;
    updatePanel();
  }
}

function drawLoop() {
  const W = video.videoWidth, H = video.videoHeight;
  if (W && cam.width !== W) { cam.width = W; cam.height = H; }
  camCtx.save();
  if (mirror) { camCtx.translate(W, 0); camCtx.scale(-1, 1); }
  camCtx.drawImage(video, 0, 0, W, H);
  if (debug && last.yCut != null) {
    camCtx.fillStyle = "rgba(0,0,0,.55)"; camCtx.fillRect(0, last.yCut, W, H - last.yCut);
    camCtx.strokeStyle = "#ff00ff"; camCtx.lineWidth = 2;
    camCtx.beginPath(); camCtx.moveTo(0, last.yCut); camCtx.lineTo(W, last.yCut); camCtx.stroke();
  }
  if (debug && last.box) {
    const [cx, cy, side] = last.box;
    camCtx.strokeStyle = "#ffc800"; camCtx.lineWidth = 3;
    camCtx.strokeRect(cx - side / 2, cy - side / 2, side, side);
  }
  camCtx.restore();
  if (debug && last.probs) {
    const top = [...last.probs].map((p, k) => [p, k]).sort((a, b) => b[0] - a[0]).slice(0, 4);
    const lines = [`${fps.toFixed(1)} fps · ${backend} · MediaPipe ${DELEGATE}`,
                   ...top.map(([p, k]) => `${classes[k].padEnd(16)} ${p.toFixed(2)}`)];
    camCtx.font = "22px ui-monospace, Menlo, monospace";
    lines.forEach((s, i) => {
      camCtx.lineWidth = 5; camCtx.strokeStyle = "#000"; camCtx.strokeText(s, 16, 36 + 30 * i);
      camCtx.fillStyle = "#3f3"; camCtx.fillText(s, 16, 36 + 30 * i);
    });
  }
  requestAnimationFrame(drawLoop);
}

const memeName = k => memes[classes[k]]?.name ?? classes[k].replaceAll("_", " ");

function updatePanel() {
  const hit = last.shown !== noMeme;
  $("panel").classList.toggle("hit", hit);
  $("panel-hit").hidden = !hit; $("panel-idle").hidden = hit;
  if (hit) {
    $("hit-name").textContent = memeName(last.shown);
    $("hit-how").textContent = memes[classes[last.shown]]?.short ?? "";
  } else {
    const c = last.cand !== noMeme;
    $("cand-name").textContent = c ? memeName(last.cand) : "";
    $("cand-fill").style.width = c ? `${100 * last.frac}%` : "0";
  }
  document.querySelectorAll("#memes li").forEach(li => {
    li.classList.toggle("on", li.dataset.id === classes[last.shown]);
    li.classList.toggle("cand", !hit && li.dataset.id === classes[last.cand]);
  });
}

function renderMemeList() {
  const ol = $("memes");
  ol.replaceChildren(...classes.filter(c => c !== "no_meme").map(c => {
    const li = document.createElement("li"), b = document.createElement("b"), s = document.createElement("span");
    li.dataset.id = c; b.textContent = memes[c]?.name ?? c; s.textContent = memes[c]?.how ?? "";
    li.append(b, s);
    return li;
  }));
}

async function start() {
  $("start").disabled = true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false });
    video.srcObject = stream;
    await video.play();
    if (!session) await loadModels();
    smoother = new Smoother(noMeme, SMOOTHER); clock = new Clock();
    $("start-overlay").hidden = true;
    requestAnimationFrame(drawLoop);
    processLoop();
  } catch (e) {
    console.error(e);
    status(e.name === "NotAllowedError" ? "Camera access was blocked. Allow it in the browser and try again."
                                        : `Could not start: ${e.message}`);
    $("start").disabled = false;
  }
}

$("start").addEventListener("click", start);
if (q.has("autostart")) start();  // kiosk use and the headless smoke test (web/README.md)
if (q.has("debug")) debug = true;
window.demo = {
  // A fixed crop (horizontal gradient) through toInput and the model on the live backend, so
  // the WebGPU kernels can be checked against PyTorch (web/README.md, smoke test).
  async selfTest() {
    const n = CROP_STORE, rgb = new Uint8Array(n * n * 3);
    for (let i = 0; i < n * n; i++) { const x = i % n; rgb.set([x, 255 - x, 128], i * 3); }
    const x = toInput(rgb, n, meta.image_size);
    const r = await session.run({ pixels: new ort.Tensor("float32", x, [1, 3, meta.image_size, meta.image_size]) });
    return Array.from(r.probs.data);
  },
  get state() { return { backend, fps, shown: classes[last.shown], box: last.box,
                                       probs: last.probs && Array.from(last.probs) }; } };
document.addEventListener("keydown", e => {
  if (e.key === "d") debug = !debug;
  if (e.key === "m") mirror = !mirror;
});
fetch(BASE + "vit.json").then(r => r.json()).then(m => { meta = m; classes = m.classes; noMeme = classes.indexOf("no_meme"); })
  .then(() => fetch(BASE + "memes.json")).then(r => r.json()).then(m => { memes = m; renderMemeList(); })
  .catch(() => status("Model files not found: run web/build.sh (see web/README.md)."));
