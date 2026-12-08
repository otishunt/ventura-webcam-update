// Test helper for tests/test_web_parity.py: runs web/pipeline.js on JSON cases from stdin and
// prints JSON results. Not loaded by the page.
import { cropBox, seatedCut, cutResizeArea, toInput, Smoother, Clock } from "./pipeline.js";

const read = async () => { let s = ""; for await (const c of process.stdin) s += c; return JSON.parse(s); };
const b64 = s => new Uint8Array(Buffer.from(s, "base64"));
const f32b64 = a => Buffer.from(new Float32Array(a).buffer).toString("base64");

const req = await read();
const out = req.cases.map(c => {
  switch (req.op) {
    case "box": {
      const yCut = seatedCut(c.lm, c.W, c.H, c.cut);
      return { yCut, box: cropBox(c.lm, c.W, c.H), lm: c.lm };
    }
    case "cut":
      return Buffer.from(cutResizeArea(b64(c.rgba), c.W, c.H, c.box, c.size, c.yCut)).toString("base64");
    case "input":
      return f32b64(toInput(b64(c.rgb), c.s, c.out));
    case "smoother": {
      const s = new Smoother(c.noMeme, c.opts), shown = [], prog = [];
      for (const p of c.probs) { shown.push(s.step(p)); prog.push(s.progress()); }
      return { shown, prog };
    }
    case "clock": {
      const k = new Clock();
      return c.t.map(t => k.ticks(t));
    }
  }
});
process.stdout.write(JSON.stringify(out));
