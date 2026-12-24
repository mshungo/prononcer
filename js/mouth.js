// カメラで口の形を測る。顔の目印（MediaPipe Face Landmarker）から、鏡で見えるふたつの量を取り出す。
//   width … 口角から口角までの幅（唇を突き出すと狭く、横に引くと広くなる）
//   open  … 上唇と下唇の内側のあいだ（あごを下げると大きくなる）
// どちらも両目の外側の間隔で割ってあるので、カメラとの距離が変わっても値は変わらない。
// 映像は端末の中だけで処理し、どこにも送らない。舌はカメラに映らないので、舌の位置は音で判定する。
import { FaceLandmarker, FilesetResolver } from '../vendor/mediapipe/vision_bundle.mjs';

const CORNER_R = 61, CORNER_L = 291, LIP_UP = 13, LIP_DOWN = 14, EYE_R = 33, EYE_L = 263;
const KEY = 'prononciation.calib';

// 顔の目印から、口の幅と開きを出す（w・h は映像の画素数）
export function measure(lm, w, h) {
  const d = (a, b) => Math.hypot((lm[a].x - lm[b].x) * w, (lm[a].y - lm[b].y) * h);
  const eyes = d(EYE_R, EYE_L);
  if (!(eyes > 0)) return null;
  return { width: d(CORNER_R, CORNER_L) / eyes, open: d(LIP_UP, LIP_DOWN) / eyes };
}

export class Mouth {
  constructor() {
    this.on = false;
    this.latest = null;           // { t, width, open } … t は performance.now() のミリ秒。顔が見えないあいだは null
    this.buffer = null;           // 録音中だけ、ここに取りためる
    this.onSample = () => {};
    this.calib = Mouth.loadCalib();
  }

  static loadCalib() {
    try {
      const c = JSON.parse(localStorage.getItem(KEY));
      return c && c.spread > c.round && c.wide > 0 ? c : null;
    } catch { return null; }
  }

  saveCalib(c) {
    this.calib = { ...c, closed: 0 };
    try { localStorage.setItem(KEY, JSON.stringify(this.calib)); } catch { /* 保存できなくても、このページのあいだは使える */ }
  }

  async open(video) {
    if (this.on) return;
    this.video = video;
    this.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    video.srcObject = this.stream;
    video.muted = true; video.playsInline = true;
    await video.play();
    if (!this.landmarker) {
      const files = await FilesetResolver.forVisionTasks(new URL('../vendor/mediapipe/wasm', import.meta.url).href);
      const opts = (delegate) => ({
        baseOptions: { modelAssetPath: new URL('../vendor/mediapipe/face_landmarker.task', import.meta.url).href, delegate },
        runningMode: 'VIDEO', numFaces: 1,
      });
      try { this.landmarker = await FaceLandmarker.createFromOptions(files, opts('GPU')); }
      catch { this.landmarker = await FaceLandmarker.createFromOptions(files, opts('CPU')); }
    }
    this.on = true;
    this.lastTs = -1;
    this.loop();
  }

  close() {
    this.on = false;
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null;
    if (this.video) this.video.srcObject = null;
    this.latest = null;
  }

  loop() {
    if (!this.on) return;
    const v = this.video;
    const next = () => (v.requestVideoFrameCallback ? v.requestVideoFrameCallback(() => this.loop()) : requestAnimationFrame(() => this.loop()));
    const now = performance.now();
    if (v.readyState >= 2 && v.videoWidth && now > this.lastTs) {
      this.lastTs = now;
      let m = null;
      try {
        const res = this.landmarker.detectForVideo(v, now);
        const lm = res.faceLandmarks && res.faceLandmarks[0];
        if (lm) m = measure(lm, v.videoWidth, v.videoHeight);
      } catch { /* 1コマ落とすだけ */ }
      this.latest = m ? { t: now, ...m } : null;
      if (m && this.buffer) this.buffer.push(this.latest);
      this.onSample(this.latest);
    }
    next();
  }

  startBuffer() { this.buffer = []; }
  takeBuffer() { const b = this.buffer ?? []; this.buffer = null; return b; }

  // いまの口の形を sec 秒ぶん測って、まんなかの値を返す（登録用）。顔が見えなければ null。
  async hold(sec = 0.7) {
    const got = [];
    const t1 = performance.now() + sec * 1000;
    while (performance.now() < t1) {
      await new Promise((r) => setTimeout(r, 30));
      if (this.latest && performance.now() - this.latest.t < 200) got.push(this.latest);
    }
    if (got.length < 5) return null;
    const mid = (k) => got.map((g) => g[k]).sort((a, b) => a - b)[got.length >> 1];
    return { width: mid('width'), open: mid('open') };
  }
}
