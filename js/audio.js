// マイクでの録音と、お手本の読み上げ。
import { resample, trimSilence, encodeWav } from './dsp.js';

const TAP = `class Tap extends AudioWorkletProcessor{process(i){const c=i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor('tap',Tap)`;

export class Recorder {
  constructor() {
    this.stream = null;
    this.recording = false;
    this.onLevel = () => {};      // 音量（0〜1 くらい）。録音していないあいだも届く
    this.onAutoStop = () => {};   // 話し終えたと判断したとき
  }

  async open() {
    if (this.stream) return;
    // 雑音除去やエコー消しは音色を変えてしまうので切る
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
    });
    this.ctx = new AudioContext();
    this.rate = this.ctx.sampleRate;
    const src = this.ctx.createMediaStreamSource(this.stream);
    try {
      const url = URL.createObjectURL(new Blob([TAP], { type: 'application/javascript' }));
      await this.ctx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      const node = new AudioWorkletNode(this.ctx, 'tap', { numberOfInputs: 1, numberOfOutputs: 0 });
      node.port.onmessage = (e) => this.push(e.data);
      src.connect(node);
    } catch {
      const sp = this.ctx.createScriptProcessor(2048, 1, 1);
      sp.onaudioprocess = (e) => this.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      const mute = this.ctx.createGain();
      mute.gain.value = 0;
      src.connect(sp); sp.connect(mute); mute.connect(this.ctx.destination);
    }
  }

  push(chunk) {
    let s = 0;
    for (let i = 0; i < chunk.length; i++) s += chunk[i] * chunk[i];
    const rms = Math.sqrt(s / chunk.length);
    this.onLevel(rms);
    if (!this.recording) { this.noise = this.noise == null ? rms : this.noise * 0.95 + rms * 0.05; return; }
    if (this.t0 == null) this.t0 = performance.now() - (chunk.length / this.rate) * 1000;
    this.chunks.push(chunk);
    this.length += chunk.length;
    // 声が出たあと、しばらく静かなら話し終えたとみなす
    const dt = chunk.length / this.rate;
    const loud = Math.max(0.015, (this.noise ?? 0) * 4), quiet = Math.max(0.007, (this.noise ?? 0) * 2);
    if (rms > loud) { this.voiced += dt; this.silent = 0; }
    else if (rms < quiet) this.silent += dt;
    const total = this.length / this.rate;
    if ((this.voiced > 0.12 && this.silent > 1.0) || total > 20) { this.recording = false; this.onAutoStop(); }
  }

  async start() {
    await this.open();
    if (this.ctx.state !== 'running') await this.ctx.resume();
    this.chunks = []; this.length = 0; this.t0 = null; this.voiced = 0; this.silent = 0;
    this.recording = true;
  }

  // 録音を止めて結果を返す。声が入っていなければ null。
  //   samples … 16000Hz、前後の無音を落としたもの
  //   t0      … samples の頭が鳴った時刻（performance.now() と同じ時計のミリ秒）
  //   url     … 聞き返すための WAV
  stop() {
    this.recording = false;
    const all = new Float32Array(this.length);
    let o = 0;
    for (const c of this.chunks) { all.set(c, o); o += c.length; }
    this.chunks = [];
    const cut = trimSilence(all, this.rate);
    if (!cut || cut.samples.length < this.rate * 0.15) return null;
    const samples = resample(cut.samples, this.rate, 16000);
    return {
      samples,
      t0: (this.t0 ?? performance.now()) + cut.offset * 1000,
      url: URL.createObjectURL(new Blob([encodeWav(samples, 16000)], { type: 'audio/wav' })),
    };
  }
}

// 音声ファイル（WAV・MP3 など）を、録音と同じ形にする
export async function decodeFile(buf) {
  const ctx = new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(1, 1, 16000);
  const audio = await ctx.decodeAudioData(buf);
  const mono = new Float32Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const d = audio.getChannelData(c);
    for (let i = 0; i < d.length; i++) mono[i] += d[i] / audio.numberOfChannels;
  }
  const cut = trimSilence(mono, audio.sampleRate) ?? { samples: mono, offset: 0 };
  const samples = resample(cut.samples, audio.sampleRate, 16000);
  return { samples, t0: null, url: URL.createObjectURL(new Blob([encodeWav(samples, 16000)], { type: 'audio/wav' })) };
}

// ---- お手本の音声（audio/ に置いた録音済みのファイルを鳴らす）

let player = null;

// url の音声を鳴らす。rate を 1 より小さくすると、声の高さはそのままでゆっくりになる。
// 鳴らせなかったときは false を返す。
export async function playModel(url, rate = 1) {
  if (player) { player.pause(); player = null; }
  const a = new Audio(url);
  a.preservesPitch = true;
  a.playbackRate = rate;
  player = a;
  try { await a.play(); return true; } catch { return false; }
}
