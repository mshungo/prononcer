// 音の下ごしらえ。画面に触れない計算だけ（Node でも動く）。

// 標本化周波数を変える（窓をかけた sinc 補間）。モデルは 16000Hz の音しか受けつけない。
export function resample(x, from, to) {
  if (from === to) return Float32Array.from(x);
  const ratio = to / from;
  const n = Math.floor(x.length * ratio);
  const out = new Float32Array(n);
  const cutoff = Math.min(1, ratio) * 0.95;       // 折り返しを防ぐため、低いほうの帯域の少し内側で切る
  const half = 16;                                 // 片側の山の数
  const width = half / cutoff;
  for (let i = 0; i < n; i++) {
    const c = i / ratio;
    const lo = Math.max(0, Math.ceil(c - width)), hi = Math.min(x.length - 1, Math.floor(c + width));
    let s = 0, wsum = 0;
    for (let j = lo; j <= hi; j++) {
      const d = (j - c) * cutoff;
      const sinc = d === 0 ? 1 : Math.sin(Math.PI * d) / (Math.PI * d);
      const win = 0.5 + 0.5 * Math.cos(Math.PI * (j - c) / width);
      const w = sinc * win;
      s += x[j] * w; wsum += w;
    }
    out[i] = wsum ? s / wsum : 0;
  }
  return out;
}

// 平均 0・分散 1 にそろえる（モデルの学習時と同じ前処理）
export function normalize(x) {
  let m = 0;
  for (let i = 0; i < x.length; i++) m += x[i];
  m /= Math.max(1, x.length);
  let v = 0;
  for (let i = 0; i < x.length; i++) v += (x[i] - m) * (x[i] - m);
  const sd = Math.sqrt(v / Math.max(1, x.length) + 1e-7);
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = (x[i] - m) / sd;
  return out;
}

// 前後の無音を切り、少しだけ余白を残す。声が見つからなければ null。
export function trimSilence(x, rate, pad = 0.25) {
  const win = Math.round(rate * 0.02);
  const n = Math.floor(x.length / win);
  if (!n) return null;
  const e = new Float32Array(n);
  let peak = 0;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < win; j++) { const v = x[i * win + j]; s += v * v; }
    e[i] = Math.sqrt(s / win);
    if (e[i] > peak) peak = e[i];
  }
  if (peak < 0.004) return null;
  const sorted = Float32Array.from(e).sort();
  const floor = sorted[Math.floor(n * 0.1)];
  const th = Math.max(floor * 3, peak * 0.06, 0.003);
  let a = 0, b = n - 1;
  while (a < n && e[a] < th) a++;
  while (b > a && e[b] < th) b--;
  const start = Math.max(0, a * win - Math.round(pad * rate));
  const end = Math.min(x.length, (b + 1) * win + Math.round(pad * rate));
  return { samples: x.slice(start, end), offset: start / rate, peak };
}

// 前後に無音を足す。短い単語は、頭と尻に余白があるほうが正しく読み取られる。
export function padSilence(x, rate, sec = 0.3) {
  const p = Math.round(rate * sec);
  const out = new Float32Array(x.length + 2 * p);
  out.set(x, p);
  return { samples: out, offset: sec };
}

// 16bit の WAV にする（録った声を聞き返すため）
export function encodeWav(x, rate) {
  const buf = new ArrayBuffer(44 + x.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + x.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, 'data'); v.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) {
    const s = Math.max(-1, Math.min(1, x[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buf;
}

// WAV を読む（試験用。ブラウザでは decodeAudioData を使う）
export function decodeWav(buf) {
  const v = new DataView(buf);
  let o = 12, fmt = null, data = null;
  while (o + 8 <= v.byteLength) {
    const id = String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
    const size = v.getUint32(o + 4, true);
    if (id === 'fmt ') fmt = { format: v.getUint16(o + 8, true), ch: v.getUint16(o + 10, true), rate: v.getUint32(o + 12, true), bits: v.getUint16(o + 22, true) };
    if (id === 'data') { data = { o: o + 8, size: Math.min(size, v.byteLength - o - 8) }; break; }
    o += 8 + size + (size & 1);
  }
  if (!fmt || !data) throw new Error('WAV として読めません');
  const bytes = fmt.bits / 8, frames = Math.floor(data.size / (bytes * fmt.ch));
  const out = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let s = 0;
    for (let c = 0; c < fmt.ch; c++) {
      const p = data.o + (i * fmt.ch + c) * bytes;
      if (fmt.format === 3) s += bytes === 4 ? v.getFloat32(p, true) : v.getFloat64(p, true);
      else if (bytes === 2) s += v.getInt16(p, true) / 32768;
      else if (bytes === 3) s += ((v.getInt8(p + 2) << 16) | (v.getUint8(p + 1) << 8) | v.getUint8(p)) / 8388608;
      else if (bytes === 4) s += v.getInt32(p, true) / 2147483648;
      else s += (v.getUint8(p) - 128) / 128;
    }
    out[i] = s / fmt.ch;
  }
  return { samples: out, rate: fmt.rate };
}
