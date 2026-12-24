// 音素認識モデルを動かす係。重い計算で画面が固まらないよう、別スレッド（Web Worker）に置く。
// モデルは分割した ONNX ファイルで、初回だけ取りに行き、あとはブラウザの中（Cache Storage）から読む。
import * as ort from '../vendor/ort/ort.wasm.min.mjs';
import { normalize } from './dsp.js';
import { MODELS } from './models.js';

const base = new URL('../model/', import.meta.url);

ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
// スレッドを分けて速くできるのは、ページが「分離」されているとき（COOP・COEP の見出しつきで配られたとき）だけ。
// GitHub Pages のようにその見出しを付けられない置き場では 1 スレッドで動く。
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;

let session = null;

// 分割ファイルの1つを取り、全体の入れ物 into の決まった位置へ直接書きこむ（つなぎ直しの写しを作らない）
async function fetchPart(model, i, cache, into, onBytes) {
  const url = new URL(model.prefix + String(i).padStart(2, '0') + '?v=' + model.version, base).href;
  let res = cache ? await cache.match(url) : null;
  let put = null;
  if (!res) {
    res = await fetch(url);
    if (!res.ok) throw new Error('モデルを取得できませんでした（' + res.status + '）');
    // 読みながら、同じ中身をブラウザの中にも保存する。容量不足などで保存できなければ、次回また取りに行く
    if (cache) put = cache.put(url, res.clone()).catch(() => {});
  }
  const reader = res.body.getReader();
  let o = i * model.partBytes;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (o + value.length > into.length) throw new Error('モデルのファイルの大きさが合いません。');
    into.set(value, o); o += value.length; onBytes(value.length);
  }
  if (put) await put;
  return o - i * model.partBytes;
}

async function load(id) {
  if (session) return;
  const model = MODELS[id];
  if (!model) throw new Error('知らないモデルです：' + id);
  const t0 = performance.now();
  let cache = null;
  try { cache = await caches.open('prononciation-model-' + model.version); } catch { /* 使えない環境ではそのつど取りに行く */ }
  let loaded = 0;
  const onBytes = (n) => { loaded += n; postMessage({ type: 'progress', loaded, total: model.bytes }); };
  let all = new Uint8Array(model.bytes);
  const count = Math.ceil(model.bytes / model.partBytes);
  // 同時に取りに行くのは 3 つまで
  let next = 0, total = 0;
  // （total += await … と書くと、待つ前の total に足してしまい、並行ぶんが消える）
  const worker = async () => { while (next < count) { const n = await fetchPart(model, next++, cache, all, onBytes); total += n; } };
  try {
    await Promise.all([worker(), worker(), worker()]);
    if (total !== model.bytes) throw new Error('モデルのファイルが欠けています。');
  } catch (e) {
    try { await caches.delete('prononciation-model-' + model.version); } catch { /* 無視 */ }
    throw new Error((e.message || e) + ' ページを読み込み直してください。');
  }
  postMessage({ type: 'progress', loaded: total, total, stage: 'init' });
  session = await ort.InferenceSession.create(all, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  all = null;
  // 最初の1回は準備で遅いので、無音を通して済ませておく
  await session.run({ input_values: new ort.Tensor('float32', new Float32Array(8000), [1, 8000]) });
  postMessage({ type: 'ready', ms: Math.round(performance.now() - t0), threads: ort.env.wasm.numThreads });
}

async function run(id, samples) {
  const x = normalize(samples);
  const t0 = performance.now();
  const out = await session.run({ input_values: new ort.Tensor('float32', x, [1, x.length]) });
  const lg = out.logits;
  const data = lg.data instanceof Float32Array ? lg.data : Float32Array.from(lg.data);
  postMessage({ type: 'result', id, logits: data, F: lg.dims[1], V: lg.dims[2], ms: Math.round(performance.now() - t0) }, [data.buffer]);
}

let chain = Promise.resolve();
onmessage = (e) => {
  const m = e.data;
  chain = chain.then(async () => {
    try {
      if (m.type === 'load') await load(m.model);
      else if (m.type === 'run') await run(m.id, m.samples);
    } catch (err) {
      postMessage({ type: 'error', id: m.id, message: String(err && err.message || err) });
    }
  });
};
