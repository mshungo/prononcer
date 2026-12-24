// 音素認識の窓口。モデルは worker.js が別スレッドで動かし、ここは頼んで結果を受け取るだけ。
import { buildVocab, logSoftmax, assess, combine, greedyDecode, heardToString } from './core.js';
import { padSilence } from './dsp.js';
import { MODELS, pickModel } from './models.js';

export class Recognizer {
  constructor(model = pickModel()) {
    this.model = model;           // precis / leger
    this.spec = MODELS[model];
    this.state = 'idle';          // idle → loading → ready / error
    this.onState = () => {};      // (state, { loaded, total, message })
    this.pending = new Map();
    this.seq = 0;
    this.vocab = null;
    this.ready = null;
  }

  // モデルを読み込む。何度呼んでも読み込みは1回だけ。
  load() {
    if (this.ready) return this.ready;
    this.state = 'loading';
    this.onState('loading', { loaded: 0, total: 1 });
    this.ready = new Promise((resolve, reject) => {
      this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
      this.worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'progress') this.onState('loading', m);
        else if (m.type === 'ready') { this.state = 'ready'; this.info = m; this.onState('ready', m); resolve(); }
        else if (m.type === 'result') { const p = this.pending.get(m.id); this.pending.delete(m.id); p && p.resolve(m); }
        else if (m.type === 'error') {
          const p = m.id != null && this.pending.get(m.id);
          if (p) { this.pending.delete(m.id); p.reject(new Error(m.message)); }
          else { this.state = 'error'; this.onState('error', m); this.ready = null; reject(new Error(m.message)); }
        }
      };
      this.worker.onerror = (e) => { this.state = 'error'; this.onState('error', { message: e.message || 'モデルの読み込みに失敗しました' }); this.ready = null; reject(new Error(e.message)); };
      fetch(new URL('../model/' + this.spec.vocab, import.meta.url)).then((r) => r.json()).then((v) => {
        this.vocab = buildVocab(v);
        this.worker.postMessage({ type: 'load', model: this.model });
      }, reject);
    });
    return this.ready;
  }

  // 16000Hz の音を渡すと、フレームごとの対数確率を返す。
  // 短い音は前後に無音を足す（頭と尻が切れていると読み取りが落ちるため）。返す offset は足した無音の秒数。
  // lead は、さらに頭に足す無音の標本数（聞き直しのときに使う）。
  async infer(samples, lead = 0) {
    await this.load();
    let { samples: x, offset } = padSilence(samples, 16000, 0.3);
    if (lead) { const y = new Float32Array(x.length + lead); y.set(x, lead); x = y; offset += lead / 16000; }
    const id = ++this.seq;
    const res = await new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: 'run', id, samples: x }, [x.buffer]);
    });
    return { lp: logSoftmax(res.logits, res.F, res.V), F: res.F, V: res.V, ms: res.ms, offset };
  }

  // お手本の IPA と比べて採点する。時刻は、渡した音の頭を 0 とした秒に直して返す。
  // 3 秒までの短い発話は判定が揺れやすいので、頭の無音の長さを変えて 3 回聞き、結果をまとめる（core.js の combine）。
  async assess(samples, ipa, opts) {
    const leads = samples.length <= 16000 * 3 ? [0, 160, 2400] : [0];
    const results = [];
    let ms = 0;
    for (const lead of leads) {
      const r = await this.infer(samples, lead);
      const a = assess(r.lp, r.F, r.V, this.vocab, ipa, opts);
      for (const p of a.phones) { p.t0 -= r.offset; p.t1 -= r.offset; p.tPeak -= r.offset; }
      for (const x of a.extras) x.t -= r.offset;
      results.push(a);
      ms += r.ms;
    }
    const a = combine(results);
    a.ms = ms;
    a.passes = leads.length;
    return a;
  }

  // お手本なしで、聞こえたままの音素を返す
  async transcribe(samples) {
    const r = await this.infer(samples);
    return { heard: heardToString(greedyDecode(r.lp, r.F, r.V, this.vocab)), ms: r.ms };
  }
}
