// Prononciation の判定の中核。画面にもマイクにも触れない純粋な計算だけを置く（Node でもそのまま動く）。
//
// 流れ：
//   1. 音素認識モデルの出力（フレームごとの各音素の確からしさ）を受け取る
//   2. そのまま読んだ音素列（greedy）を作る … 「実際にどう聞こえたか」
//   3. お手本の音素列をフレームに割り当てる（強制アライメント）… 「お手本の音がどれだけ出ていたか」
//   4. 2 と お手本を突き合わせ、音ごとに ○ / 惜しい / 別の音 / 抜け を決める
//   5. ちがい方（舌・唇・開口度のどれがずれたか）から直し方の文を作る

// ---------------------------------------------------------------- 語彙

export function buildVocab(vocabJson) {
  const size = Math.max(...Object.values(vocabJson)) + 1;
  const id2tok = new Array(size).fill('');
  for (const [tok, id] of Object.entries(vocabJson)) id2tok[id] = tok;
  return {
    id2tok,
    tok2id: vocabJson,
    blank: vocabJson['[PAD]'],
    word: vocabJson['|'],
    unk: vocabJson['[UNK]'],
  };
}

const TILDE = '\u0303';

// 表示用の IPA を、モデルが使う記号にそろえる。
// このモデルは ɥ を y、g を ɡ（U+0261）、鼻母音を「母音＋結合チルダ」で書く。
const TO_MODEL = { 'ɥ': 'y', 'g': 'ɡ', 'ʀ': 'ʁ', 'r': 'ʁ', 'ɑ': 'a' };

const IGNORED = new Set([...'ːˑ.ˈˌ‿-–,;:!?()[]/\'’"ʲ']);

// "ʒə sɥi" のような IPA を音素の列にする。空白は語の切れ目。
export function parseIpa(ipa) {
  const out = [];
  const words = ipa.normalize('NFD').trim().split(/\s+/);
  words.forEach((w, wi) => {
    const chars = [...w];
    for (let i = 0; i < chars.length; i++) {
      const c = chars[i];
      // 長音・強勢・連結のしるしや句読点は、音としては数えない
      if (c === TILDE || IGNORED.has(c)) continue;
      const nasal = chars[i + 1] === TILDE;
      const disp = nasal ? c + TILDE : c;
      // 鼻母音の ɑ̃ は ɑ のまま（モデルも ɑ + チルダで書く）。口母音の ɑ だけ a に寄せる。
      const base = nasal ? c : (TO_MODEL[c] ?? c);
      out.push({ disp, key: nasal ? base + TILDE : base, toks: nasal ? [base, TILDE] : [base], word: wi });
    }
  });
  return out;
}

// ---------------------------------------------------------------- 数値

// logits（F×V、行優先）を対数確率にする
export function logSoftmax(logits, F, V) {
  const out = new Float32Array(F * V);
  for (let f = 0; f < F; f++) {
    const o = f * V;
    let m = -Infinity;
    for (let v = 0; v < V; v++) if (logits[o + v] > m) m = logits[o + v];
    let s = 0;
    for (let v = 0; v < V; v++) s += Math.exp(logits[o + v] - m);
    const lz = m + Math.log(s);
    for (let v = 0; v < V; v++) out[o + v] = logits[o + v] - lz;
  }
  return out;
}

// ---------------------------------------------------------------- そのまま読む

// いちばん確からしい記号をフレームごとに拾い、音素の列にまとめる。
// 返す音素：{ key, frame（山のフレーム）, p（その確からしさ）, word }
export function greedyDecode(lp, F, V, vocab) {
  const raw = [];
  let prev = -1;
  for (let f = 0; f < F; f++) {
    const o = f * V;
    let best = 0, bv = -Infinity;
    for (let v = 0; v < V; v++) if (lp[o + v] > bv) { bv = lp[o + v]; best = v; }
    if (best !== prev) {
      if (best !== vocab.blank) raw.push({ id: best, frame: f, p: Math.exp(bv), end: f });
    } else if (best !== vocab.blank && raw.length) {
      const r = raw[raw.length - 1];
      r.end = f;
      if (Math.exp(bv) > r.p) { r.p = Math.exp(bv); r.frame = f; }
    }
    prev = best;
  }
  const phones = [];
  let word = 0;
  for (const r of raw) {
    const tok = vocab.id2tok[r.id];
    if (r.id === vocab.word) { if (phones.length) word++; continue; }
    if (tok === TILDE) {
      const last = phones[phones.length - 1];
      if (last && !last.key.endsWith(TILDE)) { last.key += TILDE; last.end = r.end; last.p = Math.min(last.p, r.p); }
      continue;
    }
    if (tok === 'ː' || tok === '1' || tok === 'ʲ' || tok === '[UNK]' || tok === '<s>' || tok === '</s>' || !tok) continue;
    phones.push({ key: tok, frame: r.frame, end: r.end, p: r.p, word });
  }
  return phones;
}

// ---------------------------------------------------------------- 強制アライメント

// お手本の音素列をフレームに割り当てる（CTC のビタビ）。語の切れ目の記号は「無音」と同じ扱いにする。
// 返す値：音素ごとの { frame, end, p }。p は、その音素の記号が割り当てられた区間での最大の確からしさ
// （鼻母音のように2記号でできた音は、小さいほうを採る）。
export function forcedAlign(lp, F, V, vocab, phones) {
  const toks = [];
  phones.forEach((ph, pi) => ph.toks.forEach((t) => toks.push({ id: vocab.tok2id[t] ?? vocab.unk, pi })));
  const N = toks.length;
  if (!N || F < N) return phones.map(() => ({ frame: -1, end: -1, p: 0 }));
  const S = 2 * N + 1;                      // 無音, t1, 無音, t2, …, 無音
  const NEG = -1e30;
  const emit = (f, s) => {
    const o = f * V;
    if (s % 2 === 0) {
      const a = lp[o + vocab.blank], b = lp[o + vocab.word];
      const m = Math.max(a, b);
      return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
    }
    return lp[o + toks[(s - 1) >> 1].id];
  };
  let prev = new Float64Array(S).fill(NEG);
  let cur = new Float64Array(S).fill(NEG);
  const back = new Int8Array(F * S);        // 0: 同じ状態, 1: 1つ前, 2: 2つ前
  prev[0] = emit(0, 0);
  prev[1] = emit(0, 1);
  for (let f = 1; f < F; f++) {
    cur.fill(NEG);
    const lo = Math.max(0, S - 2 * (F - f)), hi = Math.min(S - 1, 2 * f + 1);
    for (let s = lo; s <= hi; s++) {
      let best = prev[s], b = 0;
      if (s >= 1 && prev[s - 1] > best) { best = prev[s - 1]; b = 1; }
      // 無音を飛ばして次の記号へ進めるのは、同じ記号が続かないときだけ
      if (s >= 2 && s % 2 === 1 && toks[(s - 1) >> 1].id !== toks[(s - 3) >> 1].id && prev[s - 2] > best) {
        best = prev[s - 2]; b = 2;
      }
      if (best <= NEG) continue;
      cur[s] = best + emit(f, s);
      back[f * S + s] = b;
    }
    [prev, cur] = [cur, prev];
  }
  let s = prev[S - 1] >= prev[S - 2] ? S - 1 : S - 2;
  const span = toks.map(() => ({ frame: -1, end: -1, p: 0 }));
  for (let f = F - 1; f >= 0; f--) {
    if (s % 2 === 1) {
      const k = (s - 1) >> 1;
      const p = Math.exp(lp[f * V + toks[k].id]);
      const sp = span[k];
      if (sp.end < 0) sp.end = f;
      sp.start = f;
      if (p >= sp.p) { sp.p = p; sp.frame = f; }
    }
    s -= back[f * S + s];
  }
  const out = phones.map(() => null);
  toks.forEach((t, k) => {
    const sp = span[k], o = out[t.pi];
    if (!o) out[t.pi] = { frame: sp.frame, start: sp.start, end: sp.end, p: sp.p };
    else { o.end = Math.max(o.end, sp.end); o.start = Math.min(o.start, sp.start); o.p = Math.min(o.p, sp.p); }
  });
  return out;
}

// ---------------------------------------------------------------- 音の特徴

// 母音：[開口度 0(狭)〜3(広), 舌の山 0(前)〜2(後), 唇 0(引く)〜1(突き出す), 鼻 0/1]
const N_ = TILDE;
export const VOWELS = {
  'i': [0, 0, 0, 0], 'y': [0, 0, 1, 0], 'u': [0, 2, 1, 0],
  'e': [1, 0, 0, 0], 'ø': [1, 0, 1, 0], 'o': [1, 2, 1, 0],
  'ə': [1.5, 0.6, 0.7, 0],
  'ɛ': [2, 0, 0, 0], 'œ': [2, 0, 1, 0], 'ɔ': [2, 2, 1, 0],
  'a': [3, 1, 0, 0], 'ɑ': [3, 2, 0, 0],
  ['ɛ' + N_]: [2.4, 0, 0, 1], ['œ' + N_]: [2.4, 0, 1, 1], ['ɑ' + N_]: [3, 2, 0.4, 1], ['ɔ' + N_]: [1.4, 2, 1, 1],
  // フランス語にない母音（モデルがまれに出す）
  'ɪ': [0.5, 0.3, 0, 0], 'ʊ': [0.5, 1.7, 0.8, 0], 'ʌ': [2.3, 1.6, 0, 0], 'ɐ': [2.7, 1, 0, 0],
  'ɒ': [3, 2, 1, 0], 'ɜ': [2, 1, 0, 0], 'ɨ': [0, 1, 0, 0],
  ['a' + N_]: [3, 1, 0, 1], ['o' + N_]: [1, 2, 1, 1], ['e' + N_]: [1.5, 0, 0, 1],
};

// 子音：[調音の場所 0(両唇)〜7(声門), 方法, 有声 0/1]
// 方法 … 0 閉鎖 / 1 摩擦 / 2 鼻音 / 3 側音 / 4 はじき・ふるえ / 5 半母音
export const CONSONANTS = {
  'p': [0, 0, 0], 'b': [0, 0, 1], 'm': [0, 2, 1], 'β': [0, 1, 1],
  'f': [1, 1, 0], 'v': [1, 1, 1],
  't': [2, 0, 0], 'd': [2, 0, 1], 'n': [2, 2, 1], 's': [2, 1, 0], 'z': [2, 1, 1], 'l': [2, 3, 1],
  'θ': [2, 1, 0], 'ð': [2, 1, 1], 'ɾ': [2, 4, 1], 'ɹ': [2, 4, 1], 'ɬ': [2, 3, 0],
  'ʃ': [3, 1, 0], 'ʒ': [3, 1, 1],
  'ɲ': [4, 2, 1], 'j': [4, 5, 1], 'ç': [4, 1, 0],
  'k': [5, 0, 0], 'ɡ': [5, 0, 1], 'ŋ': [5, 2, 1], 'x': [5, 1, 0], 'ɣ': [5, 1, 1], 'w': [5, 5, 1], 'ʍ': [5, 5, 0],
  'ʁ': [6, 1, 1],
  'h': [7, 1, 0], 'ʔ': [7, 0, 0],
};

export const isVowel = (k) => k in VOWELS;

// 2つの音のちがいの大きさ（0 同じ 〜 2 まったく別）。突き合わせの重みに使う。
export function distance(a, b) {
  if (a === b) return 0;
  const va = VOWELS[a], vb = VOWELS[b];
  if (va && vb) {
    return 0.35 + 0.3 * Math.abs(va[0] - vb[0]) / 3 + 0.3 * Math.abs(va[1] - vb[1]) / 2
      + 0.3 * Math.abs(va[2] - vb[2]) + 0.3 * Math.abs(va[3] - vb[3]);
  }
  const ca = CONSONANTS[a], cb = CONSONANTS[b];
  if (ca && cb) {
    return 0.35 + 0.45 * Math.min(1, Math.abs(ca[0] - cb[0]) / 3) + (ca[1] === cb[1] ? 0 : 0.35) + (ca[2] === cb[2] ? 0 : 0.2);
  }
  // 半母音と、それに近い狭い母音（ɥ=y と y・i・u、w と u、j と i）は近い音として扱う
  const glide = (c, v) => (c === 'j' && v === 'i') || (c === 'w' && v === 'u') || (c === 'w' && v === 'y') || (c === 'y' && v === 'w');
  if (glide(a, b) || glide(b, a)) return 0.6;
  return 2.2;
}

// ---------------------------------------------------------------- 突き合わせ

// お手本（target）と聞こえた音（heard）を、ちがいの小ささで対応づける。
// 返す値：[{ t: お手本の位置 or -1, h: 聞こえた音の位置 or -1 }]
export function alignPhones(target, heard) {
  const n = target.length, m = heard.length;
  const INS = 1, DEL = 1;
  const d = Array.from({ length: n + 1 }, () => new Float64Array(m + 1));
  const bt = Array.from({ length: n + 1 }, () => new Uint8Array(m + 1));
  for (let i = 1; i <= n; i++) { d[i][0] = i * DEL; bt[i][0] = 1; }
  for (let j = 1; j <= m; j++) { d[0][j] = j * INS; bt[0][j] = 2; }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const sub = d[i - 1][j - 1] + distance(target[i - 1].key, heard[j - 1].key);
      const del = d[i - 1][j] + DEL;
      const ins = d[i][j - 1] + INS;
      let best = sub, b = 0;
      if (del < best) { best = del; b = 1; }
      if (ins < best) { best = ins; b = 2; }
      d[i][j] = best; bt[i][j] = b;
    }
  }
  const pairs = [];
  let i = n, j = m;
  while (i > 0 || j > 0) {
    const b = bt[i][j];
    if (b === 0) { pairs.push({ t: i - 1, h: j - 1 }); i--; j--; }
    else if (b === 1) { pairs.push({ t: i - 1, h: -1 }); i--; }
    else { pairs.push({ t: -1, h: j - 1 }); j--; }
  }
  return pairs.reverse();
}

// ---------------------------------------------------------------- 確からしさの比べ方

const lae = (a, b) => { const m = a > b ? a : b; return m + Math.log1p(Math.exp(-Math.abs(a - b))); };

// 音としては数えない記号（空白、語の切れ目、長音や口蓋化のしるし）。まとめて「無音」として扱う。
const SKIP = ['[PAD]', '|', 'ː', 'ʲ', '1'];

// 採点の下ごしらえ：フレームごとに「無音」の確からしさをまとめておく
export function prepare(lp, F, V, vocab) {
  const skip = SKIP.map((t) => vocab.tok2id[t]).filter((x) => x !== undefined);
  const eb = new Float64Array(F);
  for (let f = 0; f < F; f++) {
    let s = -Infinity;
    for (const id of skip) s = lae(s, lp[f * V + id]);
    eb[f] = s;
  }
  return { lp, F, V, vocab, eb };
}

// 記号の列 ids が、この音声から出てくる確からしさ（対数）。
// フレームへの割り当て方をすべて足し合わせる（CTC の前向き計算）ので、区切りの位置の取りちがえに左右されない。
export function ctcScore(P, ids) {
  const { lp, F, V, eb } = P, N = ids.length, S = 2 * N + 1, NEG = -1e30;
  if (N === 0) { let s = 0; for (let f = 0; f < F; f++) s += eb[f]; return s; }
  if (F < N) return NEG;
  let a = new Float64Array(S).fill(NEG), b = new Float64Array(S).fill(NEG);
  a[0] = eb[0]; a[1] = lp[ids[0]];
  for (let f = 1; f < F; f++) {
    const o = f * V, e = eb[f];
    const lo = Math.max(0, S - 2 * (F - f)), hi = Math.min(S - 1, 2 * f + 1);
    for (let s = 0; s < lo; s++) b[s] = NEG;
    for (let s = lo; s <= hi; s++) {
      let x = a[s];
      if (s > 0 && a[s - 1] > NEG) x = x > NEG ? lae(x, a[s - 1]) : a[s - 1];
      if (s & 1) {
        const k = s >> 1;
        // 無音を飛ばして次の記号へ進めるのは、同じ記号が続かないときだけ
        if (k > 0 && ids[k] !== ids[k - 1] && a[s - 2] > NEG) x = x > NEG ? lae(x, a[s - 2]) : a[s - 2];
        b[s] = x > NEG ? x + lp[o + ids[k]] : NEG;
      } else b[s] = x > NEG ? x + e : NEG;
    }
    [a, b] = [b, a];
  }
  return lae(a[S - 1], a[S - 2]);
}

// ---------------------------------------------------------------- 判定

// 話し手や位置によってどちらにもなる音の組。課題がその区別を狙っていないかぎり、同じ音として扱う。
const LENIENT = [
  ['e', 'ɛ'], ['o', 'ɔ'], ['ø', 'œ'], ['ə', 'ø'], ['ə', 'œ'], ['a', 'ɑ'],
  ['œ' + N_, 'ɛ' + N_], ['ʁ', 'x'], ['ʁ', 'ɣ'], ['ɲ', 'n'],
];
const lenientSet = new Set(LENIENT.flatMap(([a, b]) => [a + '|' + b, b + '|' + a]));

export function sameSound(target, heard, strict) {
  if (target === heard) return true;
  if (!lenientSet.has(target + '|' + heard)) return false;
  return !(strict && strict.includes(target) && strict.includes(heard));
}

// お手本の音と比べる相手にする、フランス語の音の一覧
const ORALS = ['i', 'y', 'u', 'e', 'ø', 'o', 'ə', 'ɛ', 'œ', 'ɔ', 'a'];
const NASALS = ['ɛ' + N_, 'œ' + N_, 'ɑ' + N_, 'ɔ' + N_];
const CONS = ['p', 'b', 'm', 'f', 'v', 't', 'd', 'n', 's', 'z', 'l', 'ʃ', 'ʒ', 'ɲ', 'j', 'k', 'ɡ', 'w', 'ʁ'];
const INVENTORY = [...ORALS, ...NASALS, ...CONS];
const ORAL_OF = { ['ɑ' + N_]: 'a', ['ɔ' + N_]: 'ɔ', ['ɛ' + N_]: 'ɛ', ['œ' + N_]: 'œ' };
const toksOf = (key) => (key.endsWith(TILDE) ? [key.slice(0, -1), TILDE] : [key]);

const LIAISON = new Set(['z', 't', 'n']);
const SEC_PER_FRAME = 0.02;
export const frameToSec = (f) => f * SEC_PER_FRAME + 0.0125;

// しきい値。「お手本の音より、ほかの音のほうがどれだけ確からしいか」（対数の差）で決める。
//   ok 以下 … 合っている    ok〜sub … 惜しい    sub より上 … 別の音・抜け    ins より上 … 余計な音
// 値は、人が読んだ単語と文で誤検出と見逃しを数えて決めた（README の「確かめたこと」）。
export const TAU = { ok: 2, sub: 5, ins: 3, strict: 3 };

// 録音1回ぶんを判定する。
//   lp, F, V … 対数確率    vocab … 語彙    ipa … お手本の IPA
//   opts.strict … この課題で区別を求める音（例 ['e','ɛ']）  opts.focus … とくに見たい音  opts.tau … しきい値の上書き
// 返す値：{ phones: [...], extras: [...], heard: '…', score }
export function assess(lp, F, V, vocab, ipa, opts = {}) {
  const tau = { ...TAU, ...(opts.tau ?? {}) };
  const strict = (opts.strict ?? []).map((s) => parseIpa(s)[0].key);
  const focus = new Set((opts.focus ?? []).map((s) => parseIpa(s)[0].key));
  const target = parseIpa(ipa);
  const keys = target.map((t) => t.key);
  const P = prepare(lp, F, V, vocab);
  const idsOf = (ks) => {
    const out = [];
    for (const k of ks) for (const t of toksOf(k)) out.push(vocab.tok2id[t] ?? vocab.unk);
    return out;
  };
  const base = ctcScore(P, idsOf(keys));
  const heard = greedyDecode(lp, F, V, vocab);
  const fa = forcedAlign(lp, F, V, vocab, target);
  const mid = (tau.ok + tau.sub) / 2;

  const extras = [];
  const phones = target.map((t, i) => {
    const a = fa[i];
    const ph = {
      disp: t.disp, key: t.key, word: t.word, focus: focus.has(t.key), verdict: 'ok', heard: null,
      t0: frameToSec(Math.max(0, a.start ?? a.frame)), t1: frameToSec(Math.max(0, a.end)) + SEC_PER_FRAME,
      tPeak: frameToSec(Math.max(0, a.frame)),
    };
    // 比べる相手は、この音のあたりで少しでも気配のある音だけにしぼる
    const lo = a.frame < 0 ? 0 : Math.max(0, (a.start ?? a.frame) - 4), hi = a.frame < 0 ? F - 1 : Math.min(F - 1, a.end + 4);
    const present = (key) => {
      const id = vocab.tok2id[toksOf(key)[0]];
      if (id === undefined) return false;
      for (let f = lo; f <= hi; f++) if (lp[f * V + id] > -4.6) return true;   // 確からしさ 1% より上
      return false;
    };
    const cands = [];
    const tryIt = (repl, c) => {
      const seq = keys.slice(); seq.splice(i, 1, ...repl);
      cands.push({ ...c, llr: ctcScore(P, idsOf(seq)) - base });
    };
    for (const c of INVENTORY) if (c !== t.key && present(c)) tryIt([c], { heard: c });
    // 鼻母音のあとに n・m が付く言い方（「アン」）も相手に入れる
    if (t.key.endsWith(TILDE)) {
      for (const n of ['n', 'm']) {
        if (!present(n)) continue;
        tryIt([t.key, n], { heard: t.key, ins: n });
        tryIt([ORAL_OF[t.key], n], { heard: ORAL_OF[t.key], ins: n });
      }
    }
    tryIt([], { heard: null, del: true });
    cands.sort((x, y) => y.llr - x.llr);
    // 同じ音として扱う相手、落ちてよい ə は、誤りの相手に数えない
    const rival = cands.find((c) => !(c.del ? t.key === 'ə' : (!c.ins && sameSound(t.key, c.heard, strict))));
    ph.llr = rival ? rival.llr : -99;
    ph.p = 1 / (1 + Math.exp((ph.llr - mid) / 1.5));
    const isStrictRival = rival && !rival.del && !rival.ins && lenientSet.has(t.key + '|' + rival.heard);
    const okAt = isStrictRival ? Math.max(tau.ok, tau.strict) : tau.ok;
    const subAt = isStrictRival ? Math.max(tau.sub, tau.strict + (tau.sub - tau.ok)) : tau.sub;
    if (rival && ph.llr > okAt) {
      const hard = ph.llr > subAt;
      if (rival.del) { ph.verdict = hard ? 'miss' : 'close'; }
      else if (rival.ins) {
        if (rival.heard !== t.key) { ph.verdict = hard ? 'sub' : 'close'; ph.heard = rival.heard; }
        if (ph.llr > tau.ins) extras.push({ key: rival.ins, after: i, p: 1, t: ph.t1, llr: ph.llr });
      } else { ph.verdict = hard ? 'sub' : 'close'; ph.heard = rival.heard; }
    }
    return ph;
  });

  // 余計な音：そのまま読んだ結果のうち、お手本のどの音にも当たらなかったもの。
  // 足したほうが確からしいと確かめられたものだけを残す。
  let lastT = -1;
  for (const { t, h } of alignPhones(target, heard)) {
    if (t >= 0) { lastT = t; continue; }
    const x = heard[h];
    if (x.p < 0.5 || vocab.tok2id[toksOf(x.key)[0]] === undefined) continue;
    const prev = lastT >= 0 ? phones[lastT] : null;
    const next = phones[lastT + 1];
    const wordEnd = !next || (prev && next.word !== prev.word);
    // 語末の子音のあとの軽い ə は気にしない
    if ((x.key === 'ə' || x.key === 'ø' || x.key === 'œ') && prev && !isVowel(prev.key) && wordEnd) continue;
    // 語の切れ目で、次の語が母音で始まるときの z・t・n は、してもしなくてもよいリエゾンとして見逃す
    if (LIAISON.has(x.key) && prev && next && next.word !== prev.word && isVowel(next.key)) continue;
    if (extras.some((e) => e.after === lastT && e.key === x.key)) continue;
    const seq = keys.slice(); seq.splice(lastT + 1, 0, x.key);
    const llr = ctcScore(P, idsOf(seq)) - base;
    if (llr > tau.ins) extras.push({ key: x.key, after: lastT, p: x.p, t: frameToSec(x.frame), llr });
  }
  extras.sort((x, y) => x.after - y.after);

  let sum = 0;
  for (const ph of phones) { ph.score = ph.verdict === 'miss' ? 0 : ph.p; sum += ph.score; }
  const score = Math.max(0, Math.round(100 * (sum - 0.5 * extras.length) / Math.max(1, phones.length)));
  return { phones, extras, heard: heardToString(heard), heardPhones: heard, score };
}

// 同じ録音を、前に足す無音の長さを少し変えて聞き直した結果をまとめる。
// 短い発話では、こうした小さなちがいで判定が入れかわることがある。聞き直すたびに変わる判定はモデルの揺れとみなし、
// 音ごとに軽いほうを採る（どの回でも誤りと出た音だけが誤りになる）。余計な音も、どの回にも出たものだけを残す。
const SEVERITY = { ok: 0, close: 1, sub: 2, miss: 2 };
export function combine(results) {
  if (results.length === 1) return results[0];
  const first = results[0];
  const phones = first.phones.map((p0, i) => {
    let best = p0;
    for (const r of results) {
      const p = r.phones[i];
      if (SEVERITY[p.verdict] < SEVERITY[best.verdict] || (SEVERITY[p.verdict] === SEVERITY[best.verdict] && p.llr < best.llr)) best = p;
    }
    // 時刻は1回目のものにそろえる
    return { ...best, t0: p0.t0, t1: p0.t1, tPeak: p0.tPeak };
  });
  const extras = first.extras.filter((x) => results.every((r) => r.extras.some((y) => y.key === x.key && y.after === x.after)));
  let sum = 0;
  for (const p of phones) sum += p.score;
  const score = Math.max(0, Math.round(100 * (sum - 0.5 * extras.length) / Math.max(1, phones.length)));
  return { ...first, phones, extras, score };
}

export function heardToString(heard) {
  let s = '', w = 0;
  for (const h of heard) {
    if (h.word !== w) { s += ' '; w = h.word; }
    s += h.key;
  }
  return s.normalize('NFC');
}

// ---------------------------------------------------------------- 直し方

const sym = (k) => '[' + k.normalize('NFC') + ']';

// 決まった取りちがえには、決まった直し方を返す（お手本|聞こえた音）
const FIXED = {
  'ʁ|l': '舌先が上あごに触れて「ラ行」になっています。舌先は下の前歯の裏につけたまま動かさず、舌の奥を持ち上げて、うがいの手前のように息をこすらせてください。',
  'ʁ|ɾ': '舌先ではじく日本語の「ラ行」になっています。舌先は下の前歯の裏から離さず、のどの奥で息をこすらせます。',
  'ʁ|ɹ': '英語の r のように舌を丸めています。舌先は下の前歯の裏に置き、舌の奥と上あごの奥のすきまで音を作ります。',
  'ʁ|h': '息だけが出て、こすれる音になっていません。「ハー」と息を出しながら、舌の奥を少し持ち上げて声を乗せてください。',
  'ʁ|ɡ': 'のどの奥を閉じてしまい「グ」になっています。閉じきらず、すきまを残して息を流しつづけます。',
  'ʁ|k': 'のどの奥を閉じてしまっています。閉じきらず、すきまを残して息を流しつづけます。',
  'ʁ|w': '唇の丸めだけで済ませています。舌の奥を上あごの奥に近づけて、こすれる音を出してください。',
  'l|ʁ': '舌先が上がっていません。[l] は舌先を上の前歯の付け根にしっかり当て、舌の両脇から声を出します。',
  'l|ɾ': '舌先がはじいて「ラ行」になっています。舌先を上の前歯の付け根に押し当てたまま、離さずに声をのばしてください。',
  'l|n': '息が鼻に抜けています。舌先は同じ位置のまま、舌の両脇から口の外へ声を出します。',
  'l|d': '舌先で息を止めてしまっています。舌先は当てたまま、舌の両脇を開けて声を流します。',
  'v|b': '両唇を閉じて「バ行」になっています。上の前歯を下唇の内側に軽く当て、そのすきまから声を出しつづけます。',
  'v|f': '声が出ていません。上の前歯を下唇に当てたまま、のどを震わせてください。',
  'v|w': '唇を丸めただけになっています。上の前歯を下唇の内側に当てます。',
  'b|v': '唇が閉じきっていません。[b] は両唇をしっかり閉じてから開きます。',
  'b|p': '声が出るのが遅れています。唇を閉じているあいだから、のどを震わせておきます。',
  'd|t': '声が出るのが遅れています。舌先を当てているあいだから、のどを震わせておきます。',
  'ɡ|k': '声が出るのが遅れています。閉じているあいだから、のどを震わせておきます。',
  'f|h': '日本語の「フ」になっています。上の前歯を下唇の内側に当て、そのすきまから息を出します。',
  'f|v': '声が混じっています。息だけで出します。',
  's|ʃ': '「シ」になっています。舌先を下の前歯の裏につけ、唇を横に引いたまま鋭い息を出します。「スィ」のつもりで。',
  'z|ʒ': '「ジ」になっています。舌先を下の前歯の裏につけ、唇を横に引いて「ズィ」のつもりで。',
  'z|s': '声が出ていません。[s] の口のまま、のどを震わせます。',
  'z|d': '舌先が歯茎に触れて「ヅ」になっています。舌先はどこにも触れさせず、すきまを保ったまま声を出します。',
  'ʃ|s': '舌が前に出すぎています。唇を丸く突き出し、舌先を少し奥へ引きます。',
  'ʒ|ʃ': '声が出ていません。[ʃ] の口のまま、のどを震わせます。',
  'ʒ|z': '唇が横に引けています。唇を丸く突き出し、舌先を少し奥へ引きます。',
  'ʒ|d': '舌先が上あごに触れて「ヂ」になっています。舌先はどこにも触れさせず、息を流しつづけます。',
  't|ʃ': '「チ」になっています。舌先を上の前歯の裏に当て、[i] や [y] の前でも「ティ」「テュ」と破裂させます。',
  't|s': '「ツ」になっています。舌先を離すときに息をこすらせず、すぱっと離します。',
  'd|ʒ': '「ヂ」になっています。舌先を上の前歯の裏に当て、「ディ」「デュ」と破裂させます。',
  'd|z': '「ヅ」になっています。舌先を離すときに息をこすらせません。',
  'u|y': '日本語の「ウ」に近い音です。舌が前に寄っていて、唇も丸まりきっていません。唇を口笛のように強く突き出し、舌全体を奥へ引きます。',
  'u|ø': '日本語の「ウ」に近い音です。唇を強く突き出して小さな丸にし、舌全体を奥へ引きます。',
  'u|ə': '日本語の「ウ」に近い、あいまいな音です。唇を強く突き出して小さな丸にし、舌全体を奥へ引きます。',
  'u|œ': '唇の丸めがゆるく、口も開きすぎています。唇を強く突き出して小さな丸にし、舌全体を奥へ引きます。',
  'u|o': '口の開きが大きく [o] に聞こえます。唇をもっと小さくすぼめ、あごを上げます。',
  'y|w': '[ɥ] が [w] になっています。舌は「イ」の位置のまま、唇だけを強く突き出して、すぐ次の母音へ移ります。',
  'y|u': '舌が奥に引けて [u] になっています。舌先を下の前歯の裏につけ、「イ」の舌のまま唇だけを突き出します。',
  'y|i': '唇の突き出しが足りず [i] に聞こえます。舌はそのまま、唇を口笛のように小さく丸めて前へ出します。',
  'y|j': '唇の突き出しが足りず [j] に聞こえます。舌はそのまま、唇を小さく丸めて前へ出します。',
  'w|u': '[w] が独立した母音になっています。[u] の口から、止まらずに次の母音へ一息で滑らせます。',
  'w|v': '歯が唇に当たっています。唇を小さく丸めて突き出すだけにします。',
  'j|i': '[j] が独立した母音になっています。[i] の口から、止まらずに次の母音へ滑らせます。',
  'j|ʒ': '舌が上あごに近づきすぎてこすれています。「ヤ行」の出だしのように軽く。',
  'ɲ|n': '舌先で「ヌ」と言っています。舌の中ほどを上あごに広くつけて「ニャ行」のように。',
  'n|ŋ': '舌先が上がっていません。舌先を上の前歯の付け根にしっかり当てて [n] を出します。',
  'm|n': '唇が閉じていません。両唇をしっかり閉じます。',
  'p|b': '声が混じっています。息だけで破裂させます。',
  't|d': '声が混じっています。息だけで破裂させます。',
  'k|ɡ': '声が混じっています。息だけで破裂させます。',
};

// 母音のちがいを、舌・唇・開口度・鼻の順に言葉にする
function vowelAdvice(t, h) {
  const a = VOWELS[t], b = VOWELS[h];
  const parts = [];
  if (a[3] > b[3] + 0.5) parts.push('鼻に響いていません。口の形はそのまま、息を口と鼻の両方から同時に出します');
  if (b[3] > a[3] + 0.5) parts.push('鼻に抜けています。息を口だけから出します');
  if (a[2] - b[2] >= 0.5) parts.push('唇の突き出しが足りません。唇を両側から寄せて、前へ突き出します');
  if (b[2] - a[2] >= 0.5) parts.push('唇が丸まっています。唇を横に引きます');
  if (b[1] - a[1] >= 0.9) parts.push('舌が奥に引けています。舌先を下の前歯の裏につけ、舌の山を前に保ちます');
  if (a[1] - b[1] >= 0.9) parts.push('舌が前に出ています。舌全体を奥へ引きます');
  if (b[0] - a[0] >= 0.9) parts.push('口の開きが大きすぎます。あごを上げて、開きを小さくします');
  if (a[0] - b[0] >= 0.9) parts.push('口の開きが足りません。あごをもう一段下げます');
  if (!parts.length) parts.push('音色が少しずれています。お手本を聞き直して、口の形を保ったまま発音します');
  return parts.join('。') + '。';
}

// 音1つぶんの直し方。ph は assess の phones の要素。
export function advise(ph) {
  if (ph.verdict === 'ok') return '';
  const t = ph.key, h = ph.heard;
  if (!h) {
    if (t === 'ʁ') return sym(ph.disp) + ' が聞き取れませんでした。弱くても省かず、のどの奥で息をこすらせてください。';
    if (isVowel(t)) return sym(ph.disp) + ' が聞き取れませんでした。母音を1つぶん、はっきり出してください。';
    return sym(ph.disp) + ' が聞き取れませんでした。子音を省かず、はっきり出してください。';
  }
  // モデルは ɥ を y と書く。お手本が半母音や子音のところで聞こえた y は、ɥ として見せる
  const head = sym(ph.disp) + ' が ' + sym(h === 'y' && (ph.disp === 'ɥ' || !VOWELS[t]) ? 'ɥ' : h) + ' に聞こえました。';
  const fixed = FIXED[t + '|' + h];
  if (fixed) return head + fixed;
  if (VOWELS[t] && VOWELS[h]) return head + vowelAdvice(t, h);
  if (t === 'ʁ') return head + '舌先は下の前歯の裏につけたまま、舌の奥と上あごの奥のすきまで息をこすらせます。';
  if (VOWELS[t] && !VOWELS[h]) return head + '母音がつぶれています。口を開けて母音をはっきり出します。';
  if (!VOWELS[t] && VOWELS[h]) return head + '子音がはっきりしていません。';
  const a = CONSONANTS[t], b = CONSONANTS[h];
  if (a && b) {
    if (a[0] === b[0] && a[1] === b[1] && a[2] !== b[2]) return head + (a[2] ? 'のどを震わせて、声を乗せます。' : '声を乗せず、息だけで出します。');
    if (a[1] !== b[1]) return head + '音の作り方がちがいます。お手本を聞き直してください。';
    return head + '舌や唇の当てる場所がちがいます。お手本を聞き直してください。';
  }
  return head;
}

// 余計に入った音への一言。x は assess の extras の要素、phones は同じく phones。
export function adviseExtra(x, phones) {
  const prev = x.after >= 0 ? phones[x.after] : null;
  const k = sym(x.key);
  if (prev && prev.key.endsWith(TILDE) && (x.key === 'n' || x.key === 'm' || x.key === 'ŋ')) {
    return sym(prev.disp) + ' のあとに ' + k + ' が入っています。鼻母音のあいだ、舌先も唇もどこにも触れさせず、口を開けたまま終えます。';
  }
  if (isVowel(x.key) && prev && !isVowel(prev.key)) {
    return sym(prev.disp) + ' のあとに余計な母音 ' + k + ' が入っています。子音のあとに母音を足さず、子音だけで止めるか、すぐ次の音へ移ります。';
  }
  if (isVowel(x.key)) return '余計な母音 ' + k + ' が入っています。';
  if (prev && (prev.key === 'ʒ' || prev.key === 'z') ) return k + ' が入っています。';
  if ((x.key === 'd' || x.key === 't') && phones[x.after + 1] && ['ʒ', 'z', 'ʃ', 's'].includes(phones[x.after + 1].key)) {
    return sym(phones[x.after + 1].disp) + ' の前で舌先が上あごに触れ、' + k + ' が入っています。舌先を触れさせず、息を流しつづけます。';
  }
  return '余計な音 ' + k + ' が入っています。';
}

// ---------------------------------------------------------------- 口の形

// 母音ごとの、鏡で見える2点の目標。
//   lips … 唇の形の尺度（0 = いちばんすぼめて突き出した形、1 = いちばん横に引いた形）の許される範囲
//   open … 開きの尺度（0 = 閉じる、1 = いちばん大きく開けた形）の許される範囲
// 尺度は、最初の「口の形の登録」で測ったその人自身の3つの形を両端にして決める。
export const MOUTH = {
  'i': { lips: [0.55, 1.5], open: [0.0, 0.3], say: '唇を横に引く／開きはごく小さく' },
  'e': { lips: [0.5, 1.5], open: [0.08, 0.45], say: '唇を横に引く／開きは小さめ' },
  'ɛ': { lips: [0.45, 1.5], open: [0.2, 0.7], say: '唇を軽く横に引く／開きは大きめ' },
  'a': { lips: [0.3, 1.5], open: [0.4, 1.5], say: '唇に力を入れない／開きはいちばん大きく' },
  'y': { lips: [-0.5, 0.32], open: [0.0, 0.3], say: '唇を小さく丸めて突き出す／開きはごく小さく' },
  'ø': { lips: [-0.5, 0.42], open: [0.05, 0.45], say: '唇を丸めて突き出す／開きは小さめ' },
  'œ': { lips: [-0.5, 0.55], open: [0.2, 0.75], say: '唇を突き出して縦長に／開きは大きめ' },
  'ə': { lips: [-0.5, 0.65], open: [0.05, 0.6], say: '唇を軽く突き出す／力を抜いて短く' },
  'u': { lips: [-0.5, 0.3], open: [0.0, 0.3], say: '唇を強く突き出して小さな丸に／開きはごく小さく' },
  'o': { lips: [-0.5, 0.4], open: [0.05, 0.45], say: '唇を突き出して丸く／開きは小さめ' },
  'ɔ': { lips: [-0.5, 0.55], open: [0.2, 0.75], say: '唇を突き出して縦長に／開きは大きめ' },
  ['ɛ' + N_]: { lips: [0.45, 1.5], open: [0.2, 0.8], say: '唇を横に引く／開きは大きめ／鼻にも響かせる' },
  ['œ' + N_]: { lips: [-0.5, 0.6], open: [0.2, 0.8], say: '唇を突き出して縦長に／鼻にも響かせる' },
  ['ɑ' + N_]: { lips: [-0.5, 0.75], open: [0.35, 1.5], say: '縦長の丸／開きは大きく／鼻にも響かせる' },
  ['ɔ' + N_]: { lips: [-0.5, 0.4], open: [0.05, 0.5], say: '唇を突き出して小さな丸に／鼻にも響かせる' },
};

// 生の計測値（唇の幅・開き。どちらも両目の間隔で割った比）を、登録した3つの形で 0〜1 の尺度に直す
export function normalizeMouth(raw, calib) {
  const lips = (raw.width - calib.round) / Math.max(1e-6, calib.spread - calib.round);
  const open = (raw.open - calib.closed) / Math.max(1e-6, calib.wide - calib.closed);
  return { lips, open };
}

// 録音中に取りためた口の形（samples: [{ t, width, open }]、t は録音開始からの秒）から、
// 各母音が鳴っていた時刻の形を拾って、目標と比べる。
// 音と映像には多少のずれがあるので、母音の前後 margin 秒のなかで目標にいちばん近かった瞬間を採る。
export function assessMouth(phones, samples, calib, margin = 0.09) {
  if (!samples.length || !calib) return phones.map(() => null);
  return phones.map((ph) => {
    const goal = MOUTH[ph.key];
    if (!goal) return null;
    const t0 = Math.min(ph.t0, ph.tPeak) - margin, t1 = Math.max(ph.t1, ph.tPeak) + margin;
    const win = samples.filter((s) => s.t >= t0 && s.t <= t1);
    if (!win.length) return null;
    const miss = (v, [lo, hi]) => (v < lo ? lo - v : v > hi ? v - hi : 0);
    let best = null;
    for (const s of win) {
      const n = normalizeMouth(s, calib);
      const e = miss(n.lips, goal.lips) + miss(n.open, goal.open);
      if (!best || e < best.e) best = { e, ...n };
    }
    const lipsMiss = best.lips < goal.lips[0] ? 'spread-more' : best.lips > goal.lips[1] ? 'round-more' : null;
    const openMiss = best.open < goal.open[0] ? 'open-more' : best.open > goal.open[1] ? 'close-more' : null;
    return { lips: best.lips, open: best.open, lipsMiss, openMiss, ok: !lipsMiss && !openMiss };
  });
}

export function adviseMouth(ph, m) {
  if (!m || m.ok) return '';
  const parts = [];
  if (m.lipsMiss === 'round-more') parts.push('唇の幅がまだ広く、突き出しが足りません');
  if (m.lipsMiss === 'spread-more') parts.push('唇が横に引けていません');
  if (m.openMiss === 'open-more') parts.push('あごが下がりきっていません');
  if (m.openMiss === 'close-more') parts.push('口が開きすぎています');
  return '鏡で見ると、' + sym(ph.disp) + ' のとき、' + parts.join('。また、') + '。';
}
