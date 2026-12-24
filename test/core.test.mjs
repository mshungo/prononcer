// 判定コードの試験。モデルは使わず、作りものの出力で確かめる。
//   node --test test/core.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { buildVocab, parseIpa, logSoftmax, greedyDecode, forcedAlign, assess, combine, prepare, ctcScore, advise, adviseExtra, VOWELS, CONSONANTS, MOUTH, assessMouth, adviseMouth, sameSound } from '../js/core.js';
import { MODELS } from '../js/models.js';
import { LESSONS, GROUPS } from '../js/data.js';
import { resample, trimSilence, encodeWav, decodeWav } from '../js/dsp.js';

const vocab = buildVocab(JSON.parse(fs.readFileSync(new URL('../model/vocab.json', import.meta.url), 'utf8')));
const V = vocab.id2tok.length + 2;

// 「この順にこの記号が聞こえた」という出力を作る。記号のあいだには無音を2コマずつ入れる。
function fake(tokens, p = 0.95) {
  const frames = [vocab.blank, vocab.blank];
  for (const t of tokens) frames.push(t === ' ' ? vocab.word : vocab.tok2id[t], vocab.blank, vocab.blank);
  const F = frames.length;
  const logits = new Float32Array(F * V).fill(Math.log((1 - p) / (V - 1)));
  frames.forEach((id, f) => { logits[f * V + id] = Math.log(p); });
  return { lp: logSoftmax(logits, F, V), F, V };
}
const heardAs = (s) => { const out = []; for (const ch of s.normalize('NFD')) out.push(ch); return out; };
const run = (said, target, opts) => { const { lp, F } = fake(heardAs(said)); return assess(lp, F, V, vocab, target, opts); };
const marks = (a) => a.phones.map((p) => p.verdict).join(' ');

test('発音記号を音素に分ける', () => {
  const p = parseIpa('ʒə sɥi blɑ̃');
  assert.deepEqual(p.map((x) => x.disp.normalize('NFC')), ['ʒ', 'ə', 's', 'ɥ', 'i', 'b', 'l', 'ɑ̃']);
  assert.equal(p[3].key, 'y');                       // ɥ はモデルでは y
  assert.deepEqual(p[7].toks, ['ɑ', '\u0303']);      // 鼻母音は2記号
  assert.deepEqual(p.map((x) => x.word), [0, 0, 1, 1, 1, 2, 2, 2]);
});

test('お手本どおりなら満点に近い', () => {
  const a = run('ty a vy la lyn', 'ty a vy la lyn');
  assert.ok(a.phones.every((p) => p.verdict === 'ok'));
  assert.ok(a.score >= 95, 'score ' + a.score);
  assert.equal(a.extras.length, 0);
});

test('[y] を [u] と言うと、その音だけがまちがいになり、舌の直し方が出る', () => {
  const a = run('tu', 'ty', { focus: ['y'] });
  assert.equal(marks(a), 'ok sub');
  assert.equal(a.phones[1].heard, 'u');
  assert.ok(a.phones[1].focus);
  assert.match(advise(a.phones[1]), /舌が奥に引けて/);
});

test('[ʁ] が [l] になったら「ラ行」の注意が出る', () => {
  const a = run('li', 'ʁi');
  assert.equal(a.phones[0].verdict, 'sub');
  assert.match(advise(a.phones[0]), /ラ行/);
});

test('鼻母音のあとに n が入ると、余計な音として拾う', () => {
  const a = run('bɔ̃n', 'bɔ̃');
  assert.ok(a.phones.every((p) => p.verdict === 'ok'));
  assert.equal(a.extras.length, 1);
  assert.match(adviseExtra(a.extras[0], a.phones), /鼻母音のあいだ/);
});

test('子音のあとに母音を足すと、余計な母音として拾う（語末の軽い ə は見逃す）', () => {
  const a = run('avɛku', 'avɛk');
  assert.equal(a.extras.length, 1);
  assert.match(adviseExtra(a.extras[0], a.phones), /余計な母音/);
  assert.equal(run('avɛkə', 'avɛk').extras.length, 0);
  assert.equal(run('tabulu', 'tabl').extras.length, 2);
});

test('音が抜けると miss になる。ただし ə は抜けてよい', () => {
  assert.equal(marks(run('pati', 'paʁti')), 'ok ok miss ok ok');
  assert.equal(marks(run('pti', 'pəti')), 'ok ok ok ok');
});

test('揺れのある組は同じ音として扱い、課が区別を求めるときだけ分ける', () => {
  assert.equal(marks(run('lɛ', 'le')), 'ok ok');
  assert.equal(marks(run('lɛ', 'le', { strict: ['e', 'ɛ'] })), 'ok sub');
  assert.ok(sameSound('œ\u0303', 'ɛ\u0303'));
  assert.ok(!sameSound('ɑ\u0303', 'ɔ\u0303'));
});

// フレームごとに「どの記号がどれだけ確からしいか」を指定して出力を作る（残りは無音に配る）
function mix(frames) {
  const F = frames.length;
  const probs = new Float32Array(F * V).fill(1e-4);
  frames.forEach((fr, f) => {
    let rest = 1;
    for (const [tok, p] of Object.entries(fr)) { probs[f * V + vocab.tok2id[tok]] = p; rest -= p; }
    probs[f * V + vocab.blank] = Math.max(1e-4, rest);
  });
  return { lp: logSoftmax(probs.map(Math.log), F, V), F, V };
}
const silence = {};

test('確からしさの比べ方：お手本の列のほうが、1音ちがう列より確からしい', () => {
  const { lp, F } = fake(heardAs('ty'));
  const P = prepare(lp, F, V, vocab);
  const ids = (s) => [...s].map((c) => vocab.tok2id[c]);
  assert.ok(ctcScore(P, ids('ty')) > ctcScore(P, ids('tu')) + 5);
  assert.ok(ctcScore(P, ids('ty')) > ctcScore(P, ids('t')) + 5);
  assert.ok(ctcScore(P, ids('ty')) > ctcScore(P, ids('tyu')) + 5);
});

test('相手の音がわずかに優勢なくらいでは誤りにしない。はっきり優勢なら「惜しい」、圧倒的なら「別の音」', () => {
  const said = (y, u) => { const { lp, F } = mix([silence, { t: 0.95 }, silence, { y, u }, silence]); return assess(lp, F, V, vocab, 'ty').phones[1]; };
  assert.equal(said(0.4, 0.55).verdict, 'ok');       // 差は 0.3 ほど
  assert.equal(said(0.04, 0.9).verdict, 'close');    // 差は 3 ほど
  const far = said(0.001, 0.99);                      // 差は 7 ほど
  assert.equal(far.verdict, 'sub');
  assert.equal(far.heard, 'u');
});

test('区別を求める組（é と è など）は、差がはっきりしたときだけ指摘する', () => {
  const said = (e, eh) => { const { lp, F } = mix([silence, { l: 0.95 }, silence, { e, 'ɛ': eh }, silence]); return assess(lp, F, V, vocab, 'le', { strict: ['e', 'ɛ'] }).phones[1]; };
  assert.equal(said(0.1, 0.85).verdict, 'ok');       // 差は 2 ほど：母語話者でもよく出る揺れ
  assert.notEqual(said(0.005, 0.98).verdict, 'ok');  // 差は 5 ほど
});

test('聞き直しのたびに変わる判定は採らず、どの回でも誤りと出た音だけを誤りにする', () => {
  const ok = run('ty', 'ty'), bad = run('tu', 'ty');
  assert.equal(marks(combine([bad, ok, bad])), 'ok ok');
  assert.equal(marks(combine([bad, bad, bad])), 'ok sub');
  const extra = run('bɔ̃n', 'bɔ̃'), clean = run('bɔ̃', 'bɔ̃');
  assert.equal(combine([extra, clean, extra]).extras.length, 0);
  assert.equal(combine([extra, extra]).extras.length, 1);
  assert.ok(combine([bad, ok]).score > bad.score);
});

test('発音記号の中の強勢・連結のしるしや句読点は読みとばす', () => {
  assert.equal(parseIpa('le-z ɑ̃fˈɑ̃, ʃˈɑ̃t.').map((p) => p.disp.normalize('NFC')).join(''), 'lezɑ̃fɑ̃ʃɑ̃t');
});

test('してもしなくてもよいリエゾンは減点しない', () => {
  const a = run('lez ɑ̃fɑ̃z ɔ̃', 'lez ɑ̃fɑ̃ ɔ̃');
  assert.equal(a.extras.length, 0);
});

test('強制アライメントは、音の順に時刻を割り当てる', () => {
  const { lp, F } = fake(heardAs('bɔ̃ʒuʁ'));
  const fa = forcedAlign(lp, F, V, vocab, parseIpa('bɔ̃ʒuʁ'));
  for (let i = 1; i < fa.length; i++) assert.ok(fa[i].frame > fa[i - 1].frame);
  assert.ok(fa.every((x) => x.p > 0.9));
  assert.equal(greedyDecode(lp, F, V, vocab).map((h) => h.key).join('').normalize('NFC'), 'bɔ̃ʒuʁ');
});

test('口の形：唇の幅が広いままの [y] は「突き出しが足りない」', () => {
  const a = run('ty', 'ty');
  const calib = { spread: 0.7, round: 0.4, wide: 0.5, closed: 0 };
  const at = a.phones[1].tPeak;
  const spread = assessMouth(a.phones, [{ t: at, width: 0.66, open: 0.05 }], calib);
  assert.equal(spread[0], null);                     // 子音は見ない
  assert.equal(spread[1].lipsMiss, 'round-more');
  assert.match(adviseMouth(a.phones[1], spread[1]), /突き出しが足りません/);
  const round = assessMouth(a.phones, [{ t: at, width: 0.43, open: 0.05 }], calib);
  assert.ok(round[1].ok);
});

test('練習の中身：発音記号がすべて、どちらのモデルの語彙にも収まり、音の表にも載っている', () => {
  const vocabs = Object.values(MODELS).map((m) => buildVocab(JSON.parse(fs.readFileSync(new URL('../model/' + m.vocab, import.meta.url), 'utf8'))));
  const groups = new Set(GROUPS.map((g) => g.id));
  const seen = new Set();
  for (const l of LESSONS) {
    assert.ok(groups.has(l.group), l.id);
    assert.ok(!seen.has(l.id), '課の id が重なっている ' + l.id); seen.add(l.id);
    assert.ok(MOUTH[parseIpa(l.mirror)[0].key], l.id + ' の mirror');
    for (const s of [...l.focus, ...(l.strict ?? [])]) assert.ok(parseIpa(s).length === 1, l.id + ' ' + s);
    const keys = new Set();
    for (const it of l.items) {
      assert.ok(it.fr && it.ipa && it.ja, l.id);
      assert.ok(!keys.has(it.ipa), l.id + ' に同じ課題が2つある ' + it.ipa); keys.add(it.ipa);
      assert.ok(parseIpa(it.ipa).length >= 2, `${l.id} 「${it.fr}」 は1音だけ`);
      for (const p of parseIpa(it.ipa)) {
        for (const t of p.toks) for (const v of vocabs) assert.ok(t in v.tok2id, `${l.id} 「${it.fr}」 の ${t} が語彙にない`);
        assert.ok(p.key in VOWELS || p.key in CONSONANTS, `${l.id} 「${it.fr}」 の ${p.key} が音の表にない`);
      }
    }
  }
});

test('お手本の音声：どの課題にも音声ファイルがあり、作ったときの語と発音記号が今の課題と合っている', () => {
  const index = JSON.parse(fs.readFileSync(new URL('../audio/index.json', import.meta.url), 'utf8'));
  let n = 0;
  for (const l of LESSONS) {
    l.items.forEach((it, i) => {
      const key = l.id + '-' + String(i + 1).padStart(2, '0');
      assert.ok(fs.existsSync(new URL('../audio/' + key + '.mp3', import.meta.url)), key + '.mp3 がない');
      assert.equal(index[key]?.fr, it.fr, key + ' の音声は別の語で作ってある');
      assert.equal(index[key]?.ipa, it.ipa, key + ' の音声は別の発音記号で作ってある');
      n++;
    });
  }
  assert.equal(Object.keys(index).length, n);
});

test('モデルの分割ファイル：大きさの合計が、読み込み側の想定と合っている', () => {
  for (const m of Object.values(MODELS)) {
    const count = Math.ceil(m.bytes / m.partBytes);
    let total = 0;
    for (let i = 0; i < count; i++) total += fs.statSync(new URL('../model/' + m.prefix + String(i).padStart(2, '0'), import.meta.url)).size;
    assert.equal(total, m.bytes, m.label);
  }
});

test('音の下ごしらえ：周波数の変換・無音の切り落とし・WAV の往復', () => {
  const rate = 48000, n = rate;                       // 1秒。まんなかの 0.4 秒だけ 440Hz
  const x = new Float32Array(n);
  for (let i = Math.floor(0.3 * rate); i < Math.floor(0.7 * rate); i++) x[i] = 0.5 * Math.sin(2 * Math.PI * 440 * i / rate);
  const y = resample(x, rate, 16000);
  assert.equal(y.length, 16000);
  let cross = 0;
  for (let i = 4801; i < 11200; i++) if (y[i - 1] < 0 && y[i] >= 0) cross++;
  assert.ok(Math.abs(cross - 176) <= 2, '440Hz が保たれていない: ' + cross);
  const cut = trimSilence(x, rate, 0.1);
  assert.ok(Math.abs(cut.offset - 0.2) < 0.03 && Math.abs(cut.samples.length / rate - 0.6) < 0.05);
  assert.equal(trimSilence(new Float32Array(rate), rate), null);
  const back = decodeWav(encodeWav(y, 16000));
  assert.equal(back.rate, 16000);
  assert.ok(Math.abs(back.samples[6000] - y[6000]) < 1e-3);
});
