// Prononciation の画面。
//   #/            … 課の一覧
//   #/l/<課>/<n>  … 課の n 番目の課題
//   #/libre       … 自由に話して、聞こえたままの発音記号を見る
import { GROUPS, LESSONS, lessonById, itemKey } from './data.js';
import { parseIpa, advise, adviseExtra, assessMouth, adviseMouth, MOUTH, normalizeMouth } from './core.js';
import { Recognizer } from './recognizer.js';
import { Recorder, decodeFile, playModel } from './audio.js';
import { MODELS, saveModel } from './models.js';
import { Mouth } from './mouth.js';

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const nfc = (s) => s.normalize('NFC');
// 文のなかの [発音記号] を、発音記号用の書体で出す（和文の書体だと鼻母音の波線がずれる）
const rich = (s) => esc(nfc(s)).replace(/\[[^\]\s]{1,4}\]/g, (m) => `<span class="ipa">${m}</span>`);
const PASS = 80;

const recognizer = new Recognizer();
const recorder = new Recorder();
const mouth = new Mouth();

const state = {
  rec: 'idle',          // idle / on / busy
  result: null,         // 直前の録音の結果
  note: '',             // 録音まわりの一言（失敗したときなど）
  libre: { ipa: '', heard: null, result: null },
  mirror: null,         // 鏡の目盛りに出している母音
};

// ---------------------------------------------------------------- 記録

const STORE = 'prononciation.progress';
let progress = {};
try { progress = JSON.parse(localStorage.getItem(STORE)) || {}; } catch { progress = {}; }
function saveBest(key, score, passed) {
  const old = progress[key];
  if (old && old.score >= score && (old.passed || !passed)) return;
  progress[key] = { score: Math.max(score, old ? old.score : 0), passed: passed || !!(old && old.passed) };
  try { localStorage.setItem(STORE, JSON.stringify(progress)); } catch { /* 保存できなくても続ける */ }
}
const passedCount = (lesson) => lesson.items.filter((it) => progress[itemKey(lesson, it)]?.passed).length;

// ---------------------------------------------------------------- 道順

function route() {
  const h = location.hash.replace(/^#\/?/, '').split('/');
  if (h[0] === 'l' && lessonById(h[1])) {
    const lesson = lessonById(h[1]);
    const idx = Math.min(lesson.items.length - 1, Math.max(0, (parseInt(h[2], 10) || 1) - 1));
    return { name: 'lesson', lesson, idx, item: lesson.items[idx] };
  }
  if (h[0] === 'libre') return { name: 'libre' };
  return { name: 'home' };
}
let current = route();

// ---------------------------------------------------------------- モデルの状態

recognizer.onState = (s, m) => {
  const el = $('model');
  if (s === 'loading') {
    el.hidden = false;
    const pct = Math.floor(100 * (m.loaded || 0) / (m.total || 1));
    el.textContent = m.stage === 'init' ? '音を聞き分けるモデルを準備しています…' : `音を聞き分けるモデルを読み込んでいます（${pct}%）`;
  } else if (s === 'ready') {
    el.hidden = true;
  } else if (s === 'error') {
    el.hidden = false;
    el.textContent = 'モデルを読み込めませんでした。通信を確かめて、ページを読み込み直してください。（' + (m.message || '') + '）';
  }
  if (current.name === 'home') render();
};
// 前に読み込んだことがあれば、開いたときに黙って読み込んでおく
(async () => {
  try { if (await caches.has('prononciation-model-' + recognizer.spec.version)) recognizer.load().catch(() => {}); } catch { /* 無視 */ }
})();

// ---------------------------------------------------------------- 画面

function render() {
  current = route();
  const app = $('app');
  if (current.name === 'lesson') app.innerHTML = viewLesson(current);
  else if (current.name === 'libre') app.innerHTML = viewLibre();
  else app.innerHTML = viewHome();
  syncMirrorGoal();
}

function viewHome() {
  const modelLine = recognizer.state === 'ready'
    ? '<p class="ok">音を聞き分けるモデルは準備できています。</p>'
    : recognizer.state === 'loading'
      ? '<p>モデルを読み込んでいます。そのまま課を開いてかまいません。</p>'
      : `<p>はじめに、音を聞き分けるモデル（約${recognizer.spec.mb}MB）を読み込みます。2回目からは、この端末に保存したものを使うので待ちません。</p><p><button class="btn" data-act="load">いま読み込んでおく</button></p>`;
  const models = Object.entries(MODELS).map(([id, m]) => `<button class="chip${id === recognizer.model ? ' on' : ''}" data-model="${id}">${m.label}（約${m.mb}MB）</button>`).join('');
  const groups = GROUPS.map((g) => {
    const rows = LESSONS.filter((l) => l.group === g.id).map((l) => {
      const done = passedCount(l);
      return `<a class="lesson" href="#/l/${l.id}/1">
        <span class="sym ipa">${esc(nfc(l.sym))}</span>
        <span class="what"><b>${rich(l.title)}</b><small>${rich(l.lead)}</small></span>
        <span class="count${done === l.items.length ? ' full' : ''}">${done} / ${l.items.length}</span>
      </a>`;
    }).join('');
    return `<section class="group"><h2>${esc(g.title)}</h2><p class="gnote">${esc(g.note)}</p>${rows}</section>`;
  }).join('');
  return `
    <p class="lead">声に出したフランス語を音素の単位で聞き分け、お手本のどの音がどうずれたかを示します。カメラを使えば、唇の形と口の開きも母音ごとに確かめられます。</p>
    <div class="prep">${modelLine}
      <p class="models">聞き分けのモデル ${models}</p>
      <p class="gnote">精密は聞き分けが確かで、パソコン向きです。軽量は読み込みが速くスマートフォンでも動きますが、短い語や、é と è のように近い音の判定が甘くなります。</p>
    </div>
    ${groups}
    <section class="group">
      <h2>自由に話す</h2>
      <a class="lesson" href="#/libre">
        <span class="sym ipa">/ … /</span>
        <span class="what"><b>聞こえたままを発音記号で見る</b><small>好きな語や文を言うと、フランス語話者の耳にどう届くかを発音記号で返します。</small></span>
        <span class="count"></span>
      </a>
    </section>`;
}

function recordControls() {
  const label = state.rec === 'on' ? '止める' : state.rec === 'busy' ? '聞き分けています…' : '録音する';
  return `<button class="go${state.rec === 'on' ? ' live' : ''}" data-act="rec" ${state.rec === 'busy' ? 'disabled' : ''}>${label}</button>
    <span class="level${state.rec === 'on' ? '' : ' off'}"><i id="level"></i></span>`;
}

function viewLesson({ lesson, idx, item }) {
  const chips = lesson.items.map((it, i) => {
    const p = progress[itemKey(lesson, it)];
    return `<a class="chip${i === idx ? ' on' : ''}${p?.passed ? ' done' : ''}" href="#/l/${lesson.id}/${i + 1}" title="${esc(it.fr)}">${i + 1}</a>`;
  }).join('');
  const best = progress[itemKey(lesson, item)];
  return `
    <p class="back"><a href="#/">一覧へ戻る</a></p>
    <h2 class="ltitle"><span class="ipa">${esc(nfc(lesson.sym))}</span>${rich(lesson.title)}</h2>
    <p class="lead">${rich(lesson.lead)}</p>
    <dl class="points">
      <dt>舌</dt><dd>${rich(lesson.points.tongue)}</dd>
      <dt>唇</dt><dd>${rich(lesson.points.lips)}</dd>
      <dt>開き</dt><dd>${rich(lesson.points.open)}</dd>
    </dl>
    <p class="trap"><b>つまずきやすいところ</b>${rich(lesson.trap)}</p>

    <nav class="items">${chips}</nav>
    <section class="card">
      <p class="fr" lang="fr">${esc(item.fr)}</p>
      <p class="target ipa">/ ${esc(nfc(item.ipa))} /</p>
      <p class="ja">${rich(item.ja)}${best ? `<span class="best">これまでの最高 ${best.score} 点</span>` : ''}</p>
      <div class="row">
        <button class="btn" data-act="listen">お手本を聞く</button>
        <button class="btn" data-act="listenSlow">ゆっくり聞く</button>
        ${recordControls()}
      </div>
      ${state.note ? `<p class="note warn">${esc(state.note)}</p>` : ''}
      ${state.result ? viewResult(state.result, lesson, idx) : '<p class="note">録音するを押して発音すると、話し終えたところで自動的に止まります。スペースキーでも録音できます。</p>'}
    </section>`;
}

function phoneCells(a) {
  const cells = [];
  const extraAt = (i) => a.extras.filter((x) => x.after === i).map((x) => `<span class="ph extra"><b class="ipa">${esc(nfc(x.key))}</b><small>余計</small></span>`).join('');
  let html = extraAt(-1), word = 0, open = false;
  a.phones.forEach((p, i) => {
    if (!open || p.word !== word) { if (open) html += '</span>'; html += '<span class="w">'; open = true; word = p.word; }
    const heard = p.verdict === 'ok' ? '' : p.heard ? nfc(p.heard === 'y' && p.disp === 'ɥ' ? 'ɥ' : p.heard) : '—';
    html += `<span class="ph ${p.verdict}${p.focus ? ' focus' : ''}"><b class="ipa">${esc(nfc(p.disp))}</b><small class="ipa">${esc(heard)}</small></span>`;
    html += extraAt(i);
  });
  if (open) html += '</span>';
  cells.push(html);
  return cells.join('');
}

function viewResult(r, lesson, idx) {
  const a = r.a;
  const bad = a.phones.filter((p) => p.verdict !== 'ok');
  bad.sort((x, y) => (y.focus - x.focus) || (x.score - y.score));
  const lines = bad.map((p) => `<li class="${p.verdict}">${rich(advise(p))}</li>`)
    .concat(a.extras.map((x) => `<li class="sub">${rich(adviseExtra(x, a.phones))}</li>`));
  let mouthHtml = '';
  if (r.mouth) {
    const ms = a.phones.map((p, i) => ({ p, m: r.mouth[i] })).filter((x) => x.m);
    const off = ms.filter((x) => !x.m.ok);
    if (!ms.length) mouthHtml = '<p class="note">録音のあいだ、顔が映っていませんでした。</p>';
    else if (!off.length) mouthHtml = `<p class="mouthok">鏡で見た唇の形と口の開きは、${ms.length > 1 ? 'どの母音でも' : ''}目標の範囲に入っていました。</p>`;
    else mouthHtml = `<ul class="advice mouth">${off.map((x) => `<li>${rich(adviseMouth(x.p, x.m))}</li>`).join('')}</ul>`;
  } else if (mouth.on && !mouth.calib) {
    mouthHtml = '<p class="note">口の形を登録すると、母音ごとに唇と開きも確かめます。</p>';
  }
  const verdict = r.passed ? '合格です' : a.score >= PASS ? 'あと一歩です' : 'もう一度';
  const next = lesson && idx < lesson.items.length - 1 ? `<a class="btn" href="#/l/${lesson.id}/${idx + 2}">次へ</a>` : '';
  return `
    <div class="result">
      <p class="score"><b>${a.score}</b><span>点</span><em class="${r.passed ? 'pass' : ''}">${verdict}</em></p>
      <div class="phones${lines.length ? '' : ' clean'}">${phoneCells(a)}</div>
      <p class="heard">聞こえた音 <span class="ipa">/ ${esc(nfc(a.heard) || '…')} /</span></p>
      ${lines.length ? `<ul class="advice">${lines.join('')}</ul>` : '<p class="allok">どの音も、お手本どおりに聞き取れました。</p>'}
      ${mouthHtml}
      <div class="row">
        <button class="btn" data-act="replay">自分の声を聞く</button>
        ${lesson ? '<button class="btn" data-act="listen">お手本と比べる</button>' : ''}
        ${next}
      </div>
    </div>`;
}

function viewLibre() {
  const L = state.libre;
  return `
    <p class="back"><a href="#/">一覧へ戻る</a></p>
    <h2 class="ltitle">自由に話す</h2>
    <p class="lead">好きな語や文を言ってください。モデルが聞き取った音を、そのまま発音記号で返します。綴りを当てにいかないので、発音したとおりにしか出ません。</p>
    <section class="card">
      <label class="field">比べたい発音記号があれば（空でもかまいません）
        <input id="libreIpa" class="ipa" type="text" value="${esc(L.ipa)}" placeholder="ʒə sɥi ʒapɔnɛ" autocomplete="off" spellcheck="false">
      </label>
      <div class="row">
        ${recordControls()}
        <label class="btn file">録音したファイルを開く<input id="file" type="file" accept="audio/*" hidden></label>
      </div>
      ${state.note ? `<p class="note warn">${esc(state.note)}</p>` : ''}
      ${L.result ? viewResult(L.result, null, 0) : L.heard != null ? `<div class="result"><p class="heard big">聞こえた音 <span class="ipa">/ ${esc(nfc(L.heard) || '…')} /</span></p><div class="row"><button class="btn" data-act="replay">自分の声を聞く</button></div></div>` : ''}
    </section>`;
}

// ---------------------------------------------------------------- 録音して判定する

let lastUrl = null;

async function startRecording() {
  state.note = '';
  try { await recorder.start(); } catch (e) {
    state.note = 'マイクを使えませんでした。ブラウザのアドレス欄から、このページにマイクを許可してください。';
    return render();
  }
  recognizer.load().catch(() => {});
  if (mouth.on) mouth.startBuffer();
  state.rec = 'on'; state.result = null; state.libre.result = null; state.libre.heard = null;
  render();
}

async function finishRecording() {
  if (state.rec !== 'on') return;
  const take = recorder.stop();
  const frames = mouth.takeBuffer();
  if (!take) { state.rec = 'idle'; state.note = '声が聞き取れませんでした。マイクに近づいて、もう一度お願いします。'; return render(); }
  await judge(take, frames);
}

async function judge(take, frames) {
  state.rec = 'busy'; state.note = ''; render();
  if (lastUrl) URL.revokeObjectURL(lastUrl);
  lastUrl = take.url;
  try {
    if (current.name === 'libre') {
      const ipa = ($('libreIpa')?.value ?? state.libre.ipa).trim();
      state.libre.ipa = ipa;
      if (ipa) state.libre.result = await assessTake(take, frames, ipa, {});
      else state.libre.heard = (await recognizer.transcribe(take.samples)).heard;
    } else if (current.name === 'lesson') {
      const { lesson, item } = current;
      const r = await assessTake(take, frames, item.ipa, { strict: lesson.strict, focus: lesson.focus });
      state.result = r;
      saveBest(itemKey(lesson, item), r.a.score, r.passed);
    }
  } catch (e) {
    state.note = '判定できませんでした。（' + (e.message || e) + '）';
  }
  state.rec = 'idle';
  render();
}

async function assessTake(take, frames, ipa, opts) {
  const a = await recognizer.assess(take.samples, ipa, opts);
  let m = null;
  if (take.t0 != null && mouth.calib && mouth.on) {
    const samples = frames.map((s) => ({ t: (s.t - take.t0) / 1000, width: s.width, open: s.open }));
    m = assessMouth(a.phones, samples, mouth.calib, 0.12);
  }
  const focusBad = a.phones.some((p) => p.focus && (p.verdict === 'sub' || p.verdict === 'miss'));
  return { a, mouth: m, passed: a.score >= PASS && !focusBad };
}

recorder.onAutoStop = () => { state.rec = 'on'; finishRecording(); };
recorder.onLevel = (rms) => { const el = $('level'); if (el) el.style.width = Math.min(100, Math.round(rms * 500)) + '%'; };

// お手本は、課題ごとに作っておいた音声ファイル（audio/課のid-番号.mp3）を鳴らす
async function listen(rate = 1) {
  if (current.name !== 'lesson') return;
  const url = new URL(`../audio/${current.lesson.id}-${String(current.idx + 1).padStart(2, '0')}.mp3`, import.meta.url).href;
  if (await playModel(url, rate)) return;
  state.note = 'お手本の音声を鳴らせませんでした。通信を確かめて、もう一度押してください。';
  render();
}

// ---------------------------------------------------------------- 鏡

const cam = { calibStep: -1, shots: [] };
const STEPS = [
  { key: 'spread', text: '「イー」と言うつもりで、唇を思いきり横に引いてください。歯は軽く合わせたままで。' },
  { key: 'round', text: '口笛を吹くつもりで、唇をできるだけ小さくすぼめ、前に突き出してください。' },
  { key: 'wide', text: 'あくびをするように、口を縦に大きく開けてください。' },
];

// いまの課題に出てくる母音を、鏡の目標の候補にする
function mirrorChoices() {
  if (current.name !== 'lesson') return [];
  const keys = [];
  for (const p of parseIpa(current.item.ipa)) if (MOUTH[p.key] && !keys.some((k) => k.key === p.key)) keys.push({ key: p.key, disp: p.disp === 'ɥ' ? 'y' : p.disp });
  return keys;
}

function syncMirrorGoal() {
  const choices = mirrorChoices();
  if (current.name === 'lesson') {
    const want = parseIpa(current.lesson.mirror)[0].key;
    if (!choices.some((c) => c.key === state.mirror)) state.mirror = choices.some((c) => c.key === want) ? want : (choices[0]?.key ?? want);
  }
  const g = state.mirror && MOUTH[state.mirror];
  $('goal').innerHTML = g ? `<b class="ipa">[${esc(nfc(state.mirror))}]</b> ${esc(g.say)}` : '';
  $('goalChips').innerHTML = choices.length > 1
    ? choices.map((c) => `<button class="chip${c.key === state.mirror ? ' on' : ''}" data-goal="${esc(c.key)}"><span class="ipa">${esc(nfc(c.disp))}</span></button>`).join('') : '';
  const zone = (el, range) => {
    if (!g || !mouth.calib) { el.hidden = true; return; }
    const lo = Math.max(0, range[0]), hi = Math.min(1, range[1]);
    el.hidden = false; el.style.left = lo * 100 + '%'; el.style.width = Math.max(0, hi - lo) * 100 + '%';
  };
  zone($('zoneLips'), g ? g.lips : [0, 1]);
  zone($('zoneOpen'), g ? g.open : [0, 1]);
  $('calibStart').hidden = !mouth.on || cam.calibStep >= 0;
  $('calibStart').textContent = mouth.calib ? '口の形を登録し直す' : '口の形を登録する';
}

mouth.onSample = (s) => {
  const face = $('face');
  if (!s) { face.textContent = '顔が映っていません。正面から、明るいところで映してください。'; $('markLips').hidden = $('markOpen').hidden = true; return; }
  if (!mouth.calib) { face.textContent = '目盛りを使うには、はじめに口の形を登録します（20秒ほど）。'; $('markLips').hidden = $('markOpen').hidden = true; return; }
  face.textContent = '';
  const n = normalizeMouth(s, mouth.calib), g = state.mirror && MOUTH[state.mirror];
  const put = (el, v, range) => {
    el.hidden = false;
    el.style.left = Math.max(0, Math.min(1, v)) * 100 + '%';
    el.classList.toggle('in', !!range && v >= range[0] && v <= range[1]);
  };
  put($('markLips'), n.lips, g && g.lips);
  put($('markOpen'), n.open, g && g.open);
};

async function toggleCamera() {
  const btn = $('camToggle');
  if (mouth.on) {
    mouth.close();
    document.querySelector('.glass').hidden = true; $('meters').hidden = true; $('calib').hidden = true; cam.calibStep = -1;
    $('camNote').hidden = false; btn.textContent = 'カメラを使う';
    return syncMirrorGoal();
  }
  btn.disabled = true; btn.textContent = 'カメラを準備しています…';
  try {
    document.querySelector('.glass').hidden = false;
    await mouth.open($('cam'));
    $('meters').hidden = false; $('camNote').hidden = true; btn.textContent = 'カメラを止める';
  } catch (e) {
    document.querySelector('.glass').hidden = true;
    $('camNote').hidden = false;
    $('camNote').textContent = 'カメラを使えませんでした。ブラウザのアドレス欄から、このページにカメラを許可してください。';
    btn.textContent = 'カメラを使う';
  }
  btn.disabled = false;
  syncMirrorGoal();
}

function showCalibStep() {
  const i = cam.calibStep;
  $('calib').hidden = i < 0;
  $('calibStart').hidden = i >= 0 || !mouth.on;
  if (i < 0) return;
  $('calibStep').textContent = `口の形の登録　${i + 1} / ${STEPS.length}`;
  $('calibText').textContent = STEPS[i].text;
  $('calibGo').disabled = false;
}

async function calibShot() {
  $('calibGo').disabled = true; $('calibNote').textContent = 'そのまま動かさずに…';
  const v = await mouth.hold(0.8);
  if (!v) { $('calibNote').textContent = '顔が映っていませんでした。もう一度お願いします。'; $('calibGo').disabled = false; return; }
  cam.shots[cam.calibStep] = v;
  $('calibNote').textContent = '';
  if (++cam.calibStep < STEPS.length) return showCalibStep();
  const [spread, round, wide] = cam.shots;
  cam.calibStep = -1;
  if (spread.width - round.width < 0.05 || wide.open < 0.15) {
    $('calibNote').textContent = '3つの形のちがいがうまく測れませんでした。顔を正面に向け、形を大げさに作って、もう一度登録してください。';
    $('calib').hidden = false; $('calibStep').textContent = ''; $('calibText').textContent = ''; $('calibGo').disabled = false;
    cam.calibStep = 0; cam.shots = [];
    return showCalibStep();
  }
  mouth.saveCalib({ spread: spread.width, round: round.width, wide: wide.open });
  showCalibStep();
  syncMirrorGoal();
}

// ---------------------------------------------------------------- 操作

document.addEventListener('click', (e) => {
  const goal = e.target.closest('[data-goal]');
  if (goal) { state.mirror = goal.dataset.goal; return syncMirrorGoal(); }
  const pick = e.target.closest('[data-model]');
  // モデルを替えたら、読み込み直して新しいほうで始める
  if (pick) { if (pick.dataset.model !== recognizer.model) { saveModel(pick.dataset.model); location.reload(); } return; }
  const t = e.target.closest('[data-act]');
  if (!t) return;
  const act = t.dataset.act;
  if (act === 'rec') state.rec === 'on' ? finishRecording() : state.rec === 'idle' && startRecording();
  else if (act === 'listen') listen();
  else if (act === 'listenSlow') listen(0.7);
  else if (act === 'replay') { if (lastUrl) new Audio(lastUrl).play(); }
  else if (act === 'load') { recognizer.load().catch(() => {}); render(); }
});
document.addEventListener('change', async (e) => {
  if (e.target.id !== 'file' || !e.target.files[0]) return;
  try { await judge(await decodeFile(await e.target.files[0].arrayBuffer()), []); }
  catch { state.note = 'この音声ファイルは読めませんでした。'; state.rec = 'idle'; render(); }
});
document.addEventListener('input', (e) => { if (e.target.id === 'libreIpa') state.libre.ipa = e.target.value; });
document.addEventListener('keydown', (e) => {
  // ボタンの上でのスペースは、そのボタンを押す操作に任せる
  if (e.target.closest('input, textarea, select, button, a') || e.metaKey || e.ctrlKey || e.altKey) return;
  if (current.name === 'home') return;
  if (e.code === 'Space') { e.preventDefault(); state.rec === 'on' ? finishRecording() : state.rec === 'idle' && startRecording(); }
  else if (current.name === 'lesson' && e.key === 'ArrowRight' && current.idx < current.lesson.items.length - 1) location.hash = `#/l/${current.lesson.id}/${current.idx + 2}`;
  else if (current.name === 'lesson' && e.key === 'ArrowLeft' && current.idx > 0) location.hash = `#/l/${current.lesson.id}/${current.idx}`;
});
$('camToggle').addEventListener('click', toggleCamera);
$('calibStart').addEventListener('click', () => { cam.calibStep = 0; cam.shots = []; $('calibNote').textContent = ''; showCalibStep(); });
$('calibGo').addEventListener('click', calibShot);
$('calibCancel').addEventListener('click', () => { cam.calibStep = -1; showCalibStep(); });

window.addEventListener('hashchange', () => {
  if (state.rec === 'on') { recorder.stop(); mouth.takeBuffer(); }
  state.rec = state.rec === 'busy' ? 'busy' : 'idle';
  state.result = null; state.note = '';
  render();
  window.scrollTo(0, 0);
});

// 開発用：音声ファイルの URL を、録音と同じ道筋で判定する（test/ から使う）
window.prononciation = {
  state, recognizer, mouth,
  judgeUrl: async (url) => { await judge(await decodeFile(await (await fetch(url)).arrayBuffer()), []); return current.name === 'libre' ? state.libre : state.result; },
};

render();
