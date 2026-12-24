// 音素認識モデルの一覧。画面（recognizer.js）と別スレッド（worker.js）の両方から読む。
//   precis … 大きいモデル。聞き分けが確かで、パソコン向け。
//   leger  … 小さいモデル。記憶域の少ない端末（スマートフォンなど）向け。精度は一段落ちる。
// どちらも model/NOTICE.md に出どころを書いてある。
export const MODELS = {
  precis: { version: 'precis-q8-1', prefix: 'precis-q8.part', partBytes: 40000000, bytes: 355156113, vocab: 'vocab-precis.json', label: '精密', mb: 355 },
  leger: { version: 'q8-1', prefix: 'phonemes-q8.part', partBytes: 44000000, bytes: 122011040, vocab: 'vocab.json', label: '軽量', mb: 122 },
};

const KEY = 'prononciation.model';

// 使うモデルを決める。自分で選んだことがあればそれを、なければ端末を見て決める。
export function pickModel() {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved && MODELS[saved]) return saved;
  } catch { /* 保存を読めなくても続ける */ }
  const mobile = navigator.userAgentData ? navigator.userAgentData.mobile : /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
  const small = navigator.deviceMemory !== undefined && navigator.deviceMemory < 8;
  return mobile || small ? 'leger' : 'precis';
}

export function saveModel(id) {
  try { localStorage.setItem(KEY, id); } catch { /* 保存できなくても続ける */ }
}
