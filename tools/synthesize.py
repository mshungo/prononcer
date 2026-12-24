# お手本の音声を Piper（piper-tts 1.9.2）で合成する。
#   python synthesize.py 出力フォルダ 声のファイル.onnx 長さ 雑音 雑音幅 [語尾] < 「名前<TAB>文」の一覧
# 声は fr_FR-siwis-medium（rhasspy/piper-voices）。長さ 0.9〜1.45、雑音 0.5〜0.85 で何通りも作り、
# アプリ自身の判定（精密モデル、頭の無音を変えた3回）がどれも満点に近いものだけを選んで audio/ に入れた。
# 2語を並べる課題（côte, cote など）は、1語ずつ作って 0.45 秒あけてつないでいる。
import sys, os, wave
sys.stdin.reconfigure(encoding="utf-8"); sys.stdout.reconfigure(encoding="utf-8")
from piper_tts.voice import PiperVoice
from piper_tts.config import SynthesisConfig
out, voice, scale, noise, noisew = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
suffix = sys.argv[6] if len(sys.argv) > 6 else ""
spk = None
v = PiperVoice.load(voice)
cfg = SynthesisConfig(length_scale=scale, noise_scale=noise, noise_w_scale=noisew, speaker_id=spk)
os.makedirs(out, exist_ok=True)
for line in sys.stdin:
    line = line.rstrip("\n")
    if not line: continue
    name, text = line.split("\t")[:2]
    if suffix and not text.rstrip().endswith((".", "!", "?")): text = text + suffix
    with wave.open(os.path.join(out, name + ".wav"), "wb") as w:
        v.synthesize_wav(text, w, syn_config=cfg)
print("done", out)
