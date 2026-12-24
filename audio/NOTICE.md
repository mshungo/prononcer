# お手本の音声について

`課のid-番号.mp3`（番号は課の中での順、1から）が、その課題のお手本です。モノラル・22.05kHz・64kbps の MP3 で、213 個あります。`index.json` は、それぞれの音声をどの語・どの発音記号で作ったかの控えで、課題を書き換えたのに音声を作り直していないときに試験（`test/core.test.mjs`）が気づけるようにしてあります。

## 作り方

人の録音ではなく、合成音声です。

- 合成：Piper（piper-tts 1.9.2）、声は fr_FR-siwis-medium <https://huggingface.co/rhasspy/piper-voices>
- 声のもと：SIWIS French Speech Synthesis Database（Junichi Yamagishi, Pierre-Edouard Honnet, Philip Garner, Alexandros Lazaridis、CC BY 4.0）<https://datashare.is.ed.ac.uk/handle/10283/2353>

合成は短い語をよく言いそこなうので、話す速さとゆらぎの設定を変えて1題につき数十通り作り、このアプリの判定（精密モデル、頭の無音を変えた3回）がどれも「指摘なし」になったものの中から選びました。2語を並べる課題のうち、まとめて合成するとうまくいかなかったもの（côte, cote など9題）は、1語ずつ作って 0.45 秒あけてつないでいます。手順は `tools/synthesize.py` を見てください。

できあがった MP3 をもう一度判定にかけた結果は、精密モデルで 213 個すべて合格です。ただし avant-08（thé, taie）は、3回の聞き直しのうち1回で余計な [ʁ] が出ます（3回そろわないので、アプリの判定では指摘になりません）。
