# 音素認識モデルについて

どちらのモデルも、元のモデルを ONNX に書き出し、行列積の重みを 8bit に量子化して、いくつかのファイルに分けたものです。順につなげると1つの ONNX ファイルに戻ります。変換の手順は `tools/export_onnx.py` にあります。大きさと分け方は `js/models.js` の値と合わせてあります。

## 精密：`precis-q8.part00`〜`part08`、`vocab-precis.json`

- 元のモデル：bofenghuang/phonemizer-wav2vec2-ctc-french <https://huggingface.co/bofenghuang/phonemizer-wav2vec2-ctc-french>
- 作者：Bofeng Huang。LeBenchmark/wav2vec2-FR-7K-large を Common Voice のフランス語で調整したもの
- ライセンス：MIT
- つなげた大きさ：355,156,113 バイト（40,000,000 バイトごとに9分割）
- SHA-256：`0c442fb3c97ad5c4f566f50ec73fc2507f64951ebba7872ee4675747bb1287ee`

## 軽量：`phonemes-q8.part00`〜`part02`、`vocab.json`

- 元のモデル：Cnam-LMSSC/wav2vec2-french-phonemizer <https://huggingface.co/Cnam-LMSSC/wav2vec2-french-phonemizer>
- 作者：Malo Olivier, Julien Hauret, Éric Bavu（Cnam / LMSSC）、2023年、doi:10.57967/hf/1339
- ライセンス：MIT
- つなげた大きさ：122,011,040 バイト（44,000,000 バイトごとに3分割）
- SHA-256：`5454904dbb8810849a3bbb47be8dea5d75d24bbb096540199d18d10117d24a3b`

## MIT ライセンスの文面

元のリポジトリにはライセンスの種類（MIT）だけが書かれていて、文面のファイルはありません。以下は MIT ライセンスの標準の文面で、著作権者は精密が Bofeng Huang、軽量が Malo Olivier, Julien Hauret, Éric Bavu（Cnam / LMSSC）です。

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
