# 音素認識モデルを ONNX に書き出し、8bit 量子化版も作る。
#   python export_onnx.py 出力フォルダ モデル名
# モデル名は、精密が bofenghuang/phonemizer-wav2vec2-ctc-french、軽量が Cnam-LMSSC/wav2vec2-french-phonemizer。
# できた model_q8.onnx を、精密は 40,000,000 バイト、軽量は 44,000,000 バイトごとに分けて model/ に置く（js/models.js の値と合わせる）。
import sys, io, os
import numpy as np, torch
from transformers import AutoModelForCTC

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
print("torch", torch.__version__)

model = AutoModelForCTC.from_pretrained(sys.argv[2]).eval()


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_values):
        return self.m(input_values).logits


x = torch.randn(1, 32000)
fp32 = os.path.join(out, "model_fp32.onnx")
torch.onnx.export(
    Wrap(model), (x,), fp32,
    input_names=["input_values"], output_names=["logits"],
    dynamic_axes={"input_values": {0: "batch", 1: "samples"}, "logits": {0: "batch", 1: "frames"}},
    opset_version=17, dynamo=False, do_constant_folding=True,
)
print("fp32", os.path.getsize(fp32))

from onnxruntime.quantization import quantize_dynamic, QuantType

q8 = os.path.join(out, "model_q8.onnx")
quantize_dynamic(fp32, q8, weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"])
print("q8", os.path.getsize(q8))
