"""best.pt -> ONNX (fp32) + ONNX int8 (tarayici icin), ve ONNX Runtime ile test dogrulugu.

Kullanim:
    python export.py --ckpt ../results/best.pt --data ../data/fer2013.npz --out ../results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.preprocess import quant_pre_process

from model import EmotionCNN, ExportWrapper

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="../results/best.pt")
ap.add_argument("--data", default="../data/fer2013.npz")
ap.add_argument("--out", default="../results")
ap.add_argument("--width", type=int, default=32)
args = ap.parse_args()
out = Path(args.out)

net = EmotionCNN(width=args.width)
net.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
wrapper = ExportWrapper(net).eval()
fp32 = out / "derscan_emotion_fp32.onnx"
torch.onnx.export(wrapper, torch.rand(1, 1, 48, 48), fp32, input_names=["image"], output_names=["probs"],
                  dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}}, opset_version=17, dynamo=False)

pre = out / "_pre.onnx"
quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
int8 = out / "derscan_emotion.onnx"
quantize_dynamic(str(pre), str(int8), weight_type=QuantType.QUInt8)
pre.unlink()

d = np.load(args.data)
x = (d["x_test"].astype(np.float32) / 255.0)[:, None]
y = d["y_test"]
res = {}
for name, path in [("fp32", fp32), ("int8", int8)]:
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    p = np.concatenate([s.run(None, {"image": x[i:i + 512]})[0] for i in range(0, len(x), 512)])
    res[name] = {"accuracy": float((p.argmax(1) == y).mean()), "size_mb": path.stat().st_size / 1e6}
    print(name, res[name])
json.dump(res, open(out / "onnx_check.json", "w"), indent=1)
