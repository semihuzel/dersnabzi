"""Birden fazla modelin bozulmalara karşı dayanıklılığını aynı test setinde karşılaştırır.

Kullanım:
    python compare_robustness.py --data ../data/ferplus.npz --out ../results \\
        --model "FER+ (standart artırma)=../results_ferplus/best.pt" \\
        --model "FER+ (dayanıklı artırma)=../results_ferplus_robust/best.pt"
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import EmotionCNN

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", action="append", required=True, help="ad=yol")
args = ap.parse_args()

# analysis.py'deki bozulma tanımlarını yeniden kullan
sys.argv = ["analysis.py", "--ckpt", args.model[0].split("=", 1)[1], "--data", args.data, "--out", "/tmp"]
src = open(Path(__file__).with_name("analysis.py")).read()
ns = {}
exec(src.split("CORR = {")[0].split("# ---------------- Dayanıklılık ----------------")[1], {"torch": torch, "np": np, "F": torch.nn.functional}, ns)
ns_g = {"torch": torch, "np": np, "F": torch.nn.functional, **ns}
exec("CORR = {" + src.split("CORR = {")[1].split("rob = {}")[0], ns_g)
CORR = ns_g["CORR"]

d = np.load(args.data)
x = torch.from_numpy(d["x_test"]).float().unsqueeze(1) / 255.0
y = d["y_test"]
torch.manual_seed(0)

res = {}
for spec in args.model:
    name, path = spec.split("=", 1)
    net = EmotionCNN(); net.load_state_dict(torch.load(path, map_location="cpu")); net.eval()
    res[name] = {}
    with torch.no_grad():
        for cname, fn in CORR.items():
            torch.manual_seed(0)
            p = torch.cat([net((fn(x[i:i + 512]) - 0.5) / 0.5).argmax(1) for i in range(0, len(x), 512)]).numpy()
            res[name][cname] = float((p == y).mean())
    print(name, {k: round(v * 100, 1) for k, v in res[name].items()})

names = list(CORR)
fig, ax = plt.subplots(figsize=(11, 4.6))
cols = ["#9AA3AD", "#1F3B8C", "#C2362B"]
h = 0.8 / len(res)
for j, (mname, r) in enumerate(res.items()):
    vals = [r[n] * 100 for n in names][::-1]
    pos = np.arange(len(names)) + (j - (len(res) - 1) / 2) * h
    ax.barh(pos, vals, height=h, color=cols[j % 3], label=mname)
    for p_, v in zip(pos, vals):
        ax.text(v + 0.4, p_, f"{v:.0f}", va="center", fontsize=8.5)
ax.set_yticks(np.arange(len(names)), names[::-1])
ax.set_xlim(0, 90)
ax.set_xlabel("Test doğruluğu (%)")
ax.legend(frameon=False, loc="lower right")
ax.set_title("Dayanıklı eğitimin etkisi (aynı test seti)", fontweight="bold")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#DCE4EE")
fig.tight_layout()
out = Path(args.out)
fig.savefig(out / "robustness_comparison.png", dpi=150)
json.dump(res, open(out / "robustness_comparison.json", "w"), indent=1, ensure_ascii=False)
