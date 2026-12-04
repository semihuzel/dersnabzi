"""Egitim egrileri ve karisiklik matrisi gorsellerini uretir (README ve sunum icin)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EMO_TR = ["Kızgın", "İğrenme", "Korku", "Mutlu", "Üzgün", "Şaşkın", "Nötr"]
INK, RED, GRAPHITE, GRID = "#1F3B8C", "#C2362B", "#2F343A", "#DCE4EE"

res = Path(sys.argv[1] if len(sys.argv) > 1 else "../results")
h = json.load(open(res / "history.json"))
m = json.load(open(res / "metrics.json"))
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRAPHITE, "axes.labelcolor": GRAPHITE,
                     "xtick.color": GRAPHITE, "ytick.color": GRAPHITE, "axes.spines.top": False,
                     "axes.spines.right": False})

ep = [r["epoch"] for r in h]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ep, [r["train_loss"] for r in h], color=GRAPHITE, lw=2)
ax[0].set(title="Eğitim kaybı", xlabel="Epoch")
ax[1].plot(ep, [r["train_acc"] * 100 for r in h], color=GRAPHITE, lw=2, label="Eğitim (artırılmış veri)")
ax[1].plot(ep, [r["val_acc"] * 100 for r in h], color=INK, lw=2, label="Doğrulama")
ax[1].plot(ep, [r["val_f1"] * 100 for r in h], color=RED, lw=2, ls="--", label="Doğrulama makro F1")
ax[1].set(title="Doğruluk (%)", xlabel="Epoch")
ax[1].legend(frameon=False)
for a in ax:
    a.grid(color=GRID)
fig.tight_layout()
fig.savefig(res / "training_curves.png", dpi=160)

cm = np.array(m["confusion_matrix"], dtype=float)
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.6))
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center",
                color="white" if cmn[i, j] > 0.5 else GRAPHITE, fontsize=10)
ax.set_xticks(range(7), EMO_TR, rotation=40, ha="right")
ax.set_yticks(range(7), EMO_TR)
ax.set(xlabel="Tahmin", ylabel="Gerçek",
       title=f"Karışıklık matrisi (%, test)  doğruluk %{m['test_accuracy'] * 100:.1f}".replace(".", ","))
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(res / "confusion_matrix.png", dpi=160)

rep = m["report"]
keys = ["kizgin", "igrenme", "korku", "mutlu", "uzgun", "saskin", "notr"]
fig, ax = plt.subplots(figsize=(8, 3.6))
f1 = [rep[k]["f1-score"] * 100 for k in keys]
ax.bar(EMO_TR, f1, color=[RED if v < 50 else INK for v in f1])
for i, v in enumerate(f1):
    ax.text(i, v + 1, f"{v:.0f}", ha="center", color=GRAPHITE)
ax.set(title="Sınıf bazında F1 skoru (test)", ylim=(0, 100))
ax.grid(axis="y", color=GRID)
fig.tight_layout()
fig.savefig(res / "per_class_f1.png", dpi=160)
print("gorseller kaydedildi:", res)
