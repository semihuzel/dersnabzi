"""Ablasyon deneylerinin sonuçlarını tablo ve grafik olarak toplar.

Her deney aynı ayarlarla (FER2013, 10 epoch) yalnızca tek bir teknik kapatılarak eğitildi.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("../ablation")
names = {"full": "Tam model", "no_aug": "Veri artırma yok", "no_weights": "Sınıf ağırlığı yok", "no_ls": "Etiket yumuşatma yok"}
rows = []
for key, label in names.items():
    m = json.load(open(root / key / "metrics.json"))
    rows.append({"deney": label, "dogruluk": m["test_accuracy"], "makro_f1": m["test_macro_f1"],
                 "igrenme_f1": m["report"]["igrenme"]["f1-score"]})
json.dump(rows, open(root / "ablation.json", "w"), indent=1, ensure_ascii=False)
for r in rows:
    print(f"{r['deney']:24s} acc {r['dogruluk'] * 100:.1f}  macroF1 {r['makro_f1'] * 100:.1f}  igrenmeF1 {r['igrenme_f1'] * 100:.1f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
labels = [r["deney"] for r in rows]
for a, key, title, col in [(ax[0], "dogruluk", "Test doğruluğu (%)", "#1F3B8C"), (ax[1], "makro_f1", "Makro F1 (%)", "#C2362B")]:
    vals = [r[key] * 100 for r in rows]
    a.barh(labels[::-1], vals[::-1], color=[col if i == len(vals) - 1 else "#9AA3AD" for i in range(len(vals))])
    for i, v in enumerate(vals[::-1]):
        a.text(v + 0.3, i, f"{v:.1f}".replace(".", ","), va="center", fontsize=10)
    a.set_xlim(min(vals) - 8, max(vals) + 4)
    a.set_title(title, fontweight="bold")
    for s in ["top", "right"]: a.spines[s].set_visible(False)
    a.grid(axis="x", color="#DCE4EE")
fig.suptitle("Ablasyon: her tekniğin katkısı (FER2013, 10 epoch)", fontweight="bold")
fig.tight_layout()
fig.savefig(root / "ablation.png", dpi=150)
