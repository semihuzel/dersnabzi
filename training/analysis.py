"""Modelin açıklanabilirliği ve dayanıklılığı.

1) Grad-CAM: model karar verirken yüzün hangi bölgelerine bakıyor?
   - gradcam_examples.png: her sınıftan doğru sınıflandırılmış bir test örneği ve ısı haritası
   - gradcam_class_average.png: her sınıf için, o sınıfın doğru tahmin edilen tüm test
     görüntülerindeki ısı haritalarının ortalaması (sınıfın ortalama yüzü üzerinde)
2) Dayanıklılık: gerçek kamera koşullarını taklit eden bozulmalarda test doğruluğu
   - robustness.png + robustness.json

Kullanım:
    python analysis.py --ckpt ../results/best.pt --data ../data/fer2013.npz --out ../results
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model import EmotionCNN

EMO_TR = ["Kızgın", "İğrenme", "Korku", "Mutlu", "Üzgün", "Şaşkın", "Nötr"]
INK, RED, GRAPHITE, GRID = "#1F3B8C", "#C2362B", "#2F343A", "#DCE4EE"

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="../results/best.pt")
ap.add_argument("--data", default="../data/fer2013.npz")
ap.add_argument("--out", default="../results")
args = ap.parse_args()
out = Path(args.out)
torch.manual_seed(0)
np.random.seed(0)

net = EmotionCNN()
net.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
net.eval()
d = np.load(args.data)
xte = torch.from_numpy(d["x_test"]).float().unsqueeze(1) / 255.0
yte = d["y_test"]
norm = lambda x: (x - 0.5) / 0.5

plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRAPHITE, "text.color": GRAPHITE,
                     "axes.labelcolor": GRAPHITE, "xtick.color": GRAPHITE, "ytick.color": GRAPHITE})

# ---------------- Grad-CAM ----------------
# Hedef katman: son evrişim bloğundaki ikinci Conv'un ReLU çıktısı (6x6 çözünürlük, havuzlamadan önce)
for m in net.modules():
    if isinstance(m, torch.nn.ReLU):
        m.inplace = False
target = net.features[3][5]
acts, grads = {}, {}


def _fwd(m, i, o):
    acts["a"] = o
    if o.requires_grad:
        o.register_hook(lambda g: grads.__setitem__("g", g))


target.register_forward_hook(_fwd)


def gradcam(x, cls):
    x = x.clone().requires_grad_(False)
    logits = net(norm(x))
    net.zero_grad()
    logits[torch.arange(len(x)), cls].sum().backward()
    a, g = acts["a"], grads["g"]
    w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(48, 48), mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
    return cam.detach().numpy(), logits.softmax(1).detach().numpy()


with torch.no_grad():
    probs = torch.cat([net(norm(xte[i:i + 512])).softmax(1) for i in range(0, len(xte), 512)]).numpy()
pred = probs.argmax(1)
correct = pred == yte

# Örnekler: her sınıftan, doğru ve yüksek güvenle tahmin edilmiş bir görüntü
fig, axes = plt.subplots(2, 7, figsize=(14, 4.6))
for c in range(7):
    idx = np.where(correct & (yte == c))[0]
    i = idx[np.argsort(-probs[idx, c])[min(3, len(idx) - 1)]]
    cam, _ = gradcam(xte[i:i + 1], torch.tensor([c]))
    img = xte[i, 0].numpy()
    axes[0, c].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0, c].set_title(EMO_TR[c], fontsize=13, fontweight="bold")
    axes[1, c].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[1, c].imshow(cam[0], cmap="inferno", alpha=0.55, vmin=0, vmax=1)
    axes[1, c].set_xlabel(f"güven %{probs[i, c] * 100:.0f}", fontsize=10)
for a in axes.ravel():
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
axes[0, 0].set_ylabel("Görüntü", fontsize=11)
axes[1, 0].set_ylabel("Grad-CAM", fontsize=11)
fig.suptitle("Model karar verirken yüzün neresine bakıyor?", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(out / "gradcam_examples.png", dpi=150)
plt.close(fig)

# Sınıf ortalaması: doğru tahmin edilen tüm görüntülerin ısı haritası ortalaması
fig, axes = plt.subplots(1, 7, figsize=(14, 2.7))
avg_maps = {}
for c in range(7):
    idx = np.where(correct & (yte == c))[0]
    cams = []
    for j in range(0, len(idx), 128):
        b = idx[j:j + 128]
        cm, _ = gradcam(xte[b], torch.full((len(b),), c))
        cams.append(cm)
    cam = np.concatenate(cams).mean(0)
    cam = cam / cam.max()
    avg_maps[c] = cam
    mean_face = xte[idx, 0].numpy().mean(0)
    axes[c].imshow(mean_face, cmap="gray")
    axes[c].imshow(cam, cmap="inferno", alpha=0.6, vmin=0, vmax=1)
    axes[c].set_title(f"{EMO_TR[c]} (n={len(idx)})", fontsize=11)
    axes[c].set_xticks([]); axes[c].set_yticks([])
    for s in axes[c].spines.values(): s.set_visible(False)
fig.suptitle("Sınıf başına ortalama ısı haritası (doğru tahmin edilen tüm test görüntüleri)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(out / "gradcam_class_average.png", dpi=150)
plt.close(fig)

# Bölge payları: ısının ne kadarı göz/kaş bandında, ne kadarı ağız bandında?
regions = {}
for c, cam in avg_maps.items():
    tot = cam.sum()
    regions[EMO_TR[c]] = {
        "goz_kas_bolgesi": float(cam[10:24].sum() / tot),   # yaklaşık kaş ve gözler
        "agiz_bolgesi": float(cam[30:44].sum() / tot),      # yaklaşık ağız ve çene
    }

# ---------------- Dayanıklılık ----------------
def blur(x, sigma=1.2):
    k = torch.arange(-3, 4).float()
    k = torch.exp(-(k ** 2) / (2 * sigma ** 2)); k = k / k.sum()
    x = F.conv2d(F.pad(x, (3, 3, 0, 0), mode="replicate"), k.view(1, 1, 1, 7))
    return F.conv2d(F.pad(x, (0, 0, 3, 3), mode="replicate"), k.view(1, 1, 7, 1))


def rotate(x, deg):
    t = np.deg2rad(deg)
    theta = torch.tensor([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0]], dtype=torch.float32)
    grid = F.affine_grid(theta.expand(len(x), 2, 3), x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def lowres(x, s=16):
    return F.interpolate(F.interpolate(x, size=(s, s), mode="area"), size=(48, 48), mode="bilinear", align_corners=False)


def occlude_mouth(x):
    x = x.clone(); x[:, :, 32:46, 10:38] = 0.5; return x


CORR = {
    "Temiz": lambda x: x,
    "Karanlık (×0,4)": lambda x: x * 0.4,
    "Aşırı ışık": lambda x: (x * 1.4 + 0.25).clamp(0, 1),
    "Düşük kontrast": lambda x: (x - 0.5) * 0.4 + 0.5,
    "Bulanık": blur,
    "Gürültü (σ=0,08)": lambda x: (x + 0.08 * torch.randn_like(x)).clamp(0, 1),
    "Düşük çözünürlük (16 px)": lowres,
    "Döndürme 20°": lambda x: rotate(x, 20),
    "Ağız kapalı (maske)": occlude_mouth,
}
rob = {}
with torch.no_grad():
    for name, fn in CORR.items():
        p = torch.cat([net(norm(fn(xte[i:i + 512]))).argmax(1) for i in range(0, len(xte), 512)]).numpy()
        rob[name] = float((p == yte).mean())
        print(f"{name:28s} {rob[name] * 100:.1f}")

fig, ax = plt.subplots(figsize=(10, 4.2))
names = list(rob)
vals = [rob[n] * 100 for n in names]
cols = [INK if n == "Temiz" else (RED if v < rob["Temiz"] * 100 - 10 else "#6A727C") for n, v in zip(names, vals)]
ax.barh(names[::-1], vals[::-1], color=cols[::-1])
for i, v in enumerate(vals[::-1]):
    ax.text(v + 0.6, i, f"%{v:.1f}".replace(".", ","), va="center", fontsize=10)
ax.axvline(100 / 7, color=GRAPHITE, ls=":", lw=1)
ax.text(100 / 7 + 0.5, -0.9, "rastgele tahmin", fontsize=9, color=GRAPHITE)
ax.set_xlim(0, 80)
ax.set_xlabel("Test doğruluğu (%)")
ax.set_title(f"Bozulmalara karşı dayanıklılık ({'FER+' if 'ferplus' in args.data else 'FER2013'} test, TTA yok)", fontweight="bold")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(axis="x", color=GRID)
fig.tight_layout()
fig.savefig(out / "robustness.png", dpi=150)
plt.close(fig)

json.dump({"robustness": rob, "gradcam_regions": regions}, open(out / "analysis.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(regions, ensure_ascii=False, indent=1))
