"""DersCan modelini FER2013 uzerinde egitir, test eder ve ONNX'e aktarir.

Kullanim:
    python train.py --data ../data/fer2013.npz --out ../results --epochs 40
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from model import EMOTIONS, EmotionCNN, ExportWrapper

torch.manual_seed(42)
np.random.seed(42)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Batch uzerinde hizli veri artirma: yatay cevirme, kaydirma, kucuk donme/olcek, parlaklik."""
    b = x.size(0)
    flip = torch.rand(b) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    ang = (torch.rand(b) - 0.5) * 2 * np.deg2rad(12)
    scale = 1 + (torch.rand(b) - 0.5) * 0.2
    tx, ty = (torch.rand(b) - 0.5) * 0.2, (torch.rand(b) - 0.5) * 0.2
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = x * (1 + (torch.rand(b, 1, 1, 1) - 0.5) * 0.4) + (torch.rand(b, 1, 1, 1) - 0.5) * 0.2
    return x.clamp(-1, 1)


def robust_augment(x: torch.Tensor) -> torch.Tensor:
    """Webcam koşullarını taklit eden ek bozulmalar: gürültü, bulanıklık, düşük çözünürlük.
    Dayanıklılık testinde en çok bu bozulmalarda düşüş gördüğümüz için eklendi."""
    x = augment(x)
    b = x.size(0)
    # Düşük çözünürlük (%30): 16-32 px'e küçültüp geri büyüt
    m = torch.rand(b) < 0.3
    if m.any():
        s = int(np.random.choice([16, 20, 24, 32]))
        x[m] = F.interpolate(F.interpolate(x[m], size=(s, s), mode="area"), size=(48, 48), mode="bilinear", align_corners=False)
    # Bulanıklık (%25)
    m = torch.rand(b) < 0.25
    if m.any():
        k = torch.tensor([1., 4., 6., 4., 1.]); k = (k / k.sum())
        y = F.conv2d(F.pad(x[m], (2, 2, 0, 0), mode="replicate"), k.view(1, 1, 1, 5))
        x[m] = F.conv2d(F.pad(y, (0, 0, 2, 2), mode="replicate"), k.view(1, 1, 5, 1))
    # Sensör gürültüsü (%30), [-1,1] ölçeğinde σ 0-0.2 (= [0,1] ölçeğinde 0-0.1)
    m = torch.rand(b) < 0.3
    if m.any():
        x[m] = x[m] + torch.randn_like(x[m]) * torch.rand(int(m.sum()), 1, 1, 1) * 0.2
    return x.clamp(-1, 1)


def to_tensor(x):
    return (torch.from_numpy(x).float().unsqueeze(1) / 255.0 - 0.5) / 0.5


@torch.no_grad()
def predict(net, x, bs=512, tta=True):
    net.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        p = F.softmax(net(xb), 1)
        if tta:
            p = (p + F.softmax(net(xb.flip(3)), 1)) / 2
        out.append(p)
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/fer2013.npz")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--bench", action="store_true", help="sadece hiz olcumu")
    ap.add_argument("--soft", action="store_true", help="FER+ yumusak etiketleri (p_*) ile egit")
    # Ablasyon anahtarlari: her teknigin katkisini olcmek icin tek tek kapatilir
    ap.add_argument("--no-aug", action="store_true", help="veri artirmayi kapat")
    ap.add_argument("--no-weights", action="store_true", help="sinif agirliklarini kapat")
    ap.add_argument("--no-ls", action="store_true", help="etiket yumusatmayi kapat")
    ap.add_argument("--no-export", action="store_true", help="ONNX disa aktarma yapma")
    ap.add_argument("--robust", action="store_true", help="gurultu/bulaniklik/dusuk cozunurluk artirmasi ekle")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    d = np.load(args.data)
    xtr, ytr = to_tensor(d["x_train"]), torch.from_numpy(d["y_train"])
    xva, yva = to_tensor(d["x_val"]), d["y_val"]
    xte, yte = to_tensor(d["x_test"]), d["y_test"]
    ptr = torch.from_numpy(d["p_train"]).float() if args.soft else None
    aug = (lambda x: x) if args.no_aug else (robust_augment if args.robust else augment)

    net = EmotionCNN(width=args.width)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"parametre sayisi: {n_params:,}")

    # Sinif dengesizligi (igrenme sinifi cok az) icin yumusatilmis sinif agirliklari
    counts = np.bincount(ytr.numpy(), minlength=7)
    w = torch.tensor((counts.sum() / counts) ** 0.5, dtype=torch.float32)
    w = w / w.mean()
    if args.no_weights:
        w = torch.ones(7)
    ls = 0.0 if args.no_ls else 0.1
    hard_crit = nn.CrossEntropyLoss(weight=w, label_smoothing=ls)

    def crit(logits, idx_or_y, soft_targets=None):
        if soft_targets is None:
            return hard_crit(logits, idx_or_y)
        # Yumusak etiketli capraz entropi: oy dagilimini hedef olarak kullanir
        t = soft_targets * (1 - ls) + ls / 7
        lw = (t * w).sum(1)                       # ornegin sinif agirligi
        return (-(t * F.log_softmax(logits, 1)).sum(1) * lw).sum() / lw.sum()

    steps = (len(xtr) + args.bs - 1) // args.bs
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps, pct_start=0.2)

    if args.bench:
        net.train()
        t = time.time()
        for i in range(10):
            xb = aug(xtr[i * args.bs:(i + 1) * args.bs])
            loss = crit(net(xb), ytr[i * args.bs:(i + 1) * args.bs])
            opt.zero_grad(); loss.backward(); opt.step()
        dt = (time.time() - t) / 10
        print(f"adim basina {dt:.3f}s -> epoch basina ~{dt * steps / 60:.1f} dk")
        return

    history, best_acc, start_ep = [], 0.0, 1
    # Kesintiye dayanıklılık: her epoch sonunda tam durum kaydedilir, yeniden başlatınca devam edilir
    ckpt_path = out / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        history, best_acc, start_ep = ck["history"], ck["best_acc"], ck["epoch"] + 1
        torch.set_rng_state(ck["rng"])
        print(f"devam ediliyor: epoch {start_ep}", flush=True)
    for ep in range(start_ep, args.epochs + 1):
        net.train()
        t0, tot, correct, seen = time.time(), 0.0, 0, 0
        perm = torch.randperm(len(xtr))
        for i in range(steps):
            idx = perm[i * args.bs:(i + 1) * args.bs]
            xb, yb = aug(xtr[idx]), ytr[idx]
            logits = net(xb)
            loss = crit(logits, yb, ptr[idx] if ptr is not None else None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += len(idx)
        pv = predict(net, xva, tta=False)
        va_acc = accuracy_score(yva, pv.argmax(1))
        va_f1 = f1_score(yva, pv.argmax(1), average="macro")
        rec = dict(epoch=ep, train_loss=tot / seen, train_acc=correct / seen, val_acc=va_acc, val_f1=va_f1,
                   sec=time.time() - t0)
        history.append(rec)
        tag = ""
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(net.state_dict(), out / "best.pt")
            tag = "  * en iyi"
        print(f"ep {ep:02d} | loss {rec['train_loss']:.3f} | train {rec['train_acc']:.3f} | "
              f"val acc {va_acc:.3f} f1 {va_f1:.3f} | {rec['sec']:.0f}s{tag}", flush=True)
        json.dump(history, open(out / "history.json", "w"), indent=1)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "history": history, "best_acc": best_acc, "epoch": ep, "rng": torch.get_rng_state()},
                   out / "last.tmp")
        (out / "last.tmp").replace(ckpt_path)

    # ---- Test (privateTest, egitim boyunca hic kullanilmadi) ----
    net.load_state_dict(torch.load(out / "best.pt"))
    pt = predict(net, xte, tta=True)
    yp = pt.argmax(1)
    metrics = {
        "test_accuracy": float(accuracy_score(yte, yp)),
        "test_macro_f1": float(f1_score(yte, yp, average="macro")),
        "test_weighted_f1": float(f1_score(yte, yp, average="weighted")),
        "best_val_accuracy": float(best_acc),
        "params": int(n_params),
        "epochs": args.epochs,
        "ablation": {"robust": args.robust, "soft": args.soft, "no_aug": args.no_aug, "no_weights": args.no_weights, "no_ls": args.no_ls},
        "report": classification_report(yte, yp, target_names=EMOTIONS, output_dict=True),
        "confusion_matrix": confusion_matrix(yte, yp).tolist(),
    }
    if "yorig_test" in d:
        # FER+ ile egitilen modeli orijinal FER2013 etiketleriyle de olc (karsilastirma icin)
        metrics["test_accuracy_original_labels"] = float(accuracy_score(d["yorig_test"], yp))
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1)
    print(classification_report(yte, yp, target_names=EMOTIONS, digits=3))
    print({k: v for k, v in metrics.items() if k not in ("report", "confusion_matrix")})

    if args.no_export:
        return
    # ---- ONNX disa aktarim ----
    wrapper = ExportWrapper(net).eval()
    torch.onnx.export(wrapper, torch.rand(1, 1, 48, 48), out / "derscan_emotion.onnx",
                      input_names=["image"], output_names=["probs"],
                      dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    print("ONNX kaydedildi")


if __name__ == "__main__":
    main()
