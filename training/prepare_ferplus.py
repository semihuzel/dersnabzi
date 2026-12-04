"""FER+ (Microsoft) etiketlerini FER2013 görüntüleriyle birleştirir.

FER+ her görüntüyü 10 kişiye yeniden etiketletmiştir. Oyları 7 sınıflık olasılık
dağılımına (yumuşak etiket) çeviriyoruz. Çoğunluğu "unknown", "NF" (yüz değil) ya da
"contempt" (bizim modelimizde yok) olan görüntüler çıkarılır.

Kullanım:
    python prepare_ferplus.py ../data/fer2013.npz FERPlus/fer2013new.csv ../data/ferplus.npz
"""
import sys

import numpy as np
import pandas as pd

# Bizim sınıf sıramız: kızgın, iğrenme, korku, mutlu, üzgün, şaşkın, nötr
COLS = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]


def main():
    src, labels, out = sys.argv[1], sys.argv[2], sys.argv[3]
    d = np.load(src)
    f = pd.read_csv(labels)
    allv = f[["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt", "unknown", "NF"]].to_numpy()
    v7 = f[COLS].to_numpy().astype(np.float32)
    # Çoğunluk oyu 7 duygudan birinde olmalı (contempt/unknown/NF değil)
    top = allv.argmax(1)
    keep = (top <= 6) & (v7.sum(1) > 0)
    soft = v7 / np.maximum(v7.sum(1, keepdims=True), 1)

    sizes = {"train": len(d["y_train"]), "val": len(d["y_val"]), "test": len(d["y_test"])}
    arrays, start = {}, 0
    for name, n in sizes.items():
        sl = slice(start, start + n)
        k = keep[sl]
        arrays[f"x_{name}"] = d[f"x_{name}"][k]
        arrays[f"p_{name}"] = soft[sl][k]                 # yumuşak etiket
        arrays[f"y_{name}"] = soft[sl][k].argmax(1)       # çoğunluk etiketi
        arrays[f"yorig_{name}"] = d[f"y_{name}"][k]       # orijinal FER2013 etiketi
        print(f"{name:5s}: {k.sum()}/{n} tutuldu  dağılım {np.bincount(arrays[f'y_{name}'], minlength=7).tolist()}")
        start += n
    np.savez_compressed(out, **arrays)
    print("kaydedildi:", out)


if __name__ == "__main__":
    main()
