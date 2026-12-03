"""FER2013 parquet dosyalarini 48x48 gri tonlu numpy dizilerine cevirir.

Kullanim:
    python prepare_data.py <parquet_klasoru> <cikti.npz>

Bolumler resmi FER2013 ayrimini izler:
    train        -> egitim (28.709 goruntu)
    publicTest   -> dogrulama (3.589 goruntu, erken durdurma / model secimi)
    privateTest  -> test (3.589 goruntu, sadece en sonda bir kez raporlanir)
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SPLITS = {"train": "train", "val": "publicTest", "test": "privateTest"}


def load_split(folder: Path, prefix: str):
    files = sorted(folder.glob(f"{prefix}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{prefix} parquet bulunamadi: {folder}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    x = np.stack([
        np.asarray(Image.open(io.BytesIO(img["bytes"])).convert("L").resize((48, 48)), dtype=np.uint8)
        for img in df["image"]
    ])
    y = df["label"].to_numpy(dtype=np.int64)
    return x, y


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    arrays = {}
    for name, prefix in SPLITS.items():
        x, y = load_split(src, prefix)
        arrays[f"x_{name}"], arrays[f"y_{name}"] = x, y
        print(f"{name:5s}: {x.shape}  sinif dagilimi: {np.bincount(y, minlength=7).tolist()}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print("kaydedildi:", out)


if __name__ == "__main__":
    main()
