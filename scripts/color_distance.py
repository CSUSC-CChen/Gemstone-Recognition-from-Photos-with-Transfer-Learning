"""Measure how far each museum stone's color is from the training images of its Kaggle class.

This replaces the by-eye "typical / atypical color" grouping with a measured number,
and checks whether color distance predicts how badly the final model ranks the true class.

Usage (from the repo root):
    python scripts/color_distance.py

Needs: data/splits/train.csv, data/museum/labels.csv, data/museum/photos/,
results/final/museum_per_stone.csv. The Kaggle images are found with kagglehub
(already cached if make_splits.py was run), or pass --data-dir.

Method:
  * Each image is center-cropped to a square, and the middle 50% (by side) is kept,
    so the stone dominates and most of the plain background is dropped.
  * Pixels that are near-white or near-gray background are removed
    (low chroma and high lightness), then the median color in CIELAB is taken.
  * For each museum stone (median over its photos), the distance (Delta E, CIE76)
    to every training image of its class is computed, and the mean of the 5
    nearest is its color distance. K = 1 and K = 10 are also reported. Small = its color appears in the class.
  * Spearman correlation between color distance and the true class's rank.
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.stats import spearmanr, mannwhitneyu

K_NEAREST = 5             # main setting
K_SENSITIVITY = [1, 5, 10]  # also reported, to check the result does not depend on K

# By-eye grouping used in the draft report, for comparison only.
MANUAL_ATYPICAL = {
    "alexandrite_museum01", "chrysoberyl_museum02", "emerald_museum01", "fluorite_museum01",
    "morganite_museum02", "peridot_museum01", "peridot_museum02", "peridot_museum03",
    "peridot_museum04", "sapphire_yellow_museum01", "spinel_museum01", "spinel_museum02",
    "spinel_museum03", "spinel_museum04", "spodumene_museum01", "topaz_museum03",
    "topaz_museum04", "topaz_museum05", "topaz_museum06", "tourmaline_museum02",
    "zircon_museum01", "zircon_museum02", "zircon_museum03", "zircon_museum04",
    "zircon_museum05", "zircon_museum06",
}


def rgb_to_lab(rgb):
    """sRGB uint8 array (..., 3) -> CIELAB (D65)."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def stone_color(path, size=128):
    im = Image.open(path)
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    im = ImageOps.fit(im.convert("RGB"), (size, size), Image.BILINEAR)
    q = size // 4
    lab = rgb_to_lab(np.asarray(im)[q:size - q, q:size - q]).reshape(-1, 3)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    keep = ~((chroma < 8) & (lab[:, 0] > 80))   # drop white / light-gray background
    if keep.sum() < 50:
        keep[:] = True
    return np.median(lab[keep], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="folder that contains train/ and test/")
    ap.add_argument("--out", default="results/final")
    args = ap.parse_args()

    root = args.data_dir
    if root is None:
        import kagglehub
        root = kagglehub.dataset_download("lsind18/gemstones-images")
    train = pd.read_csv("data/splits/train.csv")
    # split paths are relative to the folder holding train/ and test/
    base = root
    for cand in [root] + [os.path.join(dp) for dp, dn, _ in os.walk(root) if "train" in dn]:
        if os.path.exists(os.path.join(cand, train.path.iloc[0])):
            base = cand
            break

    labels = pd.read_csv("data/museum/labels.csv").fillna("")
    per_stone = pd.read_csv(os.path.join(args.out, "museum_per_stone.csv"))
    classes = sorted(set(labels.kaggle_class) - {""})

    print("computing training colors for", len(classes), "classes ...")
    train = train[train.label.isin(classes)]
    train_lab = {c: np.stack([stone_color(os.path.join(base, p)) for p in g.path])
                 for c, g in train.groupby("label")}

    rows = []
    for oid, g in labels[labels.kaggle_class != ""].groupby("object_id"):
        lab = np.median(np.stack([stone_color(os.path.join("data/museum/photos", f)) for f in g.file]), axis=0)
        cls = g.kaggle_class.iloc[0]
        d = np.sort(np.linalg.norm(train_lab[cls] - lab, axis=1))
        row = {"object_id": oid, "class": cls, "L": lab[0], "a": lab[1], "b": lab[2]}
        for k in K_SENSITIVITY:
            row[f"dist_k{k}"] = d[:k].mean()
        row["color_dist"] = row[f"dist_k{K_NEAREST}"]
        rows.append(row)
    df = pd.DataFrame(rows).merge(per_stone[["object_id", "true_rank", "correct", "pred"]], on="object_id")
    df["manual_group"] = np.where(df.object_id.isin(MANUAL_ATYPICAL), "atypical", "typical")

    print(f"\nSpearman correlation between color distance and true-class rank (n = {len(df)}):")
    sens = []
    for k in K_SENSITIVITY:
        col = df[f"dist_k{k}"]
        rho, p = spearmanr(col, df.true_rank)
        far = col > col.median()
        sens.append({"K": k, "spearman": rho, "p_value": p,
                     "top1_closer_half": int(df.correct[~far].sum()), "top1_farther_half": int(df.correct[far].sum()),
                     "median_rank_closer": df.true_rank[~far].median(), "median_rank_farther": df.true_rank[far].median()})
        print(f"  K = {k:2d}: rho = {rho:.2f} (p = {p:.1g})   correct: closer half {int(df.correct[~far].sum())}, "
              f"farther half {int(df.correct[far].sum())}   median rank: {df.true_rank[~far].median():.1f} vs {df.true_rank[far].median():.1f}")
    pd.DataFrame(sens).round(3).to_csv(os.path.join(args.out, "color_distance_k.csv"), index=False)
    print(f"Main setting is K = {K_NEAREST}. Details below use K = {K_NEAREST}.")

    df["dist_half"] = np.where(df.color_dist <= df.color_dist.median(), "closer half", "farther half")
    summary = df.groupby("dist_half").agg(stones=("object_id", "size"), top1=("correct", "sum"),
                                          top5=("true_rank", lambda r: (r <= 5).sum()),
                                          median_rank=("true_rank", "median"),
                                          median_dist=("color_dist", "median"))
    print("\nSplit at the median color distance (no hand-picked threshold):")
    print(summary.to_string())

    agree = (df.manual_group == "atypical") == (df.dist_half == "farther half")
    u = mannwhitneyu(df.color_dist[df.manual_group == "atypical"], df.color_dist[df.manual_group == "typical"])
    print(f"\nBy-eye grouping agrees with the median split for {agree.sum()} of {len(df)} stones.")
    print("Median distance  by-eye atypical: {:.1f}   by-eye typical: {:.1f}   (Mann-Whitney p = {:.1g})".format(
        df.color_dist[df.manual_group == "atypical"].median(),
        df.color_dist[df.manual_group == "typical"].median(), u.pvalue))

    df = df.sort_values("color_dist").round(2)
    df.to_csv(os.path.join(args.out, "color_distance.csv"), index=False)
    print(f"\nPer-stone table saved to {os.path.join(args.out, 'color_distance.csv')}")
    print(df[["object_id", "color_dist", "true_rank", "pred", "manual_group"]].to_string(index=False))


if __name__ == "__main__":
    main()
