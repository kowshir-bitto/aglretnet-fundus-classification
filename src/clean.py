"""Step 2: data cleaning and stratified split.

Removes (1) excluded non-fundus classes, (2) images whose exact copy appears
under more than one class (ambiguous label), (3) within-class exact and near
duplicates, (4) unreadable / very dark / very blurry images.
Writes results/meta/{inventory,removed,clean,splits}.csv and cleaning_summary.csv.
"""
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from config import CLASSES, DATA_DIR, EXCLUDED_CLASSES, META_DIR, SEED, SPLIT

PHASH_THRESHOLD = 10  # Hamming distance (of 256 bits) treated as near-duplicate
DARK_THRESHOLD = 20   # mean grey level inside the retina
BLUR_THRESHOLD = 5    # variance of Laplacian at 512px


def describe(path):
    raw = path.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return dict(md5=md5, phash=None, brightness=np.nan, sharpness=np.nan, width=0, height=0)
    h, w = img.shape[:2]
    small = cv2.resize(img, (512, int(512 * h / w)))
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = grey > 10
    brightness = float(grey[mask].mean()) if mask.any() else 0.0
    sharpness = float(cv2.Laplacian(grey, cv2.CV_64F)[mask].var()) if mask.any() else 0.0
    ph = str(imagehash.phash(Image.fromarray(grey), hash_size=16))
    return dict(md5=md5, phash=ph, brightness=brightness, sharpness=sharpness, width=w, height=h)


def near_duplicate_groups(df):
    """Union-find over pHash Hamming distance (across all classes)."""
    bits = np.array([[int(c) for c in bin(int(h, 16))[2:].zfill(256)] for h in df.phash], dtype=np.uint8)
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(df)):
        d = (bits[i + 1:] != bits[i]).sum(1)
        for j in np.nonzero(d <= PHASH_THRESHOLD)[0] + i + 1:
            parent[find(j)] = find(i)
    return np.array([find(i) for i in range(len(df))])


def main():
    META_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in DATA_DIR.glob("*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    with ProcessPoolExecutor(16) as ex:
        info = list(ex.map(describe, paths, chunksize=32))
    inv = pd.DataFrame(info)
    inv.insert(0, "path", [str(p.relative_to(DATA_DIR)) for p in paths])
    inv.insert(1, "label", [p.parent.name for p in paths])
    inv.to_csv(META_DIR / "inventory.csv", index=False)

    inv["reason"] = ""
    inv.loc[inv.label.isin(EXCLUDED_CLASSES), "reason"] = "non-fundus class"

    # Exact copies spread across different classes -> ambiguous label, drop every copy
    live = inv.reason == ""
    n_labels = inv[live].groupby("md5").label.nunique()
    cross = inv.md5.isin(n_labels[n_labels > 1].index) & live
    inv.loc[cross, "reason"] = "cross-class duplicate"

    # Exact copies within one class -> keep the first
    live = inv.reason == ""
    dup = inv[live].duplicated("md5", keep="first")
    inv.loc[dup[dup].index, "reason"] = "within-class duplicate"

    live = inv.reason == ""
    inv.loc[live & inv.phash.isna(), "reason"] = "unreadable"
    inv.loc[(inv.reason == "") & (inv.brightness < DARK_THRESHOLD), "reason"] = "too dark"
    inv.loc[(inv.reason == "") & (inv.sharpness < BLUR_THRESHOLD), "reason"] = "too blurry"

    # Near duplicates (pHash): groups spanning several classes are ambiguous and
    # dropped entirely; single-class groups keep their first image
    live = inv.index[inv.reason == ""]
    groups = pd.Series(near_duplicate_groups(inv.loc[live].reset_index(drop=True)), index=live)
    n_cls = inv.loc[live].groupby(groups).label.nunique()
    multi = groups.map(n_cls) > 1
    inv.loc[live[multi.values], "reason"] = "cross-class near duplicate"
    single = groups[~multi.values]
    inv.loc[single.index[single.duplicated(keep="first").values], "reason"] = "near duplicate"
    inv["near_group"] = -1
    inv.loc[live, "near_group"] = groups.values

    removed = inv[inv.reason != ""]
    removed.to_csv(META_DIR / "removed.csv", index=False)
    clean = inv[inv.reason == ""].reset_index(drop=True)
    assert set(clean.label) == set(CLASSES), set(clean.label) ^ set(CLASSES)

    before = inv.groupby("label").size().rename("original")
    after = clean.groupby("label").size().rename("clean")
    summary = pd.concat([before, after], axis=1).fillna(0).astype(int)
    for r in removed.reason.unique():
        summary[r] = removed[removed.reason == r].groupby("label").size()
    summary = summary.fillna(0).astype(int)
    summary.loc["Total"] = summary.sum()
    summary.to_csv(META_DIR / "cleaning_summary.csv")
    print(summary.to_string())

    # Stratified 70/15/15 split
    clean["id"] = [f"{i:05d}" for i in range(len(clean))]
    tr, rest = train_test_split(clean, train_size=SPLIT[0], stratify=clean.label, random_state=SEED)
    va, te = train_test_split(rest, test_size=SPLIT[2] / (SPLIT[1] + SPLIT[2]),
                              stratify=rest.label, random_state=SEED)
    clean["split"] = ""
    clean.loc[tr.index, "split"] = "train"
    clean.loc[va.index, "split"] = "val"
    clean.loc[te.index, "split"] = "test"
    clean["y"] = clean.label.map({c: i for i, c in enumerate(CLASSES)})
    clean.to_csv(META_DIR / "splits.csv", index=False)
    print(pd.crosstab(clean.label, clean.split, margins=True).to_string())


if __name__ == "__main__":
    main()
