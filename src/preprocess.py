"""Step 3: preprocessing. Retina ROI crop -> square pad -> resize -> CLAHE (LAB L-channel),
plus a Frangi vessel map from the CLAHE-enhanced green channel.
Caches cache/rgb/{id}.jpg (1024px) and cache/vessel/{id}.png (1024px)."""
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from skimage.filters import frangi

from config import CACHE_DIR, CACHE_SIZE, DATA_DIR, META_DIR


def crop_retina(bgr, thresh=15):
    """Crop to the bounding box of the circular field of view and pad to a square."""
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(grey > thresh)
    if len(xs) == 0:
        return bgr
    crop = bgr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), np.uint8)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    return out


def fov_mask(bgr, thresh=15):
    mask = (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) > thresh).astype(np.uint8)
    return cv2.erode(mask, np.ones((7, 7), np.uint8))


def apply_clahe(bgr, clip=2.0, tile=8):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def ben_graham(bgr, sigma=None):
    """Local-average colour subtraction (Graham, Kaggle DR 2015); used for illustration."""
    sigma = sigma or bgr.shape[0] / 30
    out = cv2.addWeighted(bgr, 4, cv2.GaussianBlur(bgr, (0, 0), sigma), -4, 128)
    return out * fov_mask(bgr)[..., None]


def vessel_map(bgr, work=512):
    """Frangi vesselness on the CLAHE green channel, computed at `work` px, returned at input size."""
    size = bgr.shape[0]
    g = cv2.resize(bgr, (work, work), interpolation=cv2.INTER_AREA)[..., 1]
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    v = frangi(g.astype(np.float32) / 255.0, sigmas=(1, 2, 3, 4), black_ridges=True)
    v = v * cv2.resize(fov_mask(bgr), (work, work), interpolation=cv2.INTER_NEAREST)
    v = v / (np.percentile(v, 99.5) + 1e-8)
    v = (np.clip(v, 0, 1) * 255).astype(np.uint8)
    return cv2.resize(v, (size, size), interpolation=cv2.INTER_LINEAR)


def preprocess(bgr, size=CACHE_SIZE):
    sq = cv2.resize(crop_retina(bgr), (size, size), interpolation=cv2.INTER_AREA)
    enh = apply_clahe(sq)
    return enh, vessel_map(enh)


def _job(args):
    rid, rel = args
    out_rgb = CACHE_DIR / "rgb" / f"{rid}.jpg"
    out_ves = CACHE_DIR / "vessel" / f"{rid}.png"
    if out_rgb.exists() and out_ves.exists():
        return
    enh, ves = preprocess(cv2.imread(str(DATA_DIR / rel)))
    cv2.imwrite(str(out_rgb), enh, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out_ves), ves)


def main():
    (CACHE_DIR / "rgb").mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "vessel").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(META_DIR / "splits.csv", dtype={"id": str})
    with ProcessPoolExecutor(18) as ex:
        list(ex.map(_job, zip(df.id, df.path), chunksize=8))
    print("cached", len(df))


if __name__ == "__main__":
    main()
