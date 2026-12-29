"""Group the 400 drone photos by place, so a split can keep each place in one split only.

The photo numbers are shuffled (neighbouring numbers show different scenes), but the same places come back
all over the dataset. So:
1. Candidates: DINOv2 (ViT-S/14) image embeddings; for each photo the TOPK most similar photos.
2. Proof: SIFT keypoints at 1536x1024, ratio test, RANSAC homography. A pair with at least MIN_INLIERS
   inliers shows the same place (the view is straight down, so the ground is close to one plane).
3. Groups: connected components of the proven pairs.

Writes data/places.csv (id, place group) and data/pairs.csv (proven pairs with inlier counts), and contact
sheets data/place_*.jpg for checking by eye.

Usage (from the drone folder): .venv/Scripts/python group_places.py [data/drone_1536.zip]
"""
import csv
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

TOPK = 15
MIN_INLIERS = 40
DATA = Path("data")


def load(z, name, flag):
    return cv2.imdecode(np.frombuffer(z.read(name), np.uint8), flag)


def main():
    z = zipfile.ZipFile(sys.argv[1] if len(sys.argv) > 1 else DATA / "drone_1536.zip")
    names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    ids = [Path(n).stem for n in names]

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    emb = []
    with torch.no_grad():
        for n in names:
            rgb = cv2.cvtColor(cv2.resize(load(z, n, cv2.IMREAD_COLOR), (518, 350)), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(((rgb / 255.0 - mean) / std).transpose(2, 0, 1)).float()[None]
            emb.append(torch.nn.functional.normalize(model(x), dim=1)[0].numpy())
    emb = np.stack(emb)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1)
    print("embeddings done", flush=True)

    sift = cv2.SIFT_create(nfeatures=4000)
    feats = []
    for n in names:
        gray = load(z, n, cv2.IMREAD_GRAYSCALE)
        feats.append(sift.detectAndCompute(gray, None))
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})

    def inliers(a, b):
        (ka, da), (kb, db) = feats[a], feats[b]
        if da is None or db is None or len(ka) < 10 or len(kb) < 10:
            return 0
        good = [m for m, n2 in matcher.knnMatch(da, db, k=2) if m.distance < 0.75 * n2.distance]
        if len(good) < 10:
            return 0
        pa = np.float32([ka[m.queryIdx].pt for m in good])
        pb = np.float32([kb[m.trainIdx].pt for m in good])
        _, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 8.0)
        return int(mask.sum()) if mask is not None else 0

    pairs = {}
    for a in range(len(ids)):
        for b in np.argsort(-sim[a])[:TOPK]:
            key = (min(a, int(b)), max(a, int(b)))
            if key not in pairs:
                pairs[key] = inliers(*key)
        if a % 50 == 0:
            print(f"{a}/{len(ids)} photos matched", flush=True)

    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b), n in pairs.items():
        if n >= MIN_INLIERS:
            parent[find(a)] = find(b)
    groups = defaultdict(list)
    for i in range(len(ids)):
        groups[find(i)].append(i)
    order = sorted(groups.values(), key=len, reverse=True)
    sizes = [len(g) for g in order]
    print(f"{len(order)} place groups; sizes: {sizes[:25]}{' ...' if len(sizes) > 25 else ''}")
    print(f"singletons: {sizes.count(1)}; inlier counts of checked pairs: "
          f"median {np.median(list(pairs.values())):.0f}, proven {sum(v >= MIN_INLIERS for v in pairs.values())}")

    with open(DATA / "places.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "place"])
        for g, members in enumerate(order):
            w.writerows((ids[i], g) for i in members)
    with open(DATA / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "inliers", "dino_sim"])
        w.writerows((ids[a], ids[b], n, round(float(sim[a, b]), 3)) for (a, b), n in sorted(pairs.items()))

    # Contact sheets: the 8 biggest groups (up to 12 photos each), for checking by eye.
    for g, members in enumerate(order[:8]):
        tiles = []
        for i in members[:12]:
            t = cv2.resize(load(z, names[i], cv2.IMREAD_COLOR), (300, 200))
            cv2.putText(t, ids[i], (5, 25), 0, 0.8, (0, 255, 255), 2)
            tiles.append(t)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
        sheet = np.vstack([np.hstack(tiles[r:r + 6]) for r in range(0, len(tiles), 6)])
        cv2.imwrite(str(DATA / f"place_{g:02d}_{len(members)}.jpg"), sheet)


if __name__ == "__main__":
    main()
