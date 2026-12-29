"""Split the 400 drone photos by place community, with the least place overlap between splits.

The dataset is one neighbourhood photographed densely, so places overlap and a fully place-disjoint split
does not exist (group_places.py: proven same-place pairs link 323 photos into one chain). Instead:
1. Graph: photos are nodes; same-place pairs from data/pairs.csv (>= MIN_INLIERS RANSAC inliers) are edges,
   weighted by log(1 + inliers).
2. Communities: Louvain (resolution 1, seed 0): tight clusters of photos of one place.
3. Assignment: whole communities go to train / val / test (target 70 / 15 / 15 of photos, +-4 photos).
   TRIES random assignments. Keep those where every class present in at least MIN_PHOTOS photos is in at
   least MIN_IN_SPLIT train photos and at least 1 val and 1 test photo (a class found in only 2 places:
   train and val only),
   and pick the one with the fewest leaked photos.
   Leaked photo: a val or test photo with a STRONG (>= STRONG_INLIERS) same-place partner in train.

Writes data/split.csv (id, place, split) and prints the leak next to the old block split's leak.
Usage (from the drone folder): .venv/Scripts/python make_split.py
"""
import csv
import random
from collections import Counter

import networkx as nx
import numpy as np

MIN_INLIERS = 40
STRONG_INLIERS = 100
MIN_PHOTOS = 5
MIN_IN_SPLIT = 3  # each of those classes in at least this many train photos (val and test: at least 1)
TRIES = 20000
TARGET = {"val": 60, "test": 60}  # 15% of 400 each; the rest is train
SLACK = 4


def main():
    pairs = [(r["a"], r["b"], int(r["inliers"])) for r in csv.DictReader(open("data/pairs.csv"))]
    stats = {r["id"]: r for r in csv.DictReader(open("data/class_stats.csv"))}
    names = [c for c in next(iter(stats.values())) if c != "id"]
    ids = sorted(stats)
    has = {i: {c for c in names if int(stats[i][c]) > 0} for i in ids}
    present = Counter(c for i in ids for c in has[i])
    need = [c for c in names if c not in ("unlabeled", "conflicting") and present[c] >= MIN_PHOTOS]

    G = nx.Graph()
    G.add_nodes_from(ids)
    G.add_weighted_edges_from((a, b, np.log1p(n)) for a, b, n in pairs if n >= MIN_INLIERS)
    com = sorted(nx.community.louvain_communities(G, weight="weight", resolution=1, seed=0),
                 key=lambda c: (-len(c), min(c)))
    place = {i: k for k, c in enumerate(com) for i in c}
    strong = [(a, b) for a, b, n in pairs if n >= STRONG_INLIERS]

    def leak(split):
        bad = set()
        for a, b in strong:
            if split[a] != split[b] and "train" in (split[a], split[b]):
                bad.add(b if split[a] == "train" else a)
        return len(bad)

    # A class seen in only 2 places cannot be in 3 splits without leaking: train and val then.
    places_with = {c: len({place[i] for i in ids if c in has[i]}) for c in need}
    where = {c: ("train", "val", "test") if places_with[c] >= 3 else ("train", "val") for c in need}

    fails = Counter()

    def covered(split):
        count = Counter((split[i], c) for i in ids for c in has[i])
        for c in need:
            for s in where[c]:
                if count[(s, c)] < (MIN_IN_SPLIT if s == "train" else 1):
                    fails[(s, c)] += 1
                    return False
        return True

    rng = random.Random(0)
    best = None
    for _ in range(TRIES):
        order = list(range(len(com)))
        rng.shuffle(order)
        assign, size = {}, {"val": 0, "test": 0}
        for k in order:
            s = next((s for s in ("val", "test") if size[s] + len(com[k]) <= TARGET[s] + SLACK), "train")
            assign[k] = s
            if s != "train":
                size[s] += len(com[k])
        if any(abs(size[s] - TARGET[s]) > SLACK for s in TARGET):
            continue
        split = {i: assign[place[i]] for i in ids}
        if not covered(split):
            continue
        n = leak(split)
        if best is None or n < best[0]:
            best = (n, split)
    if best is None:
        raise SystemExit(f"no assignment met the size and class rules; most failed: {fails.most_common(6)}")
    n, split = best

    old = {r["id"]: r["split"] for r in csv.DictReader(open("data/split_blocks.csv"))}
    held = sum(split[i] != "train" for i in ids)
    held_old = sum(old[i] != "train" for i in ids)
    print("classes in fewer than 3 places (train and val only):", [c for c in need if len(where[c]) == 2])
    print(f"{len(com)} place communities, sizes {sorted(map(len, com), reverse=True)}")
    print(f"leaked val/test photos (strong same-place twin in train): place split {n} of {held} "
          f"({n / held:.0%}); old block split {leak(old)} of {held_old} ({leak(old) / held_old:.0%})")
    for s in ("train", "val", "test"):
        sel = [i for i in ids if split[i] == s]
        print(f"{s:5} {len(sel):3} photos, {len({place[i] for i in sel}):2} places; rare classes (photos): "
              + ", ".join(f"{c} {sum(c in has[i] for i in sel)}" for c in ("person", "car", "bicycle", "pool", "water", "dog", "door")))
    with open("data/split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "place", "split"])
        w.writerows((i, place[i], split[i]) for i in ids)
    print("wrote data/split.csv")


if __name__ == "__main__":
    main()
