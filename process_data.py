"""Step 1: check the Semantic Drone Dataset, fix a block split, make working sizes, upload privately to HF.

Source: Kaggle dataset bulentsiyah/semantic-drone-dataset (TU Graz Semantic Drone Dataset, 400 labelled
photos, 6000x4000, masks with class ids 0..23 from class_dict_seg.csv). Non-commercial licence; it forbids
redistributing the data, so the HF copy is PRIVATE storage for the owner and must never be made public.

1. Check: every photo has a mask of the same size, mask values are in 0..23; per-photo class pixel counts.
2. Near-duplicates: thumbnail difference between neighbouring photo numbers vs random pairs.
3. (Superseded: the block split below leaks; split.csv on HF now comes from make_split.py, by place.)
   Split by blocks of BLOCK consecutive photo numbers (photos are numbered in flight order, and neighbours
   show nearly the same scene). Blocks go to train/val/test about 70/15/15. The first seed (0, 1, 2, ...)
   whose val and test both contain every class present in at least MIN_PHOTOS photos is used.
4. Working sizes: photos as JPEG (quality 95) and masks as PNG (nearest-neighbour) at 1536x1024 and 3000x2000.
5. Upload to the private HF dataset quoocnhaan/drone-segmentation: drone_1536.zip, drone_3000.zip,
   split.csv, class_stats.csv, classes.csv, README.md.

Runs on Kaggle (dataset + quoocnhaan/helmet-keys attached, internet on).
"""
import csv
import os
import random
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HF_REPO = "quoocnhaan/drone-segmentation"
BLOCK = 25
SIZES = {"1536": (1536, 1024), "3000": (3000, 2000)}
MIN_PHOTOS = 5
NC = 24
OUT = Path("/kaggle/working")

CARD = """---
license: other
license_name: tu-graz-semantic-drone-dataset
task_categories:
- image-segmentation
pretty_name: Semantic Drone Dataset (private working copy)
---

> **PRIVATE. Never make this repo public or share it.** The licence of the Semantic Drone Dataset forbids
> distributing the dataset or modified versions. This is the owner's private working copy for training.

Source: **Semantic Drone Dataset**, Institute of Computer Graphics and Vision, Graz University of Technology,
http://dronedataset.icg.tugraz.at . Free for non-commercial use (research, teaching, personal experiments),
with credit to the dataset. Trained models may be shared; the data may not.

## What is here
- `drone_1536.zip`, `drone_3000.zip`: the 400 labelled photos resized to 1536x1024 and 3000x2000
  (`images/NNN.jpg`, JPEG q95) with class-id masks (`masks/NNN.png`, nearest-neighbour resize).
- `classes.csv`: class id, name, colour (from the dataset's class_dict_seg.csv). Ids 0 (unlabeled) and
  23 (conflicting) are ignored in training and scoring.
- `split.csv`: photo id, block, split. Photos are numbered in flight order and neighbours look almost the
  same, so the split is by blocks of {block} consecutive photo numbers, not by photo.
- `class_stats.csv`: pixels per class per photo (original resolution).

## Split
{split_table}
"""


def main():
    keys = {}
    for env in sorted(Path("/kaggle/input").glob("**/keys.env")):
        for line in env.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                keys[k.strip()] = v.strip()
    root = next(Path("/kaggle/input").glob("**/semantic_drone_dataset"))
    class_csv = next(Path("/kaggle/input").glob("**/class_dict_seg.csv"))
    classes = [[c.strip() for c in row] for row in csv.reader(open(class_csv))][1:]
    assert len(classes) == NC, len(classes)
    names = [c[0] for c in classes]

    ids = sorted(p.stem for p in (root / "original_images").glob("*.jpg"))
    print(len(ids), "photos", flush=True)
    stats, thumbs, ok = {}, {}, True
    for n, i in enumerate(ids):
        img = Image.open(root / "original_images" / f"{i}.jpg").convert("RGB")
        mask = Image.open(root / "label_images_semantic" / f"{i}.png")
        if img.size != mask.size or mask.mode != "L":
            print("BAD PAIR", i, img.size, mask.size, mask.mode)
            ok = False
        m = np.array(mask)
        if m.max() >= NC:
            print("BAD VALUE", i, m.max())
            ok = False
        stats[i] = np.bincount(m.ravel(), minlength=NC)[:NC]
        thumbs[i] = np.asarray(img.resize((96, 64), Image.BILINEAR).convert("L"), np.float32)
        for tag, size in SIZES.items():
            d = OUT / f"drone_{tag}"
            (d / "images").mkdir(parents=True, exist_ok=True)
            (d / "masks").mkdir(parents=True, exist_ok=True)
            img.resize(size, Image.LANCZOS).save(d / "images" / f"{i}.jpg", quality=95)
            mask.resize(size, Image.NEAREST).save(d / "masks" / f"{i}.png")
        if n % 50 == 0:
            print(f"{n}/{len(ids)}", flush=True)

    # Near-duplicates: neighbouring photo numbers vs random pairs.
    nums = [int(i) for i in ids]
    diff = lambda a, b: float(np.abs(thumbs[a] - thumbs[b]).mean())
    nb = [diff(a, b) for a, b, x, y in zip(ids, ids[1:], nums, nums[1:]) if y - x <= 2]
    rng = random.Random(0)
    rp = [diff(*rng.sample(ids, 2)) for _ in range(2000)]
    print(f"thumbnail difference: neighbours median {np.median(nb):.1f}, random pairs median {np.median(rp):.1f}")

    # Block split.
    blocks = sorted({int(i) // BLOCK for i in ids})
    present = {c: sum(stats[i][c] > 0 for i in ids) for c in range(NC)}
    need = [c for c in range(1, NC - 1) if present[c] >= MIN_PHOTOS]
    for seed in range(1000):
        order = blocks[:]
        random.Random(seed).shuffle(order)
        n_val = n_test = round(len(order) * 0.15)
        assign = {b: "val" for b in order[:n_val]}
        assign.update({b: "test" for b in order[n_val:n_val + n_test]})
        split = {i: assign.get(int(i) // BLOCK, "train") for i in ids}
        covered = all(any(stats[i][c] > 0 for i in ids if split[i] == s) for s in ("val", "test") for c in need)
        if covered:
            break
    print(f"split seed {seed}; classes required in val and test: {[names[c] for c in need]}")
    rows = []
    for s in ("train", "val", "test"):
        sel = [i for i in ids if split[i] == s]
        px = sum(stats[i] for i in sel)
        rows.append((s, len(sel), sorted({int(i) // BLOCK for i in sel}), px))
        print(f"{s:5} {len(sel):3} photos, blocks {sorted({int(i) // BLOCK for i in sel})}")
    print(f"{'class':16} {'photos':>6} " + " ".join(f"{s + ' %px':>10}" for s, *_ in rows))
    for c in range(NC):
        print(f"{names[c]:16} {present[c]:6} " + " ".join(f"{100 * r[3][c] / r[3].sum():10.3f}" for r in rows))

    with open(OUT / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "block", "split"])
        w.writerows((i, int(i) // BLOCK, split[i]) for i in ids)
    with open(OUT / "class_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", *names])
        w.writerows([i, *map(int, stats[i])] for i in ids)
    with open(OUT / "classes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "r", "g", "b", "ignored"])
        w.writerows([c, *classes[c], int(c in (0, NC - 1))] for c in range(NC))
    for tag in SIZES:
        with zipfile.ZipFile(OUT / f"drone_{tag}.zip", "w", zipfile.ZIP_STORED) as z:
            for p in sorted((OUT / f"drone_{tag}").rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(OUT).as_posix())
    table = "| split | photos | blocks |\n|---|---|---|\n" + "\n".join(
        f"| {s} | {n} | {', '.join(map(str, b))} |" for s, n, b, _ in rows)
    (OUT / "README.md").write_text(CARD.replace("{block}", str(BLOCK)).replace("{split_table}", table))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED", flush=True)
    if not ok:
        raise SystemExit(1)

    from huggingface_hub import HfApi
    api = HfApi(token=keys.get("HF_TOKEN") or os.environ["HF_TOKEN"])
    api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
    assert api.dataset_info(HF_REPO).private, "repo must be private"
    for name in ("README.md", "classes.csv", "split.csv", "class_stats.csv", "drone_1536.zip", "drone_3000.zip"):
        api.upload_file(path_or_fileobj=str(OUT / name), path_in_repo=name, repo_id=HF_REPO, repo_type="dataset")
        print("uploaded", name, flush=True)


if __name__ == "__main__":
    main()
