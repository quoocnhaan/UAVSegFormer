"""Draw result sheets: photo | label | prediction | errors, plus a class legend, for N val photos.

Uses best.pt of a run from the private HF repo quoocnhaan/drone-segformer and the run's photo size
(data/drone_1536.zip locally, other sizes from the private HF dataset).
Val photos only (test is scored once, at the end). Photos are evenly spaced over the sorted val ids, so the
choice is not cherry-picked. Sheets go to data/results/RUN/ (git-ignored: the photos may not be shared).

Usage: python show_results.py [RUN] [N]      defaults: B2_base 10. Runs on CPU.
"""
import csv
import io
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from train_seg import DATASET_REPO, IGNORED_IDS, MEAN, MODEL_REPO, RUNS, STD, load_keys, predict_logits

HERE = Path(__file__).resolve().parent
W = 640  # width of one panel


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "B2_base"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    load_keys()
    token = os.environ["HF_TOKEN"]
    # BEST_PT: a local best.pt (e.g. from Kaggle's saved output) in place of the one on HF
    ck = torch.load(os.environ.get("BEST_PT") or hf_hub_download(MODEL_REPO, f"{run}/best.pt", token=token, force_download=True),
                    map_location="cpu", weights_only=False)
    names = ck["names"]
    conf = SegformerConfig.from_pretrained(RUNS[run]["model"], num_labels=len(names),
                                           id2label=dict(enumerate(names)), label2id={k: i for i, k in enumerate(names)})
    model = SegformerForSemanticSegmentation(conf)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"{run} best.pt: epoch {ck['epoch']}, val mIoU {ck['val']['val/mIoU']:.3f}")

    cls = list(csv.DictReader(open(HERE / "data" / "classes.csv")))
    pal = np.array([[int(c["r"]), int(c["g"]), int(c["b"])] for c in cls], np.uint8)
    split = {r["id"]: r["split"] for r in csv.DictReader(open(HERE / "split.csv"))}
    val = sorted(i for i, s in split.items() if s == "val")
    ids = [val[round(k * (len(val) - 1) / max(1, n - 1))] for k in range(n)]
    out_dir = HERE / "data" / "results" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("arial.ttf", 22)
    small = ImageFont.truetype("arial.ttf", 18)
    mean = np.array(MEAN, np.float32) * 255
    std = np.array(STD, np.float32) * 255
    data, tile = ck["cfg"].get("data", "drone_1536"), ck["cfg"].get("val_tile")
    local = HERE / "data" / f"{data}.zip"
    z = zipfile.ZipFile(local if local.exists() else
                        hf_hub_download(DATASET_REPO, f"{data}.zip", repo_type="dataset", token=token))
    for i in ids:
        if (out_dir / f"{i}.jpg").exists():  # made earlier (a run that was stopped part-way)
            continue
        img = np.array(Image.open(io.BytesIO(z.read(f"{data}/images/{i}.jpg"))).convert("RGB"))
        lab = np.array(Image.open(io.BytesIO(z.read(f"{data}/masks/{i}.png"))))
        x = torch.from_numpy(((img.astype(np.float32) - mean) / std).transpose(2, 0, 1))[None]
        with torch.no_grad():
            pred = predict_logits(model, x, tile).argmax(1)[0].numpy()
        scored = ~np.isin(lab, IGNORED_IDS)
        wrong = scored & (pred != lab)
        acc = 1 - wrong.sum() / max(1, scored.sum())
        ious = []
        for c in np.unique(np.concatenate([lab[scored], pred[scored]])):
            t, p = (lab == c) & scored, (pred == c) & scored
            ious.append((t & p).sum() / (t | p).sum())
        err = img.copy()
        err[wrong] = (0.4 * err[wrong] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        err[~scored] = (0.4 * err[~scored]).astype(np.uint8)

        panels = [img, pal[lab], pal[pred], err]
        titles = ["photo", "label (true)", "prediction", "errors in red"]
        h = round(img.shape[0] * W / img.shape[1])
        present = sorted({int(c) for c in np.unique(lab)} | {int(c) for c in np.unique(pred)},
                         key=lambda c: -((lab == c).sum() + (pred == c).sum()))
        out = Image.new("RGB", (W * 4 + 330, max(h + 40, 74 + 26 * len(present))), "white")
        d = ImageDraw.Draw(out)
        for k, (p, t) in enumerate(zip(panels, titles)):
            out.paste(Image.fromarray(p).resize((W, h), Image.NEAREST if k in (1, 2) else Image.BILINEAR), (W * k, 40))
            d.text((W * k + 8, 8), t, fill="black", font=font)
        lx = W * 4 + 10
        d.text((lx, 8), f"{i} (val)  acc {acc:.2f}  mIoU {np.mean(ious):.2f}", fill="black", font=font)
        d.text((lx, 40), "class        true%   pred%", fill="black", font=small)
        for k, c in enumerate(present):
            y = 66 + 26 * k
            d.rectangle([lx, y, lx + 20, y + 18], fill=tuple(int(v) for v in pal[c]), outline="black")
            d.text((lx + 28, y - 1), f"{c} {names[c]}", fill="black", font=small)
            d.text((lx + 200, y - 1), f"{(lab == c).mean() * 100:5.1f}  {(pred == c).mean() * 100:5.1f}",
                   fill="black", font=small)
        out.save(out_dir / f"{i}.jpg", quality=90)
        print(f"{i}: acc {acc:.3f}, mIoU {np.mean(ious):.3f}", flush=True)
    print("sheets in", out_dir)


if __name__ == "__main__":
    main()
