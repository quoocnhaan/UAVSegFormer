"""Draw result sheets: photo | label | prediction | errors, plus a class legend, for N val photos.

Weights: uses BEST_PT / --weights, --model-repo (private HF repo, RUN/best.pt), local ck/RUN/best.pt,
local best.pt, or downloads the public released weights (quoocnhaan/UAVSegFormer, best.pt) with no token.
Data: reads local data/<dataset>.zip or data/<dataset>/{images,masks} by default (or --data-dir / --data-repo).
Val photos only (test is scored once, at the end). Photos are evenly spaced over the sorted val ids, so the
choice is not cherry-picked. Sheets go to data/results/RUN/ (git-ignored: the photos may not be shared).

Usage: python show_results.py [RUN] [N]      defaults: final 10.
"""
import argparse
import csv
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from PIL import Image, ImageDraw, ImageFont
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from train_seg import (
    DEFAULT_RUN,
    IGNORED_IDS,
    MEAN,
    PUBLIC_MODEL_REPO,
    RUNS,
    STD,
    available_ids,
    find_local_data,
    load_keys,
    predict_logits,
    resolve_split,
)

HERE = Path(__file__).resolve().parent
W = 640  # width of one panel


def load_font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def resolve_weights(run, weights_arg, model_repo, token):
    if weights_arg:
        p = Path(weights_arg)
        if not p.is_file():
            raise SystemExit(f"Weights not found at {p}")
        return p
    if model_repo:
        return Path(hf_hub_download(model_repo, f"{run}/best.pt", token=token or False))
    for candidate in (HERE / "ck" / run / "best.pt", HERE / "best.pt"):
        if candidate.is_file():
            return candidate
    try:
        return Path(hf_hub_download(PUBLIC_MODEL_REPO, "best.pt", local_files_only=True))
    except LocalEntryNotFoundError:
        pass
    print(f"Downloading best.pt from https://huggingface.co/{PUBLIC_MODEL_REPO} (no token needed)", flush=True)
    return Path(hf_hub_download(PUBLIC_MODEL_REPO, "best.pt", token=False))


def resolve_show_data(data_name, data_arg, data_dir, data_repo, token):
    if data_arg:
        p = Path(data_arg)
        if p.is_file() and p.suffix.lower() == ".zip":
            return ("zip", p), p.stem
        if p.is_dir() and (p / "images").is_dir() and (p / "masks").is_dir():
            return ("dir", p), p.name
        data_name = data_arg
    local = find_local_data(data_name, data_dir)
    if local is not None:
        return local, data_name
    if data_repo:
        zpath = hf_hub_download(data_repo, f"{data_name}.zip", repo_type="dataset", token=token or False)
        return ("zip", Path(zpath)), data_name
    # Fall back to the other standard resolution if only drone_1536 or drone_3000 exists locally.
    alt = "drone_1536" if data_name == "drone_3000" else "drone_3000"
    local_alt = find_local_data(alt, data_dir)
    if local_alt is not None:
        print(f"{data_name} not found locally; using {local_alt[1]}", flush=True)
        return local_alt, alt
    raise SystemExit(
        f"Dataset '{data_name}' not found locally (expected data/{data_name}.zip or data/{data_name}/images & masks). "
        "Run process_data.py first, or pass --data-dir PATH / --data-repo REPO."
    )


def parse_args():
    p = argparse.ArgumentParser(description="Render prediction/error sheets for validation drone photos.")
    p.add_argument("run", nargs="?", default=DEFAULT_RUN, help=f"run name (default: {DEFAULT_RUN})")
    p.add_argument("n", nargs="?", type=int, default=10, help="number of val photos to render (default: 10)")
    p.add_argument("--weights", default=os.environ.get("BEST_PT"), help="local checkpoint path (env: BEST_PT)")
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), help="local folder with dataset zip or images/masks")
    p.add_argument("--data", default=None, help="override dataset name (e.g. drone_1536) or path to zip/folder")
    p.add_argument("--split", default=os.environ.get("SPLIT_CSV"), help="path to split.csv")
    p.add_argument("--data-repo", default=os.environ.get("DATA_REPO"),
                   help="optional Hugging Face dataset repo (env: DATA_REPO)")
    p.add_argument("--model-repo", default=os.environ.get("MODEL_REPO"),
                   help="optional Hugging Face model repo holding RUN/best.pt (env: MODEL_REPO)")
    p.add_argument("--out", default=None, help="output directory (default: data/results/<run>)")
    return p.parse_args()


def main():
    load_keys()
    opts = parse_args()
    run, n = opts.run, opts.n
    token = os.environ.get("HF_TOKEN")
    weights = resolve_weights(run, opts.weights, opts.model_repo, token)
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    names = ck["names"]
    model_name = ck.get("cfg", {}).get("model") or RUNS[run]["model"]
    conf = SegformerConfig.from_pretrained(model_name, num_labels=len(names),
                                           id2label=dict(enumerate(names)), label2id={k: i for i, k in enumerate(names)})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SegformerForSemanticSegmentation(conf).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    val_info = ck.get("val", {})
    miou = val_info.get("val/mIoU")
    if miou is None:
        miou = val_info.get("test/mIoU")
    score_str = f", mIoU {miou:.3f}" if miou is not None else ""
    print(f"{run} ({weights.name}): epoch {ck.get('epoch', '?')}{score_str}", flush=True)

    classes_csv = HERE / "classes.csv" if (HERE / "classes.csv").exists() else HERE / "data" / "classes.csv"
    cls = list(csv.DictReader(open(classes_csv)))
    pal = np.array([[int(c["r"]), int(c["g"]), int(c["b"])] for c in cls], np.uint8)
    spath = resolve_split(opts.split, opts.data_dir, opts.data_repo, token)
    split = {r["id"]: r["split"] for r in csv.DictReader(open(spath))}
    data, tile = ck.get("cfg", {}).get("data", "drone_1536"), ck.get("cfg", {}).get("val_tile")
    source, data = resolve_show_data(data, opts.data, opts.data_dir, opts.data_repo, token)
    present_ids = available_ids(source, data)
    val = sorted(i for i, s in split.items() if s == "val" and i in present_ids)
    if not val:
        raise SystemExit(f"No val photos found in {source[1]} matching {spath}")
    n = min(n, len(val))
    ids = [val[round(k * (len(val) - 1) / max(1, n - 1))] for k in range(n)]
    out_dir = Path(opts.out) if opts.out else HERE / "data" / "results" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    font = load_font(22)
    small = load_font(18)
    mean = np.array(MEAN, np.float32) * 255
    std = np.array(STD, np.float32) * 255
    use_amp = dev.type == "cuda"

    kind, path = source
    zf = zipfile.ZipFile(path) if kind == "zip" else None
    try:
        for i in ids:
            if (out_dir / f"{i}.jpg").exists():  # made earlier (a run that was stopped part-way)
                continue
            if zf is not None:
                img = np.array(Image.open(io.BytesIO(zf.read(f"{data}/images/{i}.jpg"))).convert("RGB"))
                lab = np.array(Image.open(io.BytesIO(zf.read(f"{data}/masks/{i}.png"))))
            else:
                img = np.array(Image.open(path / "images" / f"{i}.jpg").convert("RGB"))
                lab = np.array(Image.open(path / "masks" / f"{i}.png"))
            x = torch.from_numpy(((img.astype(np.float32) - mean) / std).transpose(2, 0, 1))[None].to(dev)
            with torch.no_grad():
                pred = predict_logits(model, x, tile, use_amp=use_amp).argmax(1)[0].cpu().numpy()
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
    finally:
        if zf is not None:
            zf.close()
    print("sheets in", out_dir, flush=True)


if __name__ == "__main__":
    main()
