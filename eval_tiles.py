"""Score ways of predicting big photos in tiles, on val, with one trained model (no retraining).

Each option predicts every val photo at full size; scores are val mIoU and IoU per class. Options:
  tile T / stride S : T x T tiles every S pixels; overlapping tiles are averaged
  gauss             : tile centres count more than tile edges when averaging (edges have the least context)
  +ctx K            : also predict the whole photo shrunk by K and blend it in with weight 0.5 (big shapes)
  whole             : the whole photo in one pass (may not fit in GPU memory)
Uses every GPU: one process per GPU, each takes every n-th photo; the confusion counts are summed.
Saves eval_tiles.json locally; pass --model-repo REPO (env MODEL_REPO) with HF_TOKEN to also upload
RUN/eval_tiles.json to a private HF model repo. Test is not touched.

Usage: python eval_tiles.py [RUN] [--weights PATH] [--data-dir PATH] [--data-repo REPO] [--model-repo REPO]
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from train_seg import (
    IGNORE,
    IGNORED_IDS,
    MEAN,
    NUM_CLASSES,
    PUBLIC_MODEL_REPO,
    STD,
    available_ids,
    load_keys,
    resolve_data,
    resolve_split,
)

OPTIONS = {  # name: (tile, stride, gauss, ctx)
    "1024/768 (as trained)": (1024, 768, False, None),
    "1024/512": (1024, 512, False, None),
    "1024/512 gauss": (1024, 512, True, None),
    "1536/1152": (1536, 1152, False, None),
    "1536/768 gauss": (1536, 768, True, None),
    "2048/1024 gauss": (2048, 1024, True, None),
    "1024/512 gauss +ctx2": (1024, 512, True, 2),
    "1536/768 gauss +ctx2": (1536, 768, True, 2),
    "whole": (None, None, False, None),
}
if os.environ.get("EVAL_ONLY"):  # comma-separated option names, for quick checks
    OPTIONS = {k: v for k, v in OPTIONS.items() if k in os.environ["EVAL_ONLY"].split(",")}
SCRIPT_DIR = Path(__file__).resolve().parent
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else SCRIPT_DIR


def resolve_weights(run, weights_arg, model_repo, token, local_dir):
    if weights_arg:
        return Path(weights_arg)
    if model_repo:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(model_repo, f"{run}/best.pt", token=token or False, local_dir=local_dir))
    for candidate in (OUT / "ck" / run / "best.pt", SCRIPT_DIR / "ck" / run / "best.pt", SCRIPT_DIR / "best.pt"):
        if candidate.is_file():
            return candidate
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(PUBLIC_MODEL_REPO, "best.pt", token=False))


def parse_args():
    argv = [] if sys.argv[1:2] == ["-f"] else sys.argv[1:]
    p = argparse.ArgumentParser(description="Evaluate tiled inference options on val photos.")
    p.add_argument("run", nargs="?", default="B4_hires", help="run name (default: B4_hires)")
    p.add_argument("--weights", default=os.environ.get("BEST_PT"), help="local checkpoint path (env: BEST_PT)")
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), help="local folder with dataset zip or images/masks")
    p.add_argument("--split", default=os.environ.get("SPLIT_CSV"), help="path to split.csv")
    p.add_argument("--data-repo", default=os.environ.get("DATA_REPO"), help="optional HF dataset repo (env: DATA_REPO)")
    p.add_argument("--model-repo", default=os.environ.get("MODEL_REPO"),
                   help="optional private HF model repo (env: MODEL_REPO)")
    return p.parse_args(argv), argv


def worker(opts, rank, world):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    token = os.environ.get("HF_TOKEN")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wpath = resolve_weights(opts.run, opts.weights, opts.model_repo, token, OUT / f"m{rank}")
    ck = torch.load(wpath, map_location="cpu", weights_only=False)
    cfg, names = ck["cfg"], ck["names"]
    model = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(cfg["model"], num_labels=len(names)))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    data = cfg["data"]
    source = resolve_data(data, opts.data_dir, opts.data_repo, token)
    spath = resolve_split(opts.split, opts.data_dir, opts.data_repo, token)
    split = {r["id"]: r["split"] for r in csv.DictReader(open(spath))}
    present_ids = available_ids(source, data)
    val = sorted(i for i, s in split.items() if s == "val" and i in present_ids)
    smoke = os.environ.get("SMOKE") == "1"
    mine = val[rank::world][:1 if smoke else None]
    lut = np.arange(256, dtype=np.uint8)
    for i in IGNORED_IDS:
        lut[i] = IGNORE
    mean, std = np.array(MEAN, np.float32) * 255, np.array(STD, np.float32) * 255
    amp = dev.type == "cuda"

    def probs(x):
        with torch.no_grad(), torch.autocast("cuda", enabled=amp):
            out = model(pixel_values=x).logits
        return F.interpolate(out.float(), size=x.shape[-2:], mode="bilinear", align_corners=False).softmax(1)

    def window(th, tw, gauss):
        if not gauss:
            return torch.ones(1, 1, th, tw, device=dev)
        gy, gx = (torch.exp(-0.5 * ((torch.arange(n, device=dev) - (n - 1) / 2) / (n / 4)) ** 2) for n in (th, tw))
        return (gy[:, None] * gx[None, :])[None, None]

    def tiled(x, t, s, gauss):
        h, w = x.shape[-2:]
        if t is None or (h <= t and w <= t):
            return probs(x)
        th, tw = min(t, h), min(t, w)  # a tile taller than the photo is cut to the photo's height
        ys = sorted({min(y, h - th) for y in range(0, h, s)})
        xs = sorted({min(v, w - tw) for v in range(0, w, s)})
        acc = torch.zeros(1, NUM_CLASSES, h, w, device=dev)
        wsum = torch.zeros(1, 1, h, w, device=dev)
        win = window(th, tw, gauss)
        for y in ys:
            for v in xs:
                acc[..., y:y + th, v:v + tw] += probs(x[..., y:y + th, v:v + tw]) * win
                wsum[..., y:y + th, v:v + tw] += win
        return acc / wsum

    conf = {k: torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long) for k in OPTIONS}
    secs = {k: 0.0 for k in OPTIONS}
    kind, path = source
    zf = zipfile.ZipFile(path) if kind == "zip" else None
    try:
        for n, i in enumerate(mine):
            if zf is not None:
                img = np.array(Image.open(io.BytesIO(zf.read(f"{data}/images/{i}.jpg"))).convert("RGB"))
                raw_m = np.array(Image.open(io.BytesIO(zf.read(f"{data}/masks/{i}.png"))))
            else:
                img = np.array(Image.open(path / "images" / f"{i}.jpg").convert("RGB"))
                raw_m = np.array(Image.open(path / "masks" / f"{i}.png"))
            y = torch.from_numpy(lut[raw_m].astype(np.int64))
            x = torch.from_numpy(((img.astype(np.float32) - mean) / std).transpose(2, 0, 1))[None].to(dev)
            valid = y != IGNORE
            for k, (t, s, gauss, ctx) in OPTIONS.items():
                if conf[k] is None or (smoke and t is None):  # out of memory before; whole photo is too big for a CPU
                    continue
                t0 = time.time()
                try:
                    p = tiled(x, t, s, gauss)
                    if ctx:
                        small = F.interpolate(x, scale_factor=1 / ctx, mode="bilinear", align_corners=False)
                        p = 0.5 * p + 0.5 * F.interpolate(probs(small), size=x.shape[-2:], mode="bilinear",
                                                          align_corners=False)
                except torch.OutOfMemoryError:
                    conf[k] = None
                    torch.cuda.empty_cache()
                    continue
                pred = p.argmax(1)[0].cpu()
                if amp:
                    torch.cuda.synchronize()
                secs[k] += time.time() - t0
                conf[k] += torch.bincount(y[valid] * NUM_CLASSES + pred[valid],
                                          minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES)
                del p
            print(f"rank {rank}: {n + 1}/{len(mine)} photos", flush=True)
    finally:
        if zf is not None:
            zf.close()
    torch.save({"conf": conf, "secs": secs, "photos": len(mine), "names": names}, OUT / f"part{rank}.pt")


def main():
    load_keys()
    opts, raw_argv = parse_args()
    if "EVAL_RANK" in os.environ:
        return worker(opts, int(os.environ["EVAL_RANK"]), int(os.environ["EVAL_WORLD"]))
    import torch

    token = os.environ.get("HF_TOKEN")
    world = max(1, torch.cuda.device_count())
    # Fetch shared files once, so the workers find them cached instead of racing.
    wpath = resolve_weights(opts.run, opts.weights, opts.model_repo, token, OUT / "m0")
    cfg = torch.load(wpath, map_location="cpu", weights_only=False)["cfg"]
    resolve_data(cfg["data"], opts.data_dir, opts.data_repo, token)
    resolve_split(opts.split, opts.data_dir, opts.data_repo, token)
    procs = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *raw_argv],
                              env={**os.environ, "EVAL_RANK": str(r), "EVAL_WORLD": str(world),
                                   "CUDA_VISIBLE_DEVICES": str(r) if world > 1 else os.environ.get(
                                       "CUDA_VISIBLE_DEVICES", "")}) for r in range(world)]
    if any(p.wait() for p in procs):
        raise SystemExit("a worker failed")
    parts = [torch.load(OUT / f"part{r}.pt", weights_only=False) for r in range(world)]
    names = parts[0]["names"]
    scored = [c for c in range(NUM_CLASSES) if c not in IGNORED_IDS]
    results = {}
    for k in OPTIONS:
        if any(p["conf"][k] is None or p["secs"][k] == 0 for p in parts):
            results[k] = {"error": "out of GPU memory"}
            continue
        conf = sum(p["conf"][k] for p in parts).double()
        tp = conf.diag()
        union = conf.sum(0) + conf.sum(1) - tp
        iou = {names[c]: float(tp[c] / union[c]) for c in scored if union[c] > 0}
        results[k] = {"mIoU": sum(iou.values()) / len(iou),
                      "pixel_acc": float(tp[scored].sum() / conf[scored][:, scored].sum()),
                      "sec_per_photo": max(p["secs"][k] for p in parts) / max(1, max(p["photos"] for p in parts)),
                      "iou": iou}
    for k, r in results.items():
        print(f"{k:24s}", "out of memory" if "error" in r else
              f"mIoU {r['mIoU']:.4f}  acc {r['pixel_acc']:.4f}  {r['sec_per_photo']:.1f}s/photo", flush=True)
    path = OUT / "eval_tiles.json"
    path.write_text(json.dumps({"run": opts.run, "photos": sum(p["photos"] for p in parts), "options": results}, indent=1))
    if opts.model_repo and token and os.environ.get("SMOKE") != "1":
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(opts.model_repo, private=True, exist_ok=True)
        assert api.model_info(opts.model_repo).private, "model repo must be private"
        api.upload_file(path_or_fileobj=str(path), path_in_repo=f"{opts.run}/eval_tiles.json",
                        repo_id=opts.model_repo, commit_message=f"{opts.run}: tile options on val")


if __name__ == "__main__":
    main()
