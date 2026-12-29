"""Score ways of predicting big photos in tiles, on val, with one trained model (no retraining).

Each option predicts every val photo at full size; scores are val mIoU and IoU per class. Options:
  tile T / stride S : T x T tiles every S pixels; overlapping tiles are averaged
  gauss             : tile centres count more than tile edges when averaging (edges have the least context)
  +ctx K            : also predict the whole photo shrunk by K and blend it in with weight 0.5 (big shapes)
  whole             : the whole photo in one pass (may not fit in GPU memory)
Uses every GPU: one process per GPU, each takes every n-th photo; the confusion counts are summed.
Results go to the private HF model repo as RUN/eval_tiles.json. Test is not touched.

Usage: python eval_tiles.py [RUN]      (Kaggle script kernels take no arguments: B4_hires)
"""
import csv
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

DATASET_REPO = "quoocnhaan/drone-segmentation"
MODEL_REPO = "quoocnhaan/drone-segformer"
IGNORE, NUM_CLASSES, IGNORED_IDS = 255, 24, (0, 23)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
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
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(__file__).resolve().parent


def load_keys():
    keys = {}
    here = Path(__file__).resolve().parent
    for env in [*sorted(Path("/kaggle/input").glob("**/keys.env")), here / ".env", here.parent / ".env"]:
        if env.exists():
            for line in env.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    keys.setdefault(k.strip(), v.split("#", 1)[0].strip().strip('"').strip("'"))
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN") or keys.get("HF_TOKEN") or keys["HUGGINGFACE_KEY"]


def worker(run, rank, world):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    token = os.environ["HF_TOKEN"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(hf_hub_download(MODEL_REPO, f"{run}/best.pt", token=token, local_dir=OUT / f"m{rank}"),
                    map_location="cpu", weights_only=False)
    cfg, names = ck["cfg"], ck["names"]
    model = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(cfg["model"], num_labels=len(names)))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    data = cfg["data"]
    z = zipfile.ZipFile(hf_hub_download(DATASET_REPO, f"{data}.zip", repo_type="dataset", token=token))
    split = {r["id"]: r["split"] for r in csv.DictReader(open(hf_hub_download(
        DATASET_REPO, "split.csv", repo_type="dataset", token=token)))}
    val = sorted(i for i, s in split.items() if s == "val")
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
    for n, i in enumerate(mine):
        img = np.array(Image.open(io.BytesIO(z.read(f"{data}/images/{i}.jpg"))).convert("RGB"))
        y = torch.from_numpy(lut[np.array(Image.open(io.BytesIO(z.read(f"{data}/masks/{i}.png"))))].astype(np.int64))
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
    torch.save({"conf": conf, "secs": secs, "photos": len(mine), "names": names}, OUT / f"part{rank}.pt")


def main():
    run = next((a for a in sys.argv[1:] if not a.startswith("-")), "B4_hires")
    load_keys()
    if "EVAL_RANK" in os.environ:
        return worker(run, int(os.environ["EVAL_RANK"]), int(os.environ["EVAL_WORLD"]))
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    token = os.environ["HF_TOKEN"]
    world = max(1, torch.cuda.device_count())
    # Fetch shared files once, so the workers find them cached instead of racing.
    cfg = torch.load(hf_hub_download(MODEL_REPO, f"{run}/best.pt", token=token, local_dir=OUT / "m0"),
                     map_location="cpu", weights_only=False)["cfg"]
    hf_hub_download(DATASET_REPO, f"{cfg['data']}.zip", repo_type="dataset", token=token)
    hf_hub_download(DATASET_REPO, "split.csv", repo_type="dataset", token=token)
    procs = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), run],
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
    path.write_text(json.dumps({"run": run, "photos": sum(p["photos"] for p in parts), "options": results}, indent=1))
    if os.environ.get("SMOKE") != "1":
        HfApi(token=token).upload_file(path_or_fileobj=str(path), path_in_repo=f"{run}/eval_tiles.json",
                                       repo_id=MODEL_REPO, commit_message=f"{run}: tile options on val")


if __name__ == "__main__":
    main()
