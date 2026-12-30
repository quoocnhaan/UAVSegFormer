"""Fine-tune SegFormer on the Semantic Drone Dataset (locally, or on Kaggle/Colab GPUs).

- Data: reads local data/drone_1536.zip or data/drone_3000.zip (or unzipped images/ + masks/) and
  split.csv by default. Pass --data-dir PATH for another local folder, or --data-repo REPO
  (env DATA_REPO) to download the dataset zip and split.csv from Hugging Face.
- Model: SegFormer from ADE20K weights, new 24-class head, the whole network trained (body lr 6e-5,
  head 10x). Ids 0 (unlabeled) and 23 (conflicting) become 255: not trained, not scored, so mIoU is
  over the 22 other classes.
- data: drone_1536 or drone_3000 (photos at 1536x1024 or 3000x2000). val_tile: None = whole photo in one
  pass; a number = sliding window of that size (3/4 stride, logits averaged), for photos too big for one pass.
- One epoch = crops_per_photo random crops of every train photo. Val runs on whole photos.
- batch 8 = accum passes of batch/accum crops (8 crops of 768 at once do not fit a 15 GB T4).
- W&B: logs to project drone-segmentation only if WANDB_API_KEY is set or --wandb is passed; otherwise
  skipped quietly.
- Checkpoints: saved locally to ck/RUN/ (best.pt, last.pt, history.json) and resumed from local last.pt.
  Pass --model-repo REPO (env MODEL_REPO) with HF_TOKEN to also resume from and upload to a private
  Hugging Face model repo.
- Uses every GPU: with 2+ GPUs (Kaggle's T4 x2) the script restarts itself under torchrun (DDP). batch stays
  the global batch: each GPU runs micro-batches of batch/accum crops and accum/GPUs passes, so the math is the
  same as on one GPU. Val photos are split across GPUs and the counts summed. Only rank 0 logs and uploads.
- Optional keys: HF_TOKEN and WANDB_API_KEY from /kaggle/input/**/keys.env, the environment, or a .env next
  to this script. Never printed.

Usage: python train_seg.py [RUN] [--data-dir PATH] [--data-repo REPO] [--model-repo REPO] [--wandb]
SMOKE=1: tiny local check (8 photos, small crops, 1 epoch, 3 steps, no HF upload).
DDP_CPU=2: run 2 processes on CPU (gloo), to test the multi-GPU path on a machine without GPUs.
"""
import argparse
import contextlib
import csv
import datetime
import io
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PUBLIC_MODEL_REPO = "quoocnhaan/UAVSegFormer"
PROJECT = "drone-segmentation"
DEFAULT_RUN = "final"
IGNORE = 255
NUM_CLASSES = 24
IGNORED_IDS = (0, 23)

RUNS = {
    "B2_base": dict(model="nvidia/segformer-b2-finetuned-ade-512-512", crop=768, batch=8, epochs=50,
                    accum=2, crops_per_photo=4, lr=6e-5, head_lr_mult=10, weight_decay=0.01, warmup_epochs=1,
                    scale=(0.75, 1.5), jitter=0.2, data="drone_1536", val_tile=None),
    # Run 2: two changes at once (asked for): 3000x2000 photos for thin things, B4 for similar-looking classes.
    "B4_hires": dict(model="nvidia/segformer-b4-finetuned-ade-512-512", crop=768, batch=8, epochs=40,
                     accum=4, crops_per_photo=4, lr=6e-5, head_lr_mult=10, weight_decay=0.01, warmup_epochs=1,
                     scale=(0.75, 1.5), jitter=0.2, data="drone_3000", val_tile=1024),
}
# Run 3: B4_hires + class-weighted cross-entropy, for thin and rare classes (fence, fence-pole, door).
# Weight per class = sqrt(median train pixel share / class share), capped at 10. Val loss stays unweighted.
RUNS["B4_hires_wloss"] = {**RUNS["B4_hires"], "class_weights": "sqrt_median", "weight_cap": 10.0}
# Run 4: milder weights, (median share / class share) ** 0.25, capped at 5: keep the fence-pole gain, lose less on
# bicycle and window.
RUNS["B4_hires_wloss_mild"] = {**RUNS["B4_hires_wloss"], "weight_power": 0.25, "weight_cap": 5.0}
# Final: the winner (run 4) retrained on train + val, the full 40-epoch schedule, no choices made on test.
# Test is scored once, after the last epoch; best.pt is that last model. Metrics are logged as test/...
RUNS["final"] = {**RUNS["B4_hires_wloss_mild"], "final": True}

KAGGLE = Path("/kaggle/working")
SCRIPT_DIR = Path(__file__).resolve().parent
HERE = KAGGLE if KAGGLE.exists() else SCRIPT_DIR
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def predict_logits(model, x, tile=None, use_amp=False):
    """Logits at the input's full size for one photo x (1, 3, H, W). tile=None: one pass; else sliding window."""
    import torch
    import torch.nn.functional as F

    def run(t):
        with torch.autocast("cuda", enabled=use_amp):
            out = model(pixel_values=t).logits
        return F.interpolate(out.float(), size=t.shape[-2:], mode="bilinear", align_corners=False)

    h, w = x.shape[-2:]
    if tile is None or (h <= tile and w <= tile):
        return run(x)
    stride = tile * 3 // 4
    ys = sorted({min(y, h - tile) for y in range(0, h, stride)})
    xs = sorted({min(v, w - tile) for v in range(0, w, stride)})
    acc = cnt = None
    for y in ys:
        for v in xs:
            out = run(x[..., y:y + tile, v:v + tile])
            if acc is None:
                acc = torch.zeros(1, out.shape[1], h, w, device=x.device)
                cnt = torch.zeros(1, 1, h, w, device=x.device)
            acc[..., y:y + tile, v:v + tile] += out
            cnt[..., y:y + tile, v:v + tile] += 1
    return acc / cnt


def prune_repo(api, model_repo):
    """Keep the model repo at its current files only. HF keeps every old version of every upload, and each
    epoch's last.pt is ~0.8 GB, so without this the free private storage (~100 GB) fills in about 3 runs and
    every later .pt upload is refused. Squashing the history alone frees nothing: the old LFS files must also
    be deleted for good."""
    try:
        api.super_squash_history(repo_id=model_repo, commit_message="squash history: keep current files only")
        cur = {f.lfs.sha256 for f in api.list_repo_tree(model_repo, recursive=True) if getattr(f, "lfs", None)}
        old = [x for x in api.list_lfs_files(model_repo) if x.file_oid not in cur]
        if old:
            api.permanently_delete_lfs_files(model_repo, old)
    except Exception as e:  # cleanup must not kill a long run
        print(f"prune repo failed ({type(e).__name__}: {str(e)[-200:]})", flush=True)


def load_keys():
    """Load optional keys/config from Kaggle keys.env or a local .env without failing if missing."""
    keys = {}
    candidates = [*sorted(Path("/kaggle/input").glob("**/keys.env")), SCRIPT_DIR / ".env",
                  SCRIPT_DIR.parent / ".env"]
    for env in candidates:
        if not env.exists():
            continue
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                keys.setdefault(k.strip(), v.split("#", 1)[0].strip().strip('"').strip("'"))
    for k, v in keys.items():
        if v:
            os.environ.setdefault(k, v)
    for std, alias in (("HF_TOKEN", "HUGGINGFACE_KEY"), ("WANDB_API_KEY", "WANDB_KEY"),
                       ("DATA_REPO", "DATASET_REPO")):
        value = os.environ.get(std) or os.environ.get(alias) or keys.get(std) or keys.get(alias)
        if value:
            os.environ[std] = value


def find_local_data(data_name, data_dir=None):
    """Return ('zip', path) or ('dir', path) if local data exists, else None."""
    roots = [Path(data_dir)] if data_dir else []
    roots += [HERE / "data", SCRIPT_DIR / "data"]
    seen = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        if root.is_file() and root.suffix.lower() == ".zip":
            return ("zip", root)
        z = root / f"{data_name}.zip"
        if z.is_file():
            return ("zip", z)
        for d in (root / data_name, root):
            if (d / "images").is_dir() and (d / "masks").is_dir():
                return ("dir", d)
    return None


def resolve_data(data_name, data_dir, data_repo, token):
    local = find_local_data(data_name, data_dir)
    if local is not None:
        return local
    if data_repo:
        from huggingface_hub import hf_hub_download
        return ("zip", Path(hf_hub_download(data_repo, f"{data_name}.zip", repo_type="dataset",
                                            token=token or False)))
    raise SystemExit(
        f"Dataset '{data_name}' not found locally (expected data/{data_name}.zip or data/{data_name}/images & masks). "
        "Run process_data.py first, or pass --data-dir PATH / --data-repo REPO."
    )


def resolve_split(split_arg, data_dir, data_repo, token):
    if split_arg:
        p = Path(split_arg)
        if not p.is_file():
            raise SystemExit(f"split.csv not found at {p}")
        return p
    candidates = []
    if data_dir:
        d = Path(data_dir)
        candidates.append((d.parent if d.is_file() else d) / "split.csv")
    candidates += [SCRIPT_DIR / "split.csv", HERE / "split.csv", HERE / "data" / "split.csv",
                   SCRIPT_DIR / "data" / "split.csv"]
    for c in candidates:
        if c.is_file():
            return c
    if data_repo:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(data_repo, "split.csv", repo_type="dataset", token=token or False))
    raise SystemExit("split.csv not found locally. Pass --split PATH or --data-repo REPO.")


def available_ids(source, data_name):
    kind, path = source
    if kind == "zip":
        prefix = f"{data_name}/images/"
        with zipfile.ZipFile(path) as z:
            return {name[len(prefix):-4] for name in z.namelist()
                    if name.startswith(prefix) and name.endswith(".jpg")}
    return {p.stem for p in (path / "images").glob("*.jpg")}


def load_images(source, data_name, ids, lut):
    import numpy as np
    from PIL import Image

    kind, path = source
    imgs, masks = [], []
    if kind == "zip":
        with zipfile.ZipFile(path) as z:
            for i in ids:
                imgs.append(np.array(Image.open(io.BytesIO(z.read(f"{data_name}/images/{i}.jpg"))).convert("RGB")))
                masks.append(lut[np.array(Image.open(io.BytesIO(z.read(f"{data_name}/masks/{i}.png"))))])
    else:
        for i in ids:
            imgs.append(np.array(Image.open(path / "images" / f"{i}.jpg").convert("RGB")))
            masks.append(lut[np.array(Image.open(path / "masks" / f"{i}.png"))])
    return imgs, masks


def parse_args():
    argv = [] if sys.argv[1:2] == ["-f"] else sys.argv[1:]
    p = argparse.ArgumentParser(description="Fine-tune SegFormer on the Semantic Drone Dataset.")
    p.add_argument("run", nargs="?", default=os.environ.get("RUN_NAME", DEFAULT_RUN), choices=list(RUNS),
                   help=f"run config from RUNS (default: {DEFAULT_RUN})")
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"),
                   help="local folder containing drone_1536.zip / drone_3000.zip or images/ + masks/")
    p.add_argument("--split", default=os.environ.get("SPLIT_CSV"), help="path to split.csv")
    p.add_argument("--data-repo", default=os.environ.get("DATA_REPO"),
                   help="optional Hugging Face dataset repo for data zip and split.csv (env: DATA_REPO)")
    p.add_argument("--model-repo", default=os.environ.get("MODEL_REPO"),
                   help="optional private Hugging Face model repo for checkpoint upload/resume (env: MODEL_REPO)")
    p.add_argument("--epochs", type=int, default=None, help="override number of epochs")
    p.add_argument("--wandb", action="store_true", help="enable Weights & Biases logging")
    return p.parse_args(argv), argv


def main():
    load_keys()
    opts, raw_argv = parse_args()
    run = opts.run
    cfg = dict(RUNS[run])
    if opts.epochs is not None:
        cfg["epochs"] = opts.epochs
    smoke = os.environ.get("SMOKE") == "1"
    if smoke:
        if os.environ.get("WANDB_API_KEY") or opts.wandb:
            os.environ["WANDB_MODE"] = "offline"
        cfg.update(crop=256, batch=4, accum=4, epochs=int(os.environ.get("SMOKE_EPOCHS", 1)), crops_per_photo=1,
                   data="drone_1536", val_tile=cfg["val_tile"] and 768)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    child = "LOCAL_RANK" in os.environ
    use_wandb = (bool(os.environ.get("WANDB_API_KEY")) or opts.wandb) and os.environ.get("WANDB_MODE") != "disabled"
    if not child and (KAGGLE.exists() or Path("/content").exists()):
        pkgs = ["huggingface_hub"]
        if use_wandb:
            pkgs.append("wandb")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    import torch
    n_proc = int(os.environ.get("DDP_CPU", "0")) or torch.cuda.device_count()
    if not child and n_proc > 1:
        # Download once here, so the processes don't race on the HF cache; they then find the files cached.
        from huggingface_hub import snapshot_download
        tok = os.environ.get("HF_TOKEN")
        resolve_data(cfg["data"], opts.data_dir, opts.data_repo, tok)
        resolve_split(opts.split, opts.data_dir, opts.data_repo, tok)
        snapshot_download(cfg["model"])
        print(f"starting {n_proc} processes (DDP)", flush=True)
        env = {**os.environ, "USE_LIBUV": "0"}
        r = subprocess.run([sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n_proc}",
                            "--standalone", str(Path(__file__).resolve()), *raw_argv], env=env)
        sys.exit(r.returncode)
    train(run, cfg, smoke, opts)


def train(run, cfg, smoke, opts):
    import cv2
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from transformers import SegformerForSemanticSegmentation

    token = os.environ.get("HF_TOKEN")
    wandb_key = os.environ.get("WANDB_API_KEY")
    use_wandb = (bool(wandb_key) or opts.wandb) and os.environ.get("WANDB_MODE") != "disabled"
    use_hf_upload = bool(opts.model_repo and token) and not smoke

    ddp = "LOCAL_RANK" in os.environ
    rank, world, local = (int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]),
                          int(os.environ["LOCAL_RANK"])) if ddp else (0, 1, 0)
    main_proc = rank == 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        dev = torch.device("cuda", local)
    else:
        dev = torch.device("cpu")
    if ddp:
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo",
                                timeout=datetime.timedelta(minutes=60))  # rank 0 uploads while others wait
    assert cfg["accum"] % world == 0, "accum must split evenly across GPUs"
    accum = cfg["accum"] // world  # passes per GPU per optimizer step
    torch.manual_seed(rank)  # differs per GPU for augmentation; DDP copies rank 0's weights to all
    random.seed(rank)
    np.random.seed(rank)
    log = print if main_proc else (lambda *a, **k: None)
    torch.backends.cudnn.benchmark = True

    # ---------- data ----------
    data = cfg["data"]
    source = resolve_data(data, opts.data_dir, opts.data_repo, token)
    spath = resolve_split(opts.split, opts.data_dir, opts.data_repo, token)
    split = {r["id"]: r["split"] for r in csv.DictReader(open(spath))}
    present_ids = available_ids(source, data)
    lut = np.arange(256, dtype=np.uint8)
    for i in IGNORED_IDS:
        lut[i] = IGNORE

    train_ids = sorted(i for i, s in split.items() if s == "train" and i in present_ids)
    val_ids = sorted(i for i, s in split.items() if s == "val" and i in present_ids)
    final = cfg.get("final", False)
    if final:  # train on train + val; the held-out set is test, scored once at the end
        train_ids = sorted(train_ids + val_ids)
        val_ids = sorted(i for i, s in split.items() if s == "test" and i in present_ids)
    if smoke:
        train_ids, val_ids = train_ids[:8], val_ids[:4]
    if not train_ids or not val_ids:
        raise SystemExit(f"Need both train and val photos in {source[1]} matching {spath} "
                         f"(found {len(train_ids)} train, {len(val_ids)} val).")
    t0 = time.time()
    tr_img, tr_msk = load_images(source, data, train_ids, lut)
    va_img, va_msk = load_images(source, data, val_ids, lut)
    log(f"loaded {len(train_ids)} train / {len(val_ids)} val photos from {source[1]} in {time.time() - t0:.0f}s",
        flush=True)

    mean = np.array(MEAN, np.float32) * 255
    std = np.array(STD, np.float32) * 255

    class_w = None
    if cfg.get("class_weights"):
        counts = np.zeros(256, np.int64)
        for m in tr_msk:
            counts += np.bincount(m.ravel(), minlength=256)
        share = counts[:NUM_CLASSES] / counts[:NUM_CLASSES].sum()
        present = share > 0
        w = np.zeros(NUM_CLASSES)
        w[present] = (np.median(share[present]) / share[present]) ** cfg.get("weight_power", 0.5)
        w = np.minimum(w, cfg["weight_cap"])
        class_w = torch.tensor(w, dtype=torch.float32, device=dev)
        log("class weights:", {i: round(float(v), 2) for i, v in enumerate(w) if v > 0}, flush=True)

    class TrainSet(torch.utils.data.Dataset):
        def __len__(self):
            return len(tr_img) * cfg["crops_per_photo"]

        def __getitem__(self, k):
            img, msk = tr_img[k % len(tr_img)], tr_msk[k % len(tr_img)]
            c = cfg["crop"]
            s = random.uniform(*cfg["scale"])
            h, w = msk.shape
            nh, nw = max(c, round(h * s)), max(c, round(w * s))
            # Crop in the original first, then resize just that piece (much cheaper than resizing the photo).
            ch, cw = min(h, round(c * h / nh)), min(w, round(c * w / nw))
            y, x = random.randint(0, h - ch), random.randint(0, w - cw)
            im = cv2.resize(img[y:y + ch, x:x + cw], (c, c), interpolation=cv2.INTER_LINEAR)
            mk = cv2.resize(msk[y:y + ch, x:x + cw], (c, c), interpolation=cv2.INTER_NEAREST)
            if random.random() < 0.5:
                im, mk = im[:, ::-1], mk[:, ::-1]
            if random.random() < 0.5:
                im, mk = im[::-1], mk[::-1]
            r = random.randint(0, 3)
            im, mk = np.rot90(im, r), np.rot90(mk, r)
            im = im.astype(np.float32)
            j = cfg["jitter"]
            im = im * random.uniform(1 - j, 1 + j)                                   # brightness
            im = (im - im.mean()) * random.uniform(1 - j, 1 + j) + im.mean()          # contrast
            gray = im.mean(axis=2, keepdims=True)
            im = (im - gray) * random.uniform(1 - j, 1 + j) + gray                    # saturation
            im = (np.clip(im, 0, 255) - mean) / std
            return (torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))),
                    torch.from_numpy(np.ascontiguousarray(mk)).long())

    workers = 0 if smoke or os.name == "nt" else min(4, os.cpu_count() or 1)
    train_set = TrainSet()
    sampler = torch.utils.data.DistributedSampler(train_set, world, rank, shuffle=True, seed=0,
                                                  drop_last=True) if ddp else None
    loader = torch.utils.data.DataLoader(train_set, batch_size=cfg["batch"] // cfg["accum"],
                                         shuffle=sampler is None, sampler=sampler, drop_last=True,
                                         num_workers=workers, pin_memory=dev.type == "cuda",
                                         persistent_workers=workers > 0,
                                         worker_init_fn=lambda w: (random.seed(torch.initial_seed() % 2**32),
                                                                   np.random.seed(torch.initial_seed() % 2**32)))

    # ---------- model ----------
    names = ["unlabeled", "paved-area", "dirt", "grass", "gravel", "water", "rocks", "pool", "vegetation",
             "roof", "wall", "window", "door", "fence", "fence-pole", "person", "dog", "car", "bicycle", "tree",
             "bald-tree", "ar-marker", "obstacle", "conflicting"]
    scored = [c for c in range(NUM_CLASSES) if c not in IGNORED_IDS]
    model = SegformerForSemanticSegmentation.from_pretrained(
        cfg["model"], num_labels=NUM_CLASSES, id2label=dict(enumerate(names)),
        label2id={n: i for i, n in enumerate(names)}, ignore_mismatched_sizes=True).to(dev)
    head = [p for n, p in model.named_parameters() if n.startswith("decode_head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("decode_head")]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg["lr"]},
                             {"params": head, "lr": cfg["lr"] * cfg["head_lr_mult"]}],
                            weight_decay=cfg["weight_decay"])
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = len(loader) // accum  # optimizer steps
    if smoke:
        steps_per_epoch = min(steps_per_epoch, 3)
    if steps_per_epoch < 1:
        raise SystemExit(f"Not enough training batches ({len(loader)}) for accum={accum}; add more train photos.")
    total = steps_per_epoch * cfg["epochs"]
    warm = steps_per_epoch * cfg["warmup_epochs"]

    def set_lr(step):
        f = (step + 1) / warm if step < warm else (1 - (step - warm) / max(1, total - warm)) ** 1.0
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f

    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---------- resume ----------
    ckdir = HERE / "ck" / run
    ckdir.mkdir(parents=True, exist_ok=True)
    api = None
    start_epoch, best_miou, history = 0, -1.0, []
    resume_path, resume_src = None, None
    if use_hf_upload:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=token)
        if main_proc:
            api.create_repo(opts.model_repo, private=True, exist_ok=True)
        if ddp:
            dist.barrier()
        assert api.model_info(opts.model_repo).private, "model repo must be private"
        if f"{run}/last.pt" in set(api.list_repo_files(opts.model_repo)):
            resume_path = hf_hub_download(opts.model_repo, f"{run}/last.pt", token=token,
                                          local_dir=HERE / "resume" / str(rank))
            resume_src = f"uploaded {opts.model_repo}/{run}/last.pt"
    elif not smoke:
        if opts.model_repo and not token:
            log(f"HF upload disabled (HF_TOKEN not set for {opts.model_repo}); saving locally to {ckdir}", flush=True)
        else:
            log(f"HF upload disabled (no --model-repo / MODEL_REPO set); saving locally to {ckdir}", flush=True)

    if resume_path is None and not smoke and (ckdir / "last.pt").exists():
        resume_path = ckdir / "last.pt"
        resume_src = f"local {resume_path}"

    if resume_path is not None:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])  # before the DDP wrap, on every rank
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_miou, history = ck["epoch"], ck["best_miou"], ck["history"]
        log(f"resuming from {resume_src} after epoch {start_epoch}", flush=True)
        del ck

    net = model  # the plain model: saved, and used for val
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local] if dev.type == "cuda" else None)

    wandb = None
    if main_proc:
        if use_wandb:
            import wandb as _wandb
            wandb = _wandb
            if wandb_key:
                wandb.login(key=wandb_key)
            wandb.init(project=PROJECT, name=run, id=None if smoke else f"{run}-1", resume="allow",
                       config={**cfg, "train_photos": len(train_ids), "val_photos": len(val_ids), "gpus": world})
        else:
            log("W&B disabled (no WANDB_API_KEY set)", flush=True)

    # ---------- val ----------
    mine = list(range(rank, len(val_ids), world))  # this process's share of val photos
    sample_ids = set(list(range(0, len(val_ids), world))[::max(1, len(val_ids) // world // 4)][:4])
    pal = np.array([[0, 0, 0], [128, 64, 128], [130, 76, 0], [0, 102, 0], [112, 103, 87], [28, 42, 168],
                    [48, 41, 30], [0, 50, 89], [107, 142, 35], [70, 70, 70], [102, 102, 156], [254, 228, 12],
                    [254, 148, 12], [190, 153, 153], [153, 153, 153], [255, 22, 96], [102, 51, 0], [9, 143, 150],
                    [119, 11, 32], [51, 51, 0], [190, 250, 190], [112, 150, 146], [2, 135, 115], [255, 0, 0]],
                   np.uint8)

    @torch.no_grad()
    def evaluate(with_samples):
        net.eval()
        conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=dev)
        loss_sum, n_pix, samples = 0.0, 0, []
        for k in mine:
            img, msk = va_img[k], va_msk[k]
            x = torch.from_numpy(((img.astype(np.float32) - mean) / std).transpose(2, 0, 1))[None].to(dev)
            y = torch.from_numpy(msk.astype(np.int64))[None].to(dev)
            logits = predict_logits(net, x, cfg["val_tile"], use_amp)
            valid = y != IGNORE
            loss_sum += F.cross_entropy(logits, y, ignore_index=IGNORE, reduction="sum").item()
            n_pix += int(valid.sum())
            pred = logits.argmax(1)
            conf += torch.bincount(y[valid] * NUM_CLASSES + pred[valid],
                                   minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES)
            if with_samples and main_proc and wandb is not None and k in sample_ids:
                p = pred[0].cpu().numpy().astype(np.uint8)
                t = np.where(msk == IGNORE, 0, msk)
                row = np.concatenate([img, pal[t], pal[p]], axis=1)[::img.shape[1] // 384, ::img.shape[1] // 384]
                samples.append(wandb.Image(row, caption=f"{val_ids[k]}: photo | label | prediction"))
        net.train()
        if ddp:
            tot = torch.tensor([loss_sum, n_pix], dtype=torch.float64, device=dev)
            dist.all_reduce(conf)
            dist.all_reduce(tot)
            loss_sum, n_pix = tot.tolist()
        conf = conf.cpu().double()
        tp = conf.diag()
        union = conf.sum(0) + conf.sum(1) - tp
        iou = {names[c]: float(tp[c] / union[c]) for c in scored if union[c] > 0}
        return {"val/loss": loss_sum / max(1, n_pix), "val/mIoU": float(np.mean(list(iou.values()))),
                "val/pixel_acc": float(tp[scored].sum() / conf[scored][:, scored].sum()),
                **{f"val_iou/{n}": v for n, v in iou.items()}}, samples, conf

    # ---------- train ----------
    net.train()
    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, cfg["epochs"]):
        t0, loss_sum, n = time.time(), 0.0, 0
        if sampler is not None:
            sampler.set_epoch(epoch)
        batches = iter(loader)
        for _ in range(steps_per_epoch):
            set_lr(step)
            opt.zero_grad(set_to_none=True)
            for a in range(accum):
                x, y = next(batches)
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                # Gradients are averaged across GPUs only on the last pass of the step.
                with model.no_sync() if ddp and a < accum - 1 else contextlib.nullcontext():
                    with torch.autocast("cuda", enabled=use_amp):
                        logits = model(pixel_values=x).logits
                    logits = F.interpolate(logits.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
                    loss = F.cross_entropy(logits, y, weight=class_w, ignore_index=IGNORE) / accum
                    scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.step(opt)
            scaler.update()
            n += 1
            step += 1
        train_time = time.time() - t0
        with_samples = (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == cfg["epochs"]
        last_epoch = epoch + 1 == cfg["epochs"]
        if final and not last_epoch:
            metrics, samples, conf = {"val/loss": float("nan"), "val/mIoU": float("nan"), "val/pixel_acc": float("nan")}, None, None
        else:
            metrics, samples, conf = evaluate(with_samples)
        if ddp:
            tl = torch.tensor([loss_sum, n], dtype=torch.float64, device=dev)
            dist.all_reduce(tl)
            loss_sum, n = tl[0].item() / world, n
        if not main_proc:
            dist.barrier()  # wait while rank 0 logs, saves and uploads
            continue
        metrics.update({"epoch": epoch + 1, "train/loss": loss_sum / max(1, n), "lr/body": opt.param_groups[0]["lr"],
                        "lr/head": opt.param_groups[1]["lr"], "time/train_s": train_time,
                        "time/val_s": time.time() - t0 - train_time})
        if samples:
            metrics["val/samples"] = samples
        if final:
            metrics = {("test/" + k[4:] if k.startswith("val/") else "test_iou/" + k[8:] if k.startswith("val_iou/")
                        else k): v for k, v in metrics.items()}
            if last_epoch:  # the epoch print and best.pt below read val/ keys
                metrics.update({"val/" + k: metrics["test/" + k] for k in ("mIoU", "loss", "pixel_acc")})
            else:
                metrics = {k: v for k, v in metrics.items() if not k.startswith("test/")}
                metrics.update({"val/mIoU": -1.0, "val/loss": float("nan"), "val/pixel_acc": float("nan")})
        if wandb is not None:
            wandb.log({k: v for k, v in metrics.items() if not (final and k.startswith("val/"))}, step=epoch + 1)
        is_best = last_epoch if final else metrics["val/mIoU"] > best_miou
        best_miou = max(best_miou, metrics["val/mIoU"])
        history.append({k: v for k, v in metrics.items() if not k.endswith("/samples")})
        print(f"epoch {epoch + 1}/{cfg['epochs']} train_loss {metrics['train/loss']:.4f} "
              f"val_loss {metrics['val/loss']:.4f} mIoU {metrics['val/mIoU']:.4f} "
              f"acc {metrics['val/pixel_acc']:.4f} ({train_time:.0f}s train, {metrics['time/val_s']:.0f}s val)"
              f"{' *best*' if is_best else ''}", flush=True)
        if is_best:
            torch.save({"model": net.state_dict(), "epoch": epoch + 1,
                        "val": {k: v for k, v in metrics.items() if not k.endswith("/samples")},
                        "cfg": cfg, "names": names, "confusion": conf.long()}, ckdir / "best.pt")
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "best_miou": best_miou, "history": history, "cfg": cfg, "names": names},
                   ckdir / "last.pt")
        with open(ckdir / "history.json", "w") as f:
            json.dump(history, f, indent=1)
        if use_hf_upload:
            for name in ("best.pt", "last.pt", "history.json"):
                if (ckdir / name).exists() and (name != "best.pt" or is_best):
                    for attempt in range(3):
                        try:
                            api.upload_file(path_or_fileobj=str(ckdir / name), path_in_repo=f"{run}/{name}",
                                            repo_id=opts.model_repo, commit_message=f"{run} epoch {epoch + 1}: {name}")
                            break
                        except Exception as e:  # a failed upload must not kill a long run
                            print(f"upload {name} failed ({type(e).__name__}: {str(e)[-200:]}), "
                                  f"try {attempt + 1}/3", flush=True)
                            time.sleep(10)
            prune_repo(api, opts.model_repo)
        if ddp:
            dist.barrier()
    if ddp:
        dist.destroy_process_group()
    if not main_proc:
        return
    if final:
        t = history[-1]
        print("TEST (scored once): mIoU", round(t["test/mIoU"], 4), "acc", round(t["test/pixel_acc"], 4), flush=True)
        print("per-class test IoU:", {k.split("/")[1]: round(v, 3) for k, v in t.items() if k.startswith("test_iou/")})
        if wandb is not None:
            wandb.summary.update({"test/mIoU": t["test/mIoU"], "test/pixel_acc": t["test/pixel_acc"]})
            wandb.finish()
        return
    best = max(history, key=lambda h: h["val/mIoU"])
    print("best epoch", best["epoch"], "val mIoU", round(best["val/mIoU"], 4), flush=True)
    print("per-class val IoU at best:", {k.split("/")[1]: round(v, 3) for k, v in best.items()
                                          if k.startswith("val_iou/")}, flush=True)
    if wandb is not None:
        wandb.summary.update({"best/epoch": best["epoch"], "best/val_mIoU": best["val/mIoU"]})
        wandb.finish()


if __name__ == "__main__":
    main()
