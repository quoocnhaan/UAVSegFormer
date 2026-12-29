"""Look at the Semantic Drone Dataset layout: folders, file counts, sizes, mask format, class colours."""
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
root = Path("/kaggle/input")
dirs = Counter()
for p in root.rglob("*"):
    if p.is_file():
        dirs[str(p.parent.relative_to(root))] += 1
for d, n in sorted(dirs.items()):
    print(f"{n:6}  {d}")
for p in sorted(root.rglob("*")):
    if p.is_file() and p.suffix.lower() in (".csv", ".txt", ".json", ".md"):
        print("=====", p.relative_to(root)); print(p.read_text(errors="replace")[:3000])
for pattern in ("**/original_images/*.jpg", "**/label_images_semantic/*.png", "**/RGB_color_image_masks/*.png"):
    files = sorted(root.glob(pattern))
    print("=====", pattern, len(files), [f.stem for f in files[:5]], "...", [f.stem for f in files[-3:]])
    if files:
        im = Image.open(files[0]); print("  first:", im.size, im.mode)
        if "semantic" in pattern:
            a = np.array(im); print("  dtype", a.dtype, "shape", a.shape, "unique", np.unique(a)[:40])
