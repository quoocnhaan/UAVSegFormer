<div align="center">

# UAVSegFormer

**Pixel-level scene understanding for drone photos with SegFormer**

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C.svg)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20transformers-5.27-FFD21E.svg)
![Model](https://img.shields.io/badge/model-SegFormer--B4-76B900.svg)

**test mIoU 0.652** on 22 classes · trained on 336 photos · 3000x2000 input, tiled prediction

![curves](results/curves.png)
<sub>val loss and val mIoU per epoch for the four setups tried; the mild class-weighted SegFormer-B4 wins</sub>

</div>

UAVSegFormer labels every pixel of a top-down drone photo (5 to 30 m up) with one of 22 classes: paved area,
grass, roof, tree, water, person, car, bicycle, fence and more. It fine-tunes **SegFormer-B4** on the
[Semantic Drone Dataset](http://dronedataset.icg.tugraz.at).

## Examples

Free drone photos not seen in training, each with its unedited prediction (no ground-truth labels):

![Chapel roof, dry grass, road and a parked car, with the predicted classes](results/examples/chapel_car.jpg)
<sub>Photo: [WPGT 20260825 Sabará Capela do Senhor Bom Jesus 024](https://commons.wikimedia.org/wiki/File:WPGT_20260825_Sabar%C3%A1_Capela_do_Senhor_Bom_Jesus_024.jpg)
by Rkieferbaum, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), cropped and resized. This result image has the same licence.</sub>

![Tiled roofs, trees and bare ground, with the predicted classes](results/examples/chapel_yard.jpg)
<sub>Photo: [WPGT 20260825 Sabará Capela de Santana 008](https://commons.wikimedia.org/wiki/File:WPGT_20260825_Sabar%C3%A1_Capela_de_Santana_008.jpg)
by Rkieferbaum, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), cropped and resized. This result image has the same licence.</sub>

![People sitting on a paved plaza, with the predicted classes](results/examples/plaza_people.jpg)
<sub>Photo: [Family in a plaza from above](https://commons.wikimedia.org/wiki/File:Family_in_a_plaza_from_above_(Unsplash).jpg) by Gabriel Garcia Marengo,
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), cropped and resized.</sub>

Typical mistakes still show: `tree` and `vegetation` get mixed up, and the car at the top of the second photo is
labelled `obstacle`.

## Results

| Model | Input | Loss | val mIoU | test mIoU |
|---|---|---|---|---|
| SegFormer-B2 | 1536x1024 | cross-entropy | 0.612 | - |
| SegFormer-B4 | 3000x2000 | cross-entropy | 0.636 | - |
| SegFormer-B4 | 3000x2000 | class-weighted, strong (sqrt, cap 10) | 0.647 | - |
| **SegFormer-B4 (UAVSegFormer)** | 3000x2000 | **class-weighted, mild (^0.25, cap 5)** | **0.651** | **0.652** |

Trained on 336 photos (train + val) and tested on 64 held-out photos from separate places (91.2% pixel accuracy;
test mIoU is over 21 classes because `dog` does not appear in test).

Per class on test:

| Strong (IoU > 0.85) | Middle (0.53 - 0.80) | Hard (< 0.5) |
|---|---|---|
| paved area 0.95, car 0.93, pool 0.93, water 0.92, roof 0.91, grass 0.87, ar-marker 0.87 | person 0.80, gravel 0.72, bald-tree 0.72, rocks 0.67, vegetation 0.65, obstacle 0.63, bicycle 0.58, dirt 0.56, tree 0.54, wall 0.53 | window 0.48, fence 0.28, fence-pole 0.13, door 0.00 |

Full per-class tables and curves: [`results/`](results/README.md).

## Installation

```bash
git clone https://github.com/quoocnhaan/UAVSegFormer.git
cd UAVSegFormer
pip install -r requirements.txt      # install the PyTorch build for your GPU first
```

## Download the weights

The weights (`best.pt`, 256 MB) are on Hugging Face:
[quoocnhaan/UAVSegFormer](https://huggingface.co/quoocnhaan/UAVSegFormer) (non-commercial use only; see
[License](#license)).

```bash
hf download quoocnhaan/UAVSegFormer best.pt --local-dir .
```

## Usage

### Inference

Run this inside the repository folder after downloading `best.pt`:

```python
import numpy as np, torch
from PIL import Image
from transformers import SegformerConfig, SegformerForSemanticSegmentation
from train_seg import MEAN, STD, predict_logits

device = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load("best.pt", map_location=device, weights_only=True)
conf = SegformerConfig.from_pretrained(ck["cfg"]["model"], num_labels=len(ck["names"]))
model = SegformerForSemanticSegmentation(conf).to(device).eval()
model.load_state_dict(ck["model"])

img = np.array(Image.open("photo.jpg").convert("RGB").resize((3000, 2000)), np.float32)
x = torch.from_numpy(((img - np.array(MEAN) * 255) / (np.array(STD) * 255)).transpose(2, 0, 1)).float()[None].to(device)
with torch.no_grad():
    mask = predict_logits(model, x, tile=1024).argmax(1)[0].cpu().numpy()   # (2000, 3000) class id per pixel
```

Class ids, names and colours are in [`classes.csv`](classes.csv). To save visual result sheets to
`data/results/<run>/` (downloads `best.pt` automatically if not present locally; no keys needed):

```bash
python show_results.py final 10
```

### Training

Runs locally from `data/` and [`split.csv`](split.csv) with no keys needed; checkpoints go to `ck/<run>/`:

```bash
python train_seg.py final                # released model: B4, mild weights, train + val
python train_seg.py B4_hires_wloss_mild  # train split only, scored on val
```

Run configs live in `RUNS` at the top of [`train_seg.py`](train_seg.py). Optional flags: `--data-dir PATH` for another
local folder, `--data-repo` / `--model-repo` (with `HF_TOKEN`) for Hugging Face sync, and `--wandb` (or
`WANDB_API_KEY`) for W&B logging.

## Data pipeline

The dataset is not included (its licence forbids redistribution). Download the
[Semantic Drone Dataset](http://dronedataset.icg.tugraz.at), then run:

| Step | Script | What it does |
|---|---|---|
| 1 | `explore_data.py` | Checks folders, class list and mask format |
| 2 | `process_data.py` | Writes 1536x1024 and 3000x2000 images and masks |
| 3 | `group_places.py` | Groups photos of the same place (DINOv2 + SIFT/RANSAC) |
| 4 | `make_split.py` | Builds the place-disjoint [`split.csv`](split.csv) (272 / 64 / 64) |
| 5 | `train_seg.py` | Fine-tunes SegFormer |
| 6 | `eval_tiles.py` | Evaluates tile sizes for tiled inference |

Class ids 0 (`unlabeled`) and 23 (`conflicting`) are ignored in training and scoring.

## Limitations

- **Thin and rare classes are weak:** `door` is 0.00 IoU, and `fence-pole`, `fence` and `window` stay below 0.5 IoU.
- **Small, single-area dataset:** 400 photos from one neighbourhood; other regions, seasons or building styles may do worse.

## Citation

```bibtex
@inproceedings{xie2021segformer,
  title     = {{SegFormer}: Simple and Efficient Design for Semantic Segmentation with Transformers},
  author    = {Xie, Enze and Wang, Wenhai and Yu, Zhiding and Anandkumar, Anima and Alvarez, Jose M. and Luo, Ping},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2021}
}

@misc{semanticdronedataset,
  title        = {Semantic Drone Dataset},
  author       = {{Institute of Computer Graphics and Vision, Graz University of Technology}},
  howpublished = {\url{http://dronedataset.icg.tugraz.at}}
}
```

## License

The code is released under the [MIT License](LICENSE).

- **Example images:** files in `results/examples/` keep the licences of their source photos, noted under each image.
- **Data:** the Semantic Drone Dataset is for non-commercial use only and may not be redistributed.
- **Weights:** derived from NVIDIA's SegFormer weights under the NVIDIA Source Code License for non-commercial use.
