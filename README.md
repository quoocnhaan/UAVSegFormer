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
[Semantic Drone Dataset](http://dronedataset.icg.tugraz.at), and is built for scene understanding in safe drone
flight and landing.

## Examples

Free drone photos that the model never saw in training, each with its unedited prediction. They have no true labels,
so there is no score for them.

![Chapel roof, dry grass, road and a parked car, with the predicted classes](results/examples/chapel_car.jpg)
<sub>Photo: [WPGT 20260825 Sabará Capela do Senhor Bom Jesus 024](https://commons.wikimedia.org/wiki/File:WPGT_20260825_Sabar%C3%A1_Capela_do_Senhor_Bom_Jesus_024.jpg)
by Rkieferbaum, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), cropped and resized. This result image has the same licence.</sub>

![Tiled roofs, trees and bare ground, with the predicted classes](results/examples/chapel_yard.jpg)
<sub>Photo: [WPGT 20260825 Sabará Capela de Santana 008](https://commons.wikimedia.org/wiki/File:WPGT_20260825_Sabar%C3%A1_Capela_de_Santana_008.jpg)
by Rkieferbaum, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), cropped and resized. This result image has the same licence.</sub>

![People sitting on a paved plaza, with the predicted classes](results/examples/plaza_people.jpg)
<sub>Photo: [Family in a plaza from above](https://commons.wikimedia.org/wiki/File:Family_in_a_plaza_from_above_(Unsplash).jpg) by Gabriel Garcia Marengo,
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), cropped and resized.</sub>

These are the better results from five photos tried. Typical mistakes still show: `tree` and `vegetation` get mixed up,
and the car at the top of the second photo is labelled `obstacle`. In a photo left out here, a grey shingle roof was
labelled `paved-area`.

## Highlights

- **Accurate on unseen places:** test mIoU 0.652 and 91.2% pixel accuracy, on places never seen in training.
- **Leak-free split:** the 400 photos revisit the same places many times. Same-place photos are found with
  DINOv2 + SIFT/RANSAC and kept on one side of the split, which cuts same-place twins in test from 86% to 5%.
- **High resolution:** trains on random 768 crops of 3000x2000 photos and predicts in overlapping 1024 tiles,
  so thin things (fence poles, bicycles, people) keep their detail.
- **Rare classes get a fair share:** a mild class-weighted loss lifts fence-pole IoU from 0.07 to 0.21 at no cost
  in pixel accuracy.
- **Multi-GPU and fault-tolerant:** DDP over every GPU; `best.pt` and `last.pt` saved after every epoch, so a
  lost machine resumes where it stopped.
- **One honest number:** every choice was made on val; test was scored once, at the end.

## Results

| Model | Input | Loss | val mIoU | test mIoU |
|---|---|---|---|---|
| SegFormer-B2 | 1536x1024 | cross-entropy | 0.612 | - |
| SegFormer-B4 | 3000x2000 | cross-entropy | 0.636 | - |
| SegFormer-B4 | 3000x2000 | class-weighted, strong (sqrt, cap 10) | 0.648 | - |
| **SegFormer-B4 (UAVSegFormer)** | 3000x2000 | **class-weighted, mild (^0.25, cap 5)** | **0.651** | **0.652** |

The final model was retrained on train + val (336 photos) with the winning setup and scored once on test
(64 photos). Test mIoU is over 21 classes, because `dog` is in no test photo.

Per class on test:

| Strong (IoU > 0.85) | Middle (0.53 - 0.80) | Hard (< 0.5) |
|---|---|---|
| paved area 0.95, car 0.93, pool 0.93, water 0.92, roof 0.91, grass 0.87, ar-marker 0.87 | person 0.80, gravel 0.72, bald-tree 0.72, rocks 0.67, vegetation 0.65, obstacle 0.63, bicycle 0.58, dirt 0.56, tree 0.54, wall 0.53 | window 0.48, fence 0.28, fence-pole 0.13, door 0.00 |

Full per-class tables, training curves and a test of tile sizes:
[`results/`](results/README.md).

## Installation

```bash
git clone https://github.com/quoocnhaan/UAVSegFormer.git
cd UAVSegFormer
pip install -r requirements.txt      # install the PyTorch build for your GPU first
```

## Download the weights

The released model (`best.pt`, 256 MB) is on Hugging Face:
[quoocnhaan/UAVSegFormer](https://huggingface.co/quoocnhaan/UAVSegFormer). No account is needed. The weights are
for non-commercial use only (see [License](#license)).

```bash
hf download quoocnhaan/UAVSegFormer best.pt --local-dir .
```

## Usage

### Inference

Run this in the repository folder, after downloading `best.pt` as above:

```python
import numpy as np, torch
from PIL import Image
from transformers import SegformerConfig, SegformerForSemanticSegmentation
from train_seg import MEAN, STD, predict_logits

ck = torch.load("best.pt", map_location="cpu", weights_only=True)
conf = SegformerConfig.from_pretrained(ck["cfg"]["model"], num_labels=len(ck["names"]))
model = SegformerForSemanticSegmentation(conf).eval()
model.load_state_dict(ck["model"])

img = np.array(Image.open("photo.jpg").convert("RGB").resize((3000, 2000)), np.float32)
x = torch.from_numpy(((img - np.array(MEAN) * 255) / (np.array(STD) * 255)).transpose(2, 0, 1)).float()[None]
with torch.no_grad():
    mask = predict_logits(model, x, tile=1024).argmax(1)[0].numpy()   # (2000, 3000) class id per pixel
```

Class ids, names and colours are in [`classes.csv`](classes.csv). Result sheets (photo, true label, prediction,
wrong pixels in red) for 10 val photos, written to `data/results/<run>/`:

```bash
BEST_PT=best.pt python show_results.py B4_hires_wloss_mild 10
```

### Training

`train_seg.py` runs on any machine with one or more NVIDIA GPUs and uses all of them (DDP via `torchrun`,
started for you). It reads `HF_TOKEN` and `WANDB_API_KEY` from the environment or a `.env` file.

```bash
python train_seg.py final                # the released model: B4, mild weights, train + val
python train_seg.py B4_hires_wloss_mild  # the same setup on train only, scored on val
SMOKE=1 python train_seg.py              # quick check on 8 photos, small crops, no uploads
```

All runs are defined in `RUNS` at the top of [`train_seg.py`](train_seg.py). Training settings: AdamW (lr 6e-5,
head 10x), 1-epoch warm-up then poly decay, batch 8, 40 epochs, mixed precision, flips, 90-degree turns, scale
0.75-1.5 and colour jitter. On two T4 GPUs one run takes 2.5 to 3 hours.

## Data pipeline

The dataset is not included (its licence forbids redistribution). Download it from the
[Semantic Drone Dataset](http://dronedataset.icg.tugraz.at) site, then:

| Step | Script | What it does |
|---|---|---|
| 1 | `explore_data.py` | First look: folders, class list, mask format |
| 2 | `process_data.py` | Checks photos and masks; writes 1536x1024 and 3000x2000 versions |
| 3 | `group_places.py` | Finds photos of the same place (DINOv2 candidates, SIFT + RANSAC proof) |
| 4 | `make_split.py` | Splits by place, with the least overlap: [`split.csv`](split.csv) (272 / 64 / 64) |
| 5 | `train_seg.py` | Fine-tunes SegFormer |
| 6 | `eval_tiles.py` | Compares tile sizes and blends for predicting big photos |

Class ids 0 (`unlabeled`) and 23 (`conflicting`) are ignored in training and scoring. `kaggle/*.json` holds the
Kaggle kernel settings used to run steps 1, 2, 5 and 6.

## Project structure

```text
UAVSegFormer/
├── train_seg.py       training (single GPU or DDP), all run settings, tiled prediction
├── show_results.py    result sheets: photo, label, prediction, errors
├── eval_tiles.py      tile-size test for big photos
├── explore_data.py, process_data.py, group_places.py, make_split.py    data pipeline
├── split.csv          fixed train / val / test split by place
├── classes.csv        class ids, names, colours
├── kaggle/            Kaggle kernel settings
└── results/           per-class tables, curves, histories, example predictions
```

## Limitations

- **Thin and rare classes are weak:** door is never found (from above, a door is a thin strip of wall), and
  fence-pole, fence and window stay below 0.5 IoU.
- **Small data:** 400 photos of one neighbourhood, so single-class numbers move a lot between val and test.
- **One neighbourhood:** all photos come from one area; other regions, seasons or building styles may do worse.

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

## Acknowledgements

[SegFormer](https://github.com/NVlabs/SegFormer) (NVIDIA), [Hugging Face Transformers](https://github.com/huggingface/transformers),
[DINOv2](https://github.com/facebookresearch/dinov2) (Meta), PyTorch, OpenCV and Weights & Biases.

## License

The code is released under the [MIT License](LICENSE).

- **Example images:** the files in `results/examples/` keep the licences of their photos, given under each image.
- **Data:** the Semantic Drone Dataset is for non-commercial use only, needs credit, and may not be
  redistributed, so this repository holds no dataset photos or labels: get them from the dataset's site.
- **Weights:** the model starts from NVIDIA's SegFormer weights, released under the NVIDIA Source Code License
  for non-commercial use. Check those terms before using the weights commercially.
