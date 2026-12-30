# Results

## Final: test score

The winner on val (B4_hires_wloss_mild) was retrained on **train + val** (336 photos) for the same 40 epochs, with no
choices made on test. Test (64 photos, places never seen in training) was scored **once**, after the last epoch.

| | test mIoU | pixel acc | test loss |
|---|---|---|---|
| **final** | **0.652** | 0.912 | 0.318 |

mIoU over 21 classes: `dog` is not in any test photo. Per class, next to the same setup's val score (trained on
train only, so the two columns are different models on different photos):

| class | val (B4_hires_wloss_mild) | test (final) |
|---|---|---|
| paved-area | 0.935 | 0.953 |
| car | 0.969 | 0.933 |
| pool | 0.932 | 0.928 |
| water | 0.685 | 0.915 |
| roof | 0.928 | 0.912 |
| grass | 0.969 | 0.871 |
| ar-marker | 0.569 | 0.866 |
| person | 0.861 | 0.797 |
| gravel | 0.888 | 0.724 |
| bald-tree | 0.219 | 0.722 |
| rocks | 0.616 | 0.675 |
| vegetation | 0.774 | 0.652 |
| obstacle | 0.566 | 0.630 |
| bicycle | 0.756 | 0.582 |
| dirt | 0.528 | 0.562 |
| tree | 0.791 | 0.545 |
| wall | 0.553 | 0.534 |
| window | 0.487 | 0.476 |
| fence | 0.235 | 0.283 |
| fence-pole | 0.214 | 0.130 |
| door | 0.000 | 0.001 |
| dog | 0.843 | not in test |

- Test agrees with val overall (0.652 vs 0.651), so the val choices did not overfit val.
- Classes move a lot between the two because each split has only 15 places: water, ar-marker and bald-tree are much
  better on test, tree, gravel and bicycle worse. Read single-class numbers as rough.
- The weak classes are the same: door (0), fence-pole, fence, window.

## Runs on val

All numbers in this section are on the **val** split (64 photos, 15 places), used to choose the setup.
Score: IoU per class and mIoU over the 22 scored classes (`unlabeled` and `conflicting` are ignored).

| run | what | best epoch | val mIoU | pixel acc | val loss |
|---|---|---|---|---|---|
| B2_base | SegFormer-B2, 1536x1024 photos, 50 epochs | 36 | 0.612 | 0.912 | 0.312 |
| B4_hires | SegFormer-B4, 3000x2000 photos (val in 1024 tiles), 40 epochs | 36 | 0.636 | 0.925 | 0.242 |
| B4_hires_wloss | B4_hires + class-weighted loss: sqrt(median share / class share), cap 10 | 34 | 0.647 | 0.920 | 0.270 |
| B4_hires_wloss_mild | B4_hires + milder weights: (median share / class share)^0.25, cap 5 | 34 | **0.651** | 0.926 | 0.242 |

Shared settings: ADE20K weights, whole network trained (body lr 6e-5, head 6e-4), AdamW, 1-epoch warm-up then
poly decay, batch 8, 768 crops, flips + 90 degree turns + scale 0.75-1.5 + colour jitter, Kaggle T4.
B4_hires changes two things at once (model and photo size), so its gain cannot be split between them.
Val loss is always unweighted, so the runs compare.

![curves](curves.png)

## IoU per class (best epoch)

| class | B2_base | B4_hires | B4_hires_wloss | B4_hires_wloss_mild |
|---|---|---|---|---|
| grass | 0.972 | 0.969 | 0.972 | 0.969 |
| car | 0.980 | 0.970 | 0.959 | 0.969 |
| paved-area | 0.916 | 0.934 | 0.926 | 0.935 |
| pool | 0.927 | 0.937 | 0.924 | 0.932 |
| roof | 0.925 | 0.944 | 0.930 | 0.928 |
| gravel | 0.869 | 0.889 | 0.884 | 0.888 |
| person | 0.815 | 0.854 | 0.854 | 0.861 |
| dog | 0.745 | 0.642 | 0.801 | 0.843 |
| tree | 0.714 | 0.752 | 0.782 | 0.791 |
| vegetation | 0.738 | 0.759 | 0.769 | 0.774 |
| bicycle | 0.778 | 0.778 | 0.682 | 0.756 |
| water | 0.672 | 0.670 | 0.707 | 0.685 |
| rocks | 0.563 | 0.645 | 0.590 | 0.616 |
| ar-marker | 0.479 | 0.596 | 0.642 | 0.569 |
| obstacle | 0.426 | 0.561 | 0.517 | 0.566 |
| wall | 0.474 | 0.541 | 0.515 | 0.553 |
| dirt | 0.466 | 0.512 | 0.542 | 0.528 |
| window | 0.529 | 0.543 | 0.478 | 0.487 |
| fence | 0.183 | 0.186 | 0.264 | 0.235 |
| bald-tree | 0.256 | 0.229 | 0.200 | 0.219 |
| fence-pole | 0.035 | 0.071 | 0.308 | 0.214 |
| door | 0.000 | 0.000 | 0.000 | 0.000 |

`car` and `pool` are in only 3 and 1 val photos, `dog` in one place: those three numbers are noisy.

## What the runs show

- Big surfaces (grass, paved area, roof, pool, gravel) and cars are near solved (0.88-0.97).
- B4 + higher resolution helps mid-size things most: obstacle, ar-marker, rocks, wall.
- The class-weighted loss lifts thin and rare classes (fence-pole 0.07 -> 0.31, fence 0.19 -> 0.26) and costs
  some others (bicycle -0.10, window -0.07, rocks -0.06): rare classes now get claimed where they are not
  (in val photo 003, bicycle and bald-tree are over-predicted).
- Milder weights keep most of that gain (fence-pole 0.21, fence 0.24) and win back bicycle, obstacle and rocks,
  with no loss in pixel accuracy or val loss: the best run, and the most stable (last 5 epochs 0.643-0.647).
- Door stays at 0: real doors are called wall (90%), and the doors the model does predict are really windows
  (94%). Only 24 train photos have a door; from above a door is a thin strip of wall.
- Overfitting is mild: val loss is flat after about epoch 30.

## Predicting big photos in tiles (B4_hires, no retraining)

The 3000x2000 photos are predicted in tiles because one pass does not fit in GPU memory. Tile / stride in pixels;
gauss = tile centres count more than edges; +ctx2 = also the whole photo at half size, blended in.

| option | val mIoU | change | pixel acc |
|---|---|---|---|
| 1024/768 (as trained) | 0.6356 | +0.0000 | 0.9251 |
| 1024/512 | 0.6362 | +0.0007 | 0.9261 |
| 1024/512 gauss | 0.6354 | -0.0002 | 0.9260 |
| 1536/1152 | 0.6115 | -0.0241 | 0.9215 |
| 1536/768 gauss | 0.6135 | -0.0221 | 0.9227 |
| 2048/1024 gauss | 0.5799 | -0.0557 | 0.9107 |
| 1024/512 gauss +ctx2 | 0.6374 | +0.0018 | 0.9315 |
| 1536/768 gauss +ctx2 | 0.6227 | -0.0129 | 0.9278 |
| whole | out of GPU memory | | |

Bigger tiles are worse: the model was trained on 768 crops and works best at about that view. The whole-photo
blend helps big things (tree +0.05, wall +0.07) and hurts thin ones (fence, fence-pole), so mIoU barely moves.
Tiling is not where the errors are; scoring keeps 1024 / 768.

## Result sheets

`show_results.py` makes a sheet per photo: photo | true label | prediction | wrong pixels in red | classes with
true % and predicted %, for 10 val photos evenly spaced over the sorted val ids (not hand-picked). They are not in
this repo, because they show Semantic Drone Dataset photos, which may not be redistributed.

Histories: `<run>_history.csv` (`final` has test metrics at epoch 40 only); final test: `final_test.json`; tile test: `B4_hires_eval_tiles.json`. Weights: [quoocnhaan/UAVSegFormer](https://huggingface.co/quoocnhaan/UAVSegFormer).
