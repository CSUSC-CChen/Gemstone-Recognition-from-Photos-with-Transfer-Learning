# Gemstone Recognition from Photos

Identify a gemstone from a single photo, out of 87 classes, using classical features, a CNN trained from scratch, and transfer learning from an ImageNet-pretrained ResNet-50. The final model is tested on the Kaggle test set and on a real-world test set of stones I photographed at the Natural History Museum of Los Angeles County.

Course project for CSCI 467 (Introduction to Machine Learning), University of Southern California, Fall 2026. Author: Cindy Chen.

## Results

Hyperparameters and every design choice were made on a held-out dev set. Each test set was used once.

| Method | Kaggle test top-1 | Kaggle test top-5 | Museum top-1 (per stone) | Museum top-5 (per stone) |
|---|---:|---:|---:|---:|
| Random Forest (color + texture features) | 69.7 | 95.0 | 7.4 | 35.2 |
| Small CNN trained from scratch (midterm) | 69.7 | 95.3 | not run | not run |
| DINOv2, frozen, linear probe | 69.4 | 89.3 | 14.8 | 37.0 |
| ResNet-50, frozen, linear probe | 67.5 | 89.8 | 14.8 | 35.2 |
| ResNet-50, `layer3`-`layer4` fine-tuned, 1 seed | 81.3 | 95.9 | 13.0 | 37.0 |
| **Final: 3 seeds + test-time augmentation** | **84.3** | **96.7** | 9.3 | 40.7 |

All numbers are percentages. Kaggle test: 363 images. Museum: 54 stones (57 photos) from 22 classes; one stone is worth 1.9 points, so differences of a few stones between methods are not meaningful.

Main findings:

* Fine-tuning a pretrained network beats classical features, a scratch CNN, and frozen ResNet-50 or DINOv2 features. Training the last one or two ResNet stages is enough.
* Mixup and stronger weight decay did not help. A three-seed ensemble with test-time augmentation added about 3 points.
* On the 68 classes and 284 test images used by Chow and Reyes-Aldasoro (2022), the final model reaches 87.7% top-1, against their reported 69.4%. My reimplementation of their Random Forest scores 73.59% on the same images.
* On museum photos, every model drops to between 7% and 15% top-1.
* Part of the drop comes from the data: each Kaggle class shows a narrow range of colors (Kaggle topaz is pale blue, Kaggle spinel is black). A stone's measured color distance from its class's training images correlates with how low the model ranks the true class (Spearman rho = 0.40, p = 0.003). The rest of the drop is not explained by this study.

Full tables and figures are in `results/midterm/` and `results/final/`. The write-ups are in `report/`.

## Repository layout

```
gemstone-recognition/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── gemstone_midterm.ipynb   baselines, scratch CNN, ResNet-50, first error analysis
│   └── gemstone_final.ipynb     freezing depth, regularization, ensemble + TTA, DINOv2,
│                                museum evaluation, second error analysis, Grad-CAM
├── scripts/
│   ├── make_splits.py           recreates the train/dev/test split without training
│   ├── build_museum_set.py      turns raw museum photos + manifest into the test set
│   └── color_distance.py        measures each museum stone's color distance from its class
├── data/
│   ├── splits/                  train.csv, dev.csv, test.csv
│   └── museum/                  museum test set: labels.csv, manifest.csv (photos withheld)
├── results/
│   ├── midterm/                 midterm metrics, LaTeX tables, figures
│   └── final/                   final metrics, tables, figures, per-stone museum results
└── report/
    ├── midterm/                 LaTeX source of the midterm report
    └── final/                   LaTeX source of the final report
```

Model weights are not in the repo because of their size.

## Data

* **Kaggle Gemstones Images** by Daria Chemkaeva: https://www.kaggle.com/datasets/lsind18/gemstones-images
  About 3,200 images in 87 classes, with a provided train and test folder. According to the dataset description, most images were collected from minerals.net and rasavgems.com.
* **Split.** The provided test folder is the test set. A stratified 15% of the training folder (random seed 467) is the dev set. This gives 2,427 train, 429 dev, and 363 test images. The exact file lists are in `data/splits/`.
* **Museum test set.** 57 photos of 54 cut stones on display in the Robert Procop Gem and Mineral Hall, Natural History Museum of Los Angeles County, labeled from the display cards. Used only for testing. The photos are not in this public repository while museum permission is pending; available on request. See `data/museum/README.md`.

## How to reproduce

Install the local requirements once:

```
pip install -r requirements.txt
```

**1. Data split** (seconds, no GPU):

```
python scripts/make_splits.py
```

**2. Midterm experiments** (Colab T4 GPU, about 40 to 60 minutes): open `notebooks/gemstone_midterm.ipynb` in Google Colab, choose Runtime > Change runtime type > T4 GPU, then Runtime > Run all. The `results.zip` it downloads matches `results/midterm/`.

**3. Final experiments** (Colab T4 GPU, about 1 to 1.5 hours):

The museum photos are not public (see `data/museum/README.md`), so without them the museum evaluation cannot be rerun; the per-stone results are in `results/final/`. All Kaggle experiments run as described.

1. Zip the museum test set: in `data/museum/`, select `photos` and `labels.csv` (and `viewpoint`, if you have it), and compress them into `museum.zip`. The viewpoint photos are not in git because they still contain location data; without them the notebook skips the viewpoint test and everything else runs the same.
2. Open `notebooks/gemstone_final.ipynb` in Colab, choose a T4 GPU, and Run all.
3. Allow Google Drive access when asked (trained models are saved there, so a disconnect does not lose them), then upload `museum.zip` with the upload button that appears under the cell.
4. The `results.zip` it downloads matches `results/final/`.

**4. Color distance analysis** (minutes, no GPU, needs step 1, `results/final/museum_per_stone.csv`, and the museum photos):

```
python scripts/color_distance.py
```

It writes `results/final/color_distance.csv` and `results/final/color_distance_k.csv`.

**5. Reports:** compile `report/midterm/main.tex` or `report/final/main.tex` with pdflatex and bibtex. They read numbers, tables, and figures from `results/`.

## Status

* [x] Proposal
* [x] Midterm report: baselines, scratch CNN, and ResNet-50 transfer learning
* [x] Final experiments: freezing depth, regularization, ensemble + TTA, DINOv2, museum test set, color distance analysis
* [x] Final report: submit
