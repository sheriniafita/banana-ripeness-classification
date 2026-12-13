# Banana Ripeness Classification with Pixel RF Brown Spot Detection

Code and data for the article:

> Sherinia Fita Uswatun Fariha, Umi Salamah, and Muhammad Fahmy Nadhif, "Classification of Banana Ripeness Levels Based on Color, Brown Spot, and Peel Texture Features Using an Ensemble Voting Method," *International Journal of Advances in Data and Information Systems* (submitted).

## Overview

The work consists of two Kaggle notebooks that are run in order.

1. **Brown spot detection** (`notebooks/01_brown_spot_detection.ipynb`)
   A pixel-level Random Forest (Pixel RF) detects brown spots on the banana peel. It is evaluated with leave-one-image-out validation on 20 manually annotated images and compared with five methods: Global Otsu, Local Otsu, Adaptive Mean, Adaptive Gaussian, and Fuzzy C-Means. The parameters of the comparison methods are chosen with a grid search inside the notebook. The trained Pixel RF is saved as `rf_brown_spot_final.joblib`.

2. **Ripeness classification** (`notebooks/02_ripeness_classification.ipynb`)
   Each image is enhanced with CLAHE and the banana is segmented with K-Means clustering. The Pixel RF is used to compute the Brown Spot Ratio (BSR). In total, 34 features are extracted: 18 color statistics (RGB, HSV, and CIELAB), the BSR, and 15 GLCM texture features. A correlation filter and RFECV reduce them to 12 features. The final model is a soft voting ensemble of Extra Trees and SVM trained with SMOTE, which classifies four classes: unripe, ripe, overripe, and rotten.

All random seeds are fixed, so re-running the notebooks gives the same results, except for the time measurements.

## Repository structure

```
.
├── notebooks/
│   ├── 01_brown_spot_detection.ipynb
│   └── 02_ripeness_classification.ipynb
├── data/
│   ├── ground_truth_masks/
│   │   ├── labelmap.txt
│   │   └── SegmentationClass/        # 20 brown spot masks (PNG)
│   └── features/
│       ├── train_feature.csv         # 34 features of the 11,793 training images
│       └── test_feature.csv          # 34 features of the 562 test images
├── models/
│   └── rf_brown_spot_final.joblib    # trained Pixel RF
├── results/
│   ├── brown_spot/                   # tables and figures from notebook 1
│   └── classification/               # tables and figures from notebook 2
├── requirements.txt
└── LICENSE
```

## Data

- **Images.** Banana Ripeness Classification Dataset (13,478 images, four classes), available on Kaggle: https://www.kaggle.com/datasets/shahriar26s/banana-ripeness-classification-dataset. The images are not included in this repository.
- **Ground truth masks.** 20 images from the validation split (5 per class) were annotated in CVAT. Brown spot pixels are red (255, 0, 0) and all other pixels are background.
- **Feature files.** The 34 features of every training and test image, produced by the cell `### EXTRACT 34 FEATURES TO CSV ###` in notebook 2.

## How to run

The notebooks were written for Kaggle and run on CPU only. They read inputs from `/kaggle/input` and write outputs to `/kaggle/working`.

### 1. Brown spot detection

1. Import `notebooks/01_brown_spot_detection.ipynb` into Kaggle (File → Import Notebook).
2. Add two inputs: the banana dataset above, and the folder `data/ground_truth_masks` uploaded as a Kaggle dataset. The notebook finds both automatically by searching for the `valid/unripe` folder and the `SegmentationClass` folder.
3. Run all cells. The outputs are saved in `/kaggle/working/brown_spot_results`, including `rf_brown_spot_final.joblib`.

### 2. Ripeness classification

1. Import `notebooks/02_ripeness_classification.ipynb` into Kaggle.
2. Add the inputs: the banana dataset, and `rf_brown_spot_final.joblib` (from step 1 or from `models/`).
3. Optional: add `train_feature.csv` and `test_feature.csv` from `data/features` to skip feature extraction.
4. If the dataset is mounted at a different path, change `base_dir` in the cell `### DATASET CONFIGURATION AND LOADING ###`.
5. Run all cells. The outputs are saved in `/kaggle/working/two_stage`, including the final model `model_final.joblib`.

## Results and trained models

- `results/` contains the tables (CSV) and figures produced by the two notebooks. These are the source of the numbers reported in the article.
- `models/rf_brown_spot_final.joblib` is the trained Pixel RF.
- The final classification model (`model_final.joblib`, about 290 MB) is larger than the GitHub file size limit, so it is attached as an asset to Release v1.0.0 of this repository.

## Requirements

The notebooks were run on Kaggle with Python 3 (CPU only). The package versions are listed in `requirements.txt`. To install them in another environment:

```
pip install -r requirements.txt
```

## Citation

If you use this code or the ground truth masks, please cite the article above. The full reference will be added after publication.

## License

The code is released under the MIT License (see `LICENSE`).
