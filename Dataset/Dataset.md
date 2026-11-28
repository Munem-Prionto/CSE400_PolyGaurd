# PolyGuard — Datasets

This directory documents the public datasets used for training and evaluating the four detection modules developed during CSE400B.

## Dataset Sources

| Detection Module | Dataset | Source |
|---|---|---|
| Fire & Smoke | ISFire-4 | [Hugging Face](https://huggingface.co/datasets/shahriar-5/ISFire-4) |
| Violence | Real Life Violence Situations (RLVS) | [Kaggle](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) |
| Package Drop | Package at Front Door (v2) | [Roboflow](https://universe.roboflow.com/package-detection/package-at-front-door/dataset/2) |
| TheftGuard | Development of Dataset for Detection of Various Events | [Zenodo](https://zenodo.org/records/10149996) |

## Dataset Distribution

The following counts represent the datasets after cleaning and preprocessing.

| Dataset | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Fire & Smoke | 7,366 | 5,047 | 1,262 | 1,057 |
| Violence | 1,986 | 1,386 | 300 | 300 |
| Package Drop | 1,293 | 915 | 191 | 187 |
| TheftGuard | 794 | 553 | 117 | 124 |

**Note:** R(2+1)D-18 and YOLO11m-CLS used an alternative split of 1,390 training, 298 validation and 298 test videos.

## Dataset Preparation

- Corrupted file inspection
- MD5-based duplicate detection
- Scene-wise and recording-wise grouping
- Data leakage prevention
- Stratified splitting for video datasets
- Reproducible splits using fixed random seeds

## Dataset Access

Download the datasets directly from their respective sources and configure the dataset paths in the corresponding training notebooks.

## Licensing and Attribution

All datasets belong to their respective creators. Users must comply with the original dataset licenses, usage restrictions and citation requirements.

---

**PolyGuard — CSE400B**  
East West University, Bangladesh