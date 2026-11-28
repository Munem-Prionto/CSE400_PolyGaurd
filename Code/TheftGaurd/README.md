# PolyGuard TheftGuard

## Overview
TheftGuard is a video-based shoplifting activity classification
module developed for the PolyGuard CCTV security platform.

It classifies short video clips into:
- Normal (0)
- Potential Shoplifting (1)

Predictions are intended for authorized human review, not
automatic determination of theft or criminal intent.

## Dataset
Public shoplifting and normal-activity video dataset:
https://zenodo.org/records/10149996

Total: 794 videos
- Normal: 363
- Shoplifting: 431

Recording-group-independent split:
- Training: 553 videos
- Validation: 117 videos
- Testing: 124 videos

## Feature Extraction
Pretrained ResNet18 (ImageNet)
- 16 uniformly sampled frames per video
- 512 visual features per frame
- Feature shape: (16, 512)

## Compared Architectures
1. ResNet18 + MLP
2. ResNet18 + Temporal 1D-CNN
3. ResNet18 + GRU
4. ResNet18 + LSTM

## Selected Model
ResNet18 + MLP
Checkpoint: models/theftguard_mlp_best.pt

## Validation Results
MLP:
- Accuracy: 0.7692
- Macro-F1: 0.7668

## Independent Test Results
- Accuracy: 0.6613
- Precision: 0.7049
- Recall: 0.6418
- Macro-F1: 0.6609
- ROC-AUC: 0.7717

Confusion matrix:
- True negatives: 39
- False positives: 18
- False negatives: 24
- True positives: 43

## Inference Requirements
The .pt checkpoints contain temporal classification model
weights and training-set feature normalization statistics.

They are NOT standalone video-to-prediction models.

Integration requires:
1. Loading pretrained ResNet18 feature extraction weights.
2. Sampling 16 frames from each input video window.
3. Applying the same ImageNet preprocessing.
4. Extracting 512 visual features per frame.
5. Applying the stored feature normalization.
6. Running the selected MLP classifier.

## Limitations
- Moderate generalization to independent recordings.
- False-positive and missed-event rates remain substantial.
- No independent CCTV-domain evaluation has been conducted.
- Predictions do not establish criminal intent.
