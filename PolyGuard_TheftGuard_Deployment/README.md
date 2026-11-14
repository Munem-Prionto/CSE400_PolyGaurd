# PolyGuard TheftGuard

## Overview

TheftGuard is a short-video activity classifier designed to flag
potential shoplifting-related events for authorized human review.

## Dataset

794 video clips:
- Normal: 363
- Shoplifting: 431

Training: 553
Validation: 117
Testing: 124

Recording-group-aware splitting was used.

## Compared Architectures

- ResNet18 + MLP
- ResNet18 + Temporal 1D-CNN
- ResNet18 + GRU
- ResNet18 + LSTM

The MLP achieved the highest validation macro-F1.

## Final Model Performance

Model: ResNet18 + MLP

- Test Accuracy: 66.13%
- Test Macro-F1: 0.6609
- Shoplifting Precision: 0.7049
- Shoplifting Recall: 0.6418
- ROC-AUC: 0.7717

Test confusion matrix:
- True Negatives: 39
- False Positives: 18
- False Negatives: 24
- True Positives: 43

## Installation

```bash
pip install -r requirements.txt
```

## Video Inference

```bash
python theftguard_inference.py --video sample.mp4 --output predictions.csv
```

Optional parameters:

```bash
python theftguard_inference.py --video sample.mp4 --window 4 --stride 2 --threshold 0.5 --output predictions.csv
```

## Python Integration

```python
from theftguard_inference import TheftGuard

detector = TheftGuard()

results = detector.predict_video(
    "sample.mp4",
    window_seconds=4,
    stride_seconds=2,
    threshold=0.5
)

print(results)
```

The `predict_frames()` method also accepts 16 decoded OpenCV
BGR frames for integration with an existing camera pipeline.

## Model Files

- `models/theftguard_mlp_best.pt` — selected classifier
- `models/resnet18_backbone.pt` — visual feature extractor
- `models/theftguard_1d-cnn_best.pt` — comparison model
- `models/theftguard_gru_best.pt` — comparison model
- `models/theftguard_lstm_best.pt` — comparison model

All classification checkpoints store the feature normalization
statistics used during training.

## Limitations

The model was evaluated on short clips from the source dataset.

External CCTV generalization has not yet been established.
The default threshold of 0.5 has not been calibrated for deployment.

The current implementation uses short overlapping windows.
It is not optimized for multi-camera, real-time inference.

Predictions are requests for human review, not proof of theft.
