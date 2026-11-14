# PolyGuard ExamGuard — Final Experiment Report

## 1. Research Objective

Compare appearance-based, pose-based, and multimodal video activity recognition models.

## 2. Dataset

- Dataset: ExamCheating_MultiV
- Selected videos: 138
- Training videos: 96
- Validation videos: 21
- Testing videos: 21
- Classes: normal, copying, gesture, mobile, notes
- Split: approximately 70/15/15

## 3. Feature Representations

- ResNet18: 16 frames × 512 features
- YOLO11n-Pose: 16 frames × 51 features
- Motion-aware pose: 16 frames × 85 features

## 4. Architecture Comparison

| Model                        | Checkpoint                |   Parameters |   Best Epoch |   Validation Accuracy |   Validation Macro-F1 |   Normal Recall |
|:-----------------------------|:--------------------------|-------------:|-------------:|----------------------:|----------------------:|----------------:|
| ResNet18 + 1D-CNN            | resnet18_cnn_best.pt      |       221701 |           22 |                0.7143 |                0.6889 |        nan      |
| FusionNet — Confidence-aware | fusion_confidence_best.pt |       252165 |           14 |                0.6667 |                0.6533 |        nan      |
| FusionNet — Motion-aware     | fusion_motion_best.pt     |       258693 |           13 |                0.6667 |                0.6533 |          0.5000 |
| FusionNet — Concatenation    | fusion_concat_best.pt     |       252165 |           15 |                0.6667 |                0.6400 |        nan      |
| ResNet18 + MLP               | resnet18_mlp_best.pt      |       164869 |           17 |                0.6667 |                0.6032 |        nan      |
| FusionNet — Compact          | fusion_compact_best.pt    |       114821 |           25 |                0.6667 |                0.5943 |          0.5000 |
| Pose CNN — 85 features       | pose85_cnn_best.pt        |        22725 |            3 |                0.5238 |                0.4697 |          1.0000 |
| YOLO Pose + CNN              | pose_cnn_best.pt          |        44677 |            1 |                0.5238 |                0.4141 |        nan      |
| YOLO Pose + MLP              | pose_mlp_best.pt          |        15237 |            9 |                0.4286 |                0.3758 |        nan      |
| ResNet18 + GRU               | resnet18_gru_best.pt      |       113221 |            2 |                0.3810 |                0.3678 |        nan      |
| Pose CNN — 51 features       | pose51_cnn_best.pt        |        16197 |            5 |                0.3810 |                0.3343 |          0.5000 |
| YOLO Pose + GRU              | pose_gru_best.pt          |        24709 |            5 |                0.3333 |                0.2832 |        nan      |

## 5. Best Validation Model

- Model: ResNet18 + 1D-CNN
- Validation macro-F1: 0.6889
- Validation accuracy: 0.7143
- Parameters: 221,701
- Checkpoint: resnet18_cnn_best.pt

## 6. Held-Out Test Evaluation

- Selected tested model: ResNet18 + 1D-CNN
- Test accuracy: 0.5714
- Test macro-F1: 0.5621
- Test videos: 21

Only the selected ResNet18 CNN was evaluated on the held-out test set.

## 7. Ablation Studies

### Fusion modality ablation

| Experiment     |   Accuracy |   Macro-F1 |   Normal Recall |
|:---------------|-----------:|-----------:|----------------:|
| Both streams   |     0.6667 |     0.6533 |          0.5000 |
| Without pose   |     0.6190 |     0.5600 |          0.5000 |
| Without visual |     0.1905 |     0.0640 |          0.0000 |

### Fusion pose shuffling

|   accuracy |   macro_f1 |
|-----------:|-----------:|
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6190 |     0.5600 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |
|     0.6667 |     0.6533 |

### Motion feature ablation

| Experiment      |   Accuracy |   Macro-F1 |   Normal Recall |
|:----------------|-----------:|-----------:|----------------:|
| Original motion |     0.6667 |     0.6533 |          0.5000 |
| Without motion  |     0.6667 |     0.6533 |          0.5000 |
| Shuffled motion |     0.6667 |     0.6533 |          0.5000 |

### Pose feature comparison

| Model      |   Features |   Parameters |   Best Epoch |   Val Accuracy |   Val Macro-F1 |   Normal Recall |
|:-----------|-----------:|-------------:|-------------:|---------------:|---------------:|----------------:|
| pose51_cnn |         51 |        16197 |            5 |         0.3810 |         0.3343 |          0.5000 |
| pose85_cnn |         85 |        22725 |            3 |         0.5238 |         0.4697 |          1.0000 |

## 8. Research Findings

1. ResNet18 + 1D-CNN achieved the highest observed validation macro-F1.

2. The selected visual CNN showed a substantial validation-to-test performance gap.

3. Confidence-aware FusionNet did not surpass the visual-only CNN.

4. Pose-shuffling experiments did not establish a clear benefit from correctly matched pose features.

5. Explicit displacement improved pose-only CNN validation performance.

6. Motion features did not change the motion-aware FusionNet's validation classifications in the reported ablation.

7. Several models exhibited evidence of overfitting.

## 9. Limitations

- Small training and evaluation datasets
- Possible recording-session and participant overlap
- Filename-derived labels require source verification
- Missing or unreliable pose keypoints
- Unequal video duration and sampling intervals
- Repeated reuse of a small validation split
- Primarily single-seed experiments
- Lack of independent real-world CCTV evaluation

## 10. Conclusions

The visual temporal CNN remains the strongest observed baseline under the current experimental setup.

The custom fusion architectures did not consistently improve validation performance.

Additional data quality checks, source-separated evaluation, and independent testing are necessary before drawing strong generalization conclusions.

ExamGuard predictions should support human review rather than serve as automated misconduct judgments.

## 11. Recommended Future Work

- Verify dataset annotations and recording identities
- Build recording-separated evaluation splits
- Evaluate on independently collected videos
- Test multiple random seeds
- Measure normal-activity false-alert rates
- Improve temporal pose representations
- Evaluate the complete video inference pipeline
