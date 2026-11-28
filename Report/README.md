# PolyGuard — CSE400B

**An AI-Powered, Brand-Agnostic Modular Platform for Privacy-First Security Camera Systems**

## Project Team

| Name | Student ID |
|---|---|
| Mashrur Bin Morshed | 2023-2-60-110 |
| Munem Islam Prionto | 2023-2-60-024 |
| Kazi Marufin Rahman | 2023-2-60-155 |
| Shreya Chakma | 2023-2-60-035 |

**Supervisor:** Dr. Sarwar Jahan  
**Department:** Computer Science and Engineering  
**University:** East West University, Bangladesh

## Overview

PolyGuard is an AI-powered surveillance platform that integrates existing security cameras with modular deep learning models. It supports local video processing, dynamic model loading, configurable detection zones, and automated alerts through a unified web dashboard.

## Detection Modules

A total of 16 model architectures were trained and evaluated across four detection modules.

| Module | Models Evaluated |
|---|---|
| Fire & Smoke | Faster R-CNN, YOLOv8s, RetinaNet, YOLOv7 |
| Violence | EfficientNet-B0 + GRU, EfficientNet-B0 + Transformer, R(2+1)D-18, YOLO11m-CLS |
| Package Drop | Faster R-CNN (ResNet-50 and MobileNetV3-Large), RetinaNet, YOLOv5l |
| TheftGuard | ResNet18 + MLP, 1D-CNN, LSTM, GRU |

## Key Features

- RTSP, webcam and recorded video support
- Dynamic loading of supported AI models
- Independent detection module controls
- Custom detection zones and confidence thresholds
- Local inference, event logging and snapshots
- Unified monitoring dashboard

## Research Methodology

- Dataset cleaning, deduplication and leakage prevention
- Transfer learning and model training
- Comparative architecture experimentation
- Evaluation using accuracy, precision, recall and F1 score
- Model integration and prototype testing

## Technology Stack

Python · PyTorch · Torchvision · Ultralytics · OpenCV · FastAPI · HTML · JavaScript · Kaggle

## Project Phases

| Phase | Scope |
|---|---|
| CSE400A | Research, feasibility study and system design |
| CSE400B | Model training, experimentation, implementation and evaluation |
| CSE400C | Further development and refinement |

This branch contains the implementation, experimental work and functional prototype developed during **CSE400B**.

---

*An undergraduate capstone project at East West University.*
