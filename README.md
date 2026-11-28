<div align="center">

# PolyGuard

### An AI-Powered, Brand-Agnostic Modular Platform for Privacy-First Security Camera Systems

![Capstone](https://img.shields.io/badge/Undergraduate-Capstone-111111?style=for-the-badge)
![University](https://img.shields.io/badge/East%20West-University-005A9C?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-In%20Development-orange?style=for-the-badge)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)

[Overview](#overview) · [Project Team](#project-team) · [Branches](#project-branches) · [Architecture](#system-architecture) · [Getting Started](#getting-started)

</div>

---

## Project Team

| Name | Student ID |
|:---|:---:|
| Mashrur Bin Morshed | `2023-2-60-110` |
| Munem Islam Prionto | `2023-2-60-024` |
| Kazi Marufin Rahman | `2023-2-60-155` |
| Shreya Chakma | `2023-2-60-035` |

**Supervisor:** Dr. Sarwar Jahan, Associate Professor  
**Department:** Computer Science and Engineering  
**University:** East West University, Bangladesh

### Contribution Note

> [!NOTE]
> GitHub contribution statistics and commit history do not necessarily reflect the individual contributions of team members. Repository uploads and updates were handled by team members on a rotational basis. Actual contributions include research, model development, experimentation, software implementation, documentation and evaluation, as documented in the respective capstone reports.

---

## Overview

PolyGuard is a modular AI-powered video analytics platform that transforms conventional security cameras into intelligent surveillance systems.

By separating camera hardware from AI detection capabilities, PolyGuard enables users to integrate trained deep learning models, customize detection settings and monitor events while keeping video processing entirely local.

<div align="center">

| Model Configurations | Detection Modules | Public Datasets | Capstone Phases |
|:---:|:---:|:---:|:---:|
| **16** | **4** | **4** | **3** |

</div>

## Project Branches

> [!NOTE]
> The main branch serves as the central project overview. Source code, research documentation, training notebooks and experimental results are maintained in their respective academic branches.

| Phase | Scope | Status |
|:---:|:---|:---:|
| [**CSE400A**](../../tree/400A) | Research, literature review, feasibility analysis and system design | ![Completed](https://img.shields.io/badge/Completed-228B22?style=flat-square) |
| [**CSE400B**](../../tree/400B) | Model experimentation, platform implementation and evaluation | ![Completed](https://img.shields.io/badge/Completed-228B22?style=flat-square) |
| [**CSE400C**](../../tree/400C) | Further development, optimization and refinement | ![Upcoming](https://img.shields.io/badge/Upcoming-gray?style=flat-square) |

## Core Features

- **Brand Agnostic:** Compatible with RTSP cameras, webcams and recorded videos.
- **Modular Architecture:** Independent and replaceable AI detection modules.
- **Privacy First:** Local video processing without cloud dependency.
- **Dynamic Model Loading:** Integration of supported trained model files.
- **Custom Detection Zones:** User-defined regions of interest.
- **Intelligent Monitoring:** Configurable confidence thresholds, alerts and event logging.
- **Unified Dashboard:** Centralized configuration and monitoring of detection modules.

## System Architecture

```mermaid
flowchart LR
    A[Video Source] --> B[Video Processing]
    B --> C[Inference Pipeline]
    C --> D[Detection Modules]
    D --> E[Event Manager]
    E --> F[Dashboard]
    G[Model Library] --> D
```

## Detection Modules

| Module | Task | Models Compared |
|:---|:---|:---:|
| Fire & Smoke | Object Detection | 4 |
| Violence | Video Classification | 4 |
| Package Drop | Object Detection | 4 |
| TheftGuard | Video Classification | 4 |
| **Total** | | **16** |

<details>
<summary><b>View evaluated model architectures</b></summary>

### Fire & Smoke Detection

- Faster R-CNN with ResNet-50
- RetinaNet with ResNet-50 FPN
- YOLOv8s
- YOLOv7

### Violence Detection

- EfficientNet-B0 + GRU
- EfficientNet-B0 + Transformer
- R(2+1)D-18
- YOLO11m-CLS

### Package Drop Detection

- Faster R-CNN with ResNet-50
- Faster R-CNN with MobileNetV3-Large
- RetinaNet with ResNet-50 FPN
- YOLOv5l

### TheftGuard

- ResNet18 + MLP
- ResNet18 + 1D-CNN
- ResNet18 + LSTM
- ResNet18 + GRU

</details>

## Research Methodology

```mermaid
flowchart LR
    A[Data Collection] --> B[Data Cleaning]
    B --> C[Data Splitting]
    C --> D[Model Training]
    D --> E[Evaluation]
    E --> F[Integration]
```

The research focuses on:

- Transfer learning and deep learning architectures
- Comparative model experimentation
- Spatial and temporal feature extraction
- Dataset cleaning and data leakage prevention
- Reproducible experimental evaluation
- Practical integration of trained AI models

## Datasets

| Dataset | Detection Module | Usable Samples |
|:---|:---|---:|
| ISFire-4 | Fire & Smoke | 7,366 |
| Real Life Violence Situations (RLVS) | Violence | 1,986 |
| Package at Front Door | Package Drop | 1,293 |
| Development of Dataset for Detection of Various Events | TheftGuard | 794 |

Dataset sources, preparation procedures and experimental splits are documented in the CSE400B branch.

## Evaluation Metrics

The trained models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Training and Validation Loss

Detailed experimental results and comparative analyses are available in the respective capstone documentation.

## Technology Stack

| Category | Technologies |
|:---|:---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision, Ultralytics |
| Computer Vision | OpenCV |
| Backend | FastAPI |
| Frontend | HTML, JavaScript |
| Training Environment | Kaggle, NVIDIA Tesla T4 |
| Version Control | Git, GitHub |
| Model Storage | Git LFS |

## Getting Started

Clone the CSE400B branch to explore the current implementation.

```bash
git lfs install
git clone -b 400B https://github.com/Munem-Prionto/CSE400_PolyGaurd.git
cd CSE400_PolyGaurd
git lfs pull
```

> [!TIP]
> Ensure Git LFS is installed before cloning the repository to retrieve the trained model weights.

Refer to the [Platform Documentation](../../tree/400B/Platform/polyguard) for installation, configuration and execution instructions.

## Disclaimer

> [!IMPORTANT]
> PolyGuard is an academic research prototype. Detection results are intended to assist human decision-making and require human review. The platform is not a certified security or emergency response system.

---

<div align="center">

### PolyGuard

**Intelligent · Modular · Privacy First**

Department of Computer Science and Engineering

**East West University, Bangladesh**

<sub>Developed as part of the CSE400 Undergraduate Capstone Project.</sub>

[Back to Top](#polyguard)

</div>
