# 🛩️ Military Aircraft Detection & Multi-Object Tracking (MOT)

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-orange.svg)](https://github.com/ultralytics/ultralytics)
[![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-green.svg)](#)
[![Kaggle](https://img.shields.io/badge/Compute-Kaggle_T4_GPUs-blue.svg)](#)

An end-to-end computer vision and MLOps pipeline designed to detect, classify, and continuously track 102 distinct classes of military aircraft in high-speed, dynamic video feeds.

*(Optional: Add a GIF here showing the bounding boxes tracking the aircraft)*

## 📌 Project Overview
Detecting military aircraft presents a unique computer vision challenge due to fine-grained visual similarities (e.g., distinguishing highly similar delta-wing fighters at various altitudes and angles). 

This project utilizes a custom-trained **YOLO Medium** architecture paired with **ByteTrack** spatial-temporal tracking. It was engineered entirely in the cloud, utilizing custom dataset freezing and optimizer-state recovery to bypass strict cloud compute limits.

## 🚀 Engineering Highlights & Challenges Solved
* **Deterministic Dataset Splitting (Zero Data Leakage):** Engineered a persistent JSON-based splitting mechanism to freeze the 80/20 train/val split. This prevented data leakage during multi-session training runs when the core dataset was dynamically updated.
* **Resilient Cloud MLOps:** Built a persistent pipeline on Kaggle (Tesla T4 GPUs) that automatically saves the optimizer state (`last.pt`). This allowed training to seamlessly bypass 12-hour session timeouts without suffering from catastrophic forgetting or learning rate shocks.
* **High-Speed Multi-Object Tracking:** Integrated ByteTrack with custom Intersection over Union (IoU) thresholds to maintain unique tracking IDs for multiple jets crossing paths, preventing ID switching.

## 📊 Performance Metrics
Trained on a highly imbalanced dataset of 4,600+ images (25.9M parameters), the model achieved the following elite metrics on a strictly isolated validation set:
* **Precision (Box P):** `84.7%`
* **Mean Average Precision (mAP50):** `79.4%`
* **Classification Loss:** `1.041`

## 📁 Repository Structure
The project is divided into an accessible, two-part modular architecture:

```text
├── 01_initial_model_training.ipynb   # Phase 1: Data ingestion, split freezing, and initial 12-hour YOLO training block
├── 02_resume_and_inference.ipynb     # Phase 2: State recovery, final epochs, ByteTrack implementation, and evaluation
├── frozen_split.json                 # The deterministic map preventing validation data leakage
└── README.md