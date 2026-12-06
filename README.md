# Computer Vision & Data Science Portfolio · Tanapat Wareechol

End-to-end notebooks with executed outputs. Computer vision first: pose estimation, sequence models,
classic image processing and model explainability. Then data cleaning, analysis and machine learning
on tabular data. Every model is evaluated honestly: validation for choices, a test set used once.
For my research code on video violence detection and edge deployment, see the links at the end.

## Computer vision

| # | Notebook | Question | Skills shown | Result |
|:--:|:--|:--|:--|:--|
| 05 | [Pose-based action recognition](05_pose_action_recognition.ipynb) | Can body keypoints alone tell jump, kick, point, punch, run, stand and walk apart, and how few keypoints are enough? | MediaPipe Pose Landmarker, OpenCV video I/O, keypoint reduction and normalisation, Conv1D + GRU + LSTM in PyTorch, leakage-free cross-view split, 3 seeds | 12 joints (24 values / frame) beat all 33 landmarks with depth (99 values): 86.2% vs 84.2% on an unseen camera view; a random clip split would report 96.5% |
| 06 | [Image processing with OpenCV](06_image_processing_opencv.ipynb) | Which classic filter fixes which image problem, and by how much? | Histogram equalisation / CLAHE, Sobel, Laplacian, FFT low-pass and notch filters, denoising, Haar wavelets, PSNR | Median filter 33.2 dB on salt-and-pepper (mean 24.5 dB); notch filter 19.1 → 38.5 dB on periodic noise |
| 07 | [Grad-CAM in PyTorch](07_gradcam_pytorch.ipynb) | Where does a ResNet-50 look, and does that region matter? | Grad-CAM from scratch with hooks, class-specific maps, deletion test against random masks | 96% vs 2% of the heat on the cat for "cat" vs "espresso"; greying Grad-CAM regions cuts the score more than random in 3 of 4 images |

## Data science

| # | Notebook | Business question | Skills shown | Result |
|:--:|:--|:--|:--|:--|
| 01 | [Lending Club loans](01_loan_data_cleaning.ipynb) | Which loans will default, using only what is known at issue time? | Removing leakage and empty columns, type fixing, missing values, EDA, logistic regression | Test ROC AUC 0.70 (CV 0.71); default rate 6% for grade A vs 34% for grade G |
| 02 | [Kickstarter projects](02_kickstarter_eda.ipynb) | What makes a crowdfunding campaign succeed? | Date parsing, filtering, feature creation, `groupby`, pivot tables, charts | Success falls from 54% (goal < $1k) to 8% (goal > $100k) |
| 03 | [Airline passenger satisfaction](03_airline_satisfaction_classification.ipynb) | Which passengers are satisfied, and what drives it? | Encoding, imputation, comparing 4 classifiers with 5-fold CV, confusion matrix, ROC, feature importance | Random forest 96% test accuracy; online boarding and wifi matter most |
| 04 | [Advertising vs sales](04_advertising_regression.ipynb) | Where should the next advertising dollar go? | Simple / multiple regression, interaction terms, CV model selection, residual checks | CV R² 0.96 with TV × Radio interaction; radio gives ~4× the lift of TV at the median mix |

The original notebooks behind 05 and an earlier YOLOv4 project are kept in [archive/](archive/).

## Where these projects come from

All projects come from **my own notebooks** (2021–2025), written while studying, researching and teaching.
This repository collects them in one place and reorganizes them: one clear question per notebook, consistent
data handling, honest evaluation, and written conclusions.

ทุกโปรเจกต์มาจาก **โน้ตบุ๊กที่ผมทำไว้เอง** (Google Colab และ Jupyter) แล้วนำมารวมไว้ที่นี่ จัดให้เป็นระเบียบ อ่านง่าย และรันซ้ำได้

> **Note:** Only these projects can be shown publicly. Much of my other data work is covered by confidentiality
> agreements and cannot be shared.
> หมายเหตุ: นำเสนอได้เพียงโปรเจกต์เหล่านี้ เพราะงานอื่นอีกหลายงานติดเงื่อนไขการรักษาความลับ

| # | Original notebook | Year | What changed |
|:--:|:--|:--:|:--|
| 01 | [Lab1_LoansDataSet](https://colab.research.google.com/drive/1MhVq8nGuYpcJHtkcz5jnXqCCItIZkIco) | 2024 | |
| 02 | Pandas Exercises | 2025 | |
| 03 | [classification_exercise](https://colab.research.google.com/drive/14X-Tvi2K04lv7tZECV4RYPhGXP2oSV5o) | 2021 | |
| 04 | [ML (linear regression)](https://colab.research.google.com/drive/1JTrgXCa9iDnQK9mUGuafaswzuoKFN_3l) | 2024 | |
| 05 | [Action recognition with MediaPipe](archive/) (local Jupyter) | 2022 | TensorFlow → PyTorch; MediaPipe Holistic → Pose Landmarker (Tasks API); slope features → angles; random split → cross-view split |
| 06 | [DIP](https://colab.research.google.com/drive/1TrbEyNfJZsqH-e8prW-5EQ9o5AJ6r0fJ) | 2025 | Added PSNR scoring, filter comparisons and a working notch filter |
| 07 | [grand-cam](https://colab.research.google.com/drive/15xi0BKoBPQ5eHLDv-mtQlqF1ldm6U64p) | 2023 | Keras Xception → Grad-CAM written from scratch in PyTorch; added the deletion test |

## Run it

```bash
pip install -r requirements.txt
jupyter lab
```

* Notebook 01 downloads its data automatically. For 02–04, put the CSV files in `data/` (see
  [data/README.md](data/README.md)).
* Notebooks 06 and 07 use images that ship with scikit-image; 07 downloads ResNet-50 ImageNet weights
  from torchvision on first run.
* Notebook 05 reads `data/pose_landmarks.npz`, made by [`pose/extract_pose.py`](pose/extract_pose.py) from a
  folder of action clips (one sub-folder per action). Download the MediaPipe model first:
  `pose_landmarker_full.task` from the
  [MediaPipe Pose Landmarker page](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).
  Videos and extracted landmarks are not stored in this repository.

## Tools
Python · PyTorch · torchvision · OpenCV · MediaPipe · scikit-image · PyWavelets · NumPy · pandas ·
Matplotlib · Seaborn · scikit-learn · Jupyter / Google Colab

## More of my work

* Research demos, violence detection in video: [ZEMA-Net](https://github.com/hangxbox360/Violecnce-recogition-Project-ZEMA) ·
  [APMG](https://github.com/hangxbox360/Violence-Detection-APMG-Demo) ·
  [FD-tCGA](https://github.com/hangxbox360/Violence-Detection-FD-tCGA-Demo)
* Edge deployment: [Raspberry Pi 5 benchmark](https://github.com/hangxbox360/CAM-Dense-Pi5-Benchmark)
* Thai-language teaching notebooks: [Python-Teaching-Materials](https://github.com/hangxbox360/Python-Teaching-Materials)
