# Pneumonia Detection from Pediatric Chest X-Rays with DenseNet121
 
Transfer learning with DenseNet121 on the Kermany pediatric chest X-ray dataset, with a class-weighted loss, two-stage fine-tuning, a decision threshold calibrated on validation data, test-time augmentation and Grad-CAM explanations.
 
**Final model on the held-out test set (586 images): ROC-AUC 0.994 · sensitivity 97.7% · specificity 93.0% · accuracy 96.4%.**
 
## Results
 
| Model | Threshold | ROC-AUC | Sensitivity | Specificity | Accuracy | Missed pneumonia (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|---|
| Stage 1: head only | 0.500 | 0.992 | 93.9% | 97.5% | 94.9% | 26 | 4 |
| Stage 2: fine-tuned block 4 | 0.500 | 0.994 | 94.2% | 98.1% | 95.2% | 25 | 3 |
| **Stage 2, calibrated threshold (final)** | **0.215** | **0.994** | **97.7%** | **93.0%** | **96.4%** | **10** | **11** |
| Stage 2 + TTA | 0.274 | 0.995 | 97.0% | 94.9% | 96.4% | 13 | 8 |
 
Test set: 428 pneumonia, 158 normal. A classifier that always predicts "pneumonia" reaches 73.0% accuracy.
 
**Main findings**
 
1. The validation-calibrated threshold cut missed pneumonias from 25 to 10. Fine-tuning improved results by only two images, which is within sampling noise.
2. Test-time augmentation did not change the total number of errors (21), so the predictions are already stable under small flips and rotations.
3. Grad-CAM shows that many decisions use the lung fields, but some rely on the "R" laterality marker, ECG leads and image borders (shortcut learning). High test metrics do not prove that the model learned the pathology.
 
---
 
## Dataset
 
- **Source:** Kermany et al., *Cell* 2018 ([Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/3)); Kaggle mirror [`paultimothymooney/chest-xray-pneumonia`](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
- Anterior-posterior chest X-rays of children aged 1–5, Guangzhou Women and Children's Medical Center.
- **Duplicates removed:** the Kaggle archive contains the image set twice (`chest_xray/` and `chest_xray/chest_xray/`). The notebook keeps one file per `split/class/filename`. After deduplication: **5,856 images, 1,583 NORMAL and 4,273 PNEUMONIA.**
- **Split:** all images pooled and re-split 80/10/10 with stratification (`random_state=42`): 4,684 training, 586 validation, 586 test. The original validation folder has only 16 images.
 
The notebook downloads the dataset automatically; you do not need to upload anything.
 
---
 
## How to reproduce the results
 
### 1. Open the notebook in Colab
 
Open `Pneumonia_DL.ipynb` in Google Colab, either from the Colab link above or via **File → Upload notebook**.
 
### 2. Select a GPU runtime
 
**Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save.**
 
The first code cell prints `Device: cuda`. If it prints `cpu`, training will take hours: change the runtime and run again.
 
### 3. Run all cells
 
**Runtime → Run all.** The notebook then:
 
| Step | Cells | What happens | Approx. time on T4 |
|---|---|---|---|
| 1 | Setup | Installs `torchmetrics`, imports, sets seed 42, checks the GPU | < 1 min |
| 2 | Download | `kagglehub` downloads the dataset into the Colab cache | 1–2 min |
| 3 | Split | Deduplicates, prints class counts, creates the stratified split | seconds |
| 4 | Data | Builds the datasets, transforms and loaders; shows a sample batch | seconds |
| 5 | Stage 1 | Trains the linear head, saves `best_model.pt`, plots the learning curves | depends on epochs |
| 6 | Evaluation | Classification report, confusion matrix and ROC on the test set at threshold 0.5 | < 1 min |
| 7 | Stage 2 | Fine-tunes dense block 4, early stopping, saves `best_model_ft.pt` | ~94 s per epoch |
| 8 | Threshold | Chooses the threshold on validation (sensitivity ≥ 98%), reports test at 0.5 and at the chosen threshold | < 1 min |
| 9 | TTA | 4-view test-time augmentation, threshold re-chosen on validation | ~1–2 min |
| 10 | Grad-CAM | Heat maps for true positives, true negatives, false negatives and false positives | < 1 min |
 
**Kaggle access:** `kagglehub` normally downloads this public dataset without credentials. If Colab asks for them, add your Kaggle username and key under Colab's **Secrets** (key icon) as `KAGGLE_USERNAME` and `KAGGLE_KEY`.
 
### 4. Expected output
 
With the configuration below you should obtain numbers close to the results table. Small differences (±1–3 test images) can appear between runs, because GPU operations are not fully deterministic and library versions on Colab change over time.
 
---
 
## Configuration
 
| Setting | Stage 1 (head only) | Stage 2 (fine-tuning) |
|---|---|---|
| Backbone | torchvision `densenet121`, `DenseNet121_Weights.DEFAULT` (ImageNet) | best stage 1 checkpoint |
| Trainable layers | classifier | `denseblock4`, `norm5`, classifier |
| Trainable parameters | 1,025 | 2,161,153 |
| BatchNorm | backbone kept in eval mode (ImageNet statistics) | same |
| Input | 224 × 224 RGB, ImageNet mean/std | same |
| Augmentation (train only) | horizontal flip, rotation ±10°, brightness/contrast jitter 0.1 | same |
| Batch size | 32 | 32 |
| Loss | `BCEWithLogitsLoss(pos_weight = N_normal / N_pneumonia ≈ 0.37)` | same |
| Optimiser | Adam, lr 1e-3 | Adam, lr 1e-5 (block 4, norm5), 1e-4 (head) |
| LR scheduler | ReduceLROnPlateau on validation loss, factor 0.5, patience 2 | same |
| Epochs | 30 | max 10, early stopping patience 4 |
| Checkpoint | lowest validation loss | lowest validation loss |
| Precision | mixed (autocast float16 + GradScaler) | same |
| Seed | 42 | 42 |
| Decision threshold | 0.5 | largest threshold with validation sensitivity ≥ 98% (0.215; 0.274 with TTA) |
| TTA views | — | original, horizontal flip, +5°, −5° (probabilities averaged) |
| Grad-CAM layer | — | output of `model.features` (1024 × 7 × 7) |
 
---
 
## Repository structure
 
```
.
├── Pneumonia_DL.ipynb     # the full experiment (Colab)
├── README.md              # this file
```
 
Trained weights (`best_model.pt`, `best_model_ft.pt`) are created by the notebook and are not stored in the repository.
 
---
 
## Libraries
 
Python 3 on Google Colab, PyTorch, torchvision, torchmetrics, scikit-learn, kagglehub, Pillow, NumPy, Matplotlib, tqdm. All except `torchmetrics` are preinstalled on Colab; the notebook installs it in its first cell.
 
---
 
## Limitations
 
- Single hospital, children aged 1–5 only: no claim about adults or other scanners.
- The split is by image, not by patient, so the same child can appear in training and test.
- Grad-CAM reveals partial reliance on non-pulmonary cues (markers, leads, borders).
- Results come from one seed and one split.
 
**Next steps:** patient-level split with several seeds, lung segmentation and masking, chest-X-ray-pretrained weights (TorchXRayVision), and validation on an external dataset.
 
---
 
## References
 
1. D. S. Kermany et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5):1122–1131, 2018.
2. G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger. Densely connected convolutional networks. *CVPR*, 2017.
3. P. Rajpurkar et al. CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. arXiv:1711.05225, 2017.
4. R. R. Selvaraju et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 2017.
5. J. R. Zech et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. *PLOS Medicine*, 15(11):e1002683, 2018.
6. A. J. DeGrave, J. D. Janizek, S.-I. Lee. AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*, 3:610–619, 2021.
 
 
