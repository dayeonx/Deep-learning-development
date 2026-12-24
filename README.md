<div align="center">

# Deep Learning Prediction of Experimental UV–Vis Absorption Spectra Using Graph Convolutional Networks and Transfer Learning

**Dayeon Park**, Kiwoong Lee, and Sungnam Park<sup>*</sup>

Department of Chemistry, Korea University, Seoul 02841, Republic of Korea<br>
<sup>*</sup>Corresponding author

*Undergraduate Research Program (URP), Department of Chemistry, Korea University*

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PyTorch Lightning](https://img.shields.io/badge/PyTorch%20Lightning-792EE5?logo=lightning&logoColor=white)
![RDKit](https://img.shields.io/badge/RDKit-cheminformatics-0B7285)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)

[**Poster (PDF)**](docs/poster.pdf) · [**Abstract**](#abstract) · [**Methods**](#methods) · [**Results**](#results) · [**한국어 요약**](#한국어-요약) · [**Citation**](#citation)

<img src="assets/fig7_architecture.png" width="900" alt="GCN-based transfer-learning architecture">

<sub><b>Overview.</b> Chromophore and solvent graphs are encoded by GCN, chemical space, and interaction layers pre-trained on ~100,000 DLOS data (weights fixed). Newly added prediction layers are trained on ~10,000 experimental spectra to regress the full 330–1,000 nm absorption spectrum (336 points).</sub>

</div>

---

## Abstract

UV–Vis absorption spectroscopy is widely used to characterize the electronic structures and optical properties of organic molecules. However, experimental measurements are constrained by synthesis, solvent conditions, and time-intensive characterization. Although density functional theory (DFT) is commonly used to predict optical properties, simplified computational environments often lead to discrepancies from experimental spectra. Herein, I developed a data-driven model that predicts UV–Vis absorption spectra under experimental conditions. A literature-derived dataset of approximately 10,000 experimental spectra was constructed, and chromophore and solvent structures were encoded as molecular graphs for a graph convolutional network (GCN).<sup>[1]</sup> To compensate for the limited number of experimental spectra, transfer learning (TL) from the deep learning optical spectroscopy (DLOS) model,<sup>[2]</sup> pretrained on approximately 100,000 data points, was employed. Rather than predicting a few scalar descriptors such as λ<sub>max</sub>, the model predicts the full absorption spectrum from 330 to 1,000 nm as a continuous curve.<sup>[4,5]</sup> Transfer learning lowered the validation loss (MAE) from 6,686 for learning from scratch to 2,749. The transfer-learned model achieved a test normalized mean absolute error (Norm-MAE) of 0.0663 and reproduced peak positions, bandwidths, and intensities on a test set of 1,310 spectra, with per-spectrum MAEs of 694, 1,708, and 3,720 M<sup>−1</sup> cm<sup>−1</sup> at Q1, the median, and Q3.

### Highlights

- **Experimental, solvent-aware spectra.** A curated database of approximately 10,000 literature UV–Vis spectra, each paired with its chromophore and solvent, digitized and resampled onto a common 330–1,000 nm grid (336 points).
- **Graph-based dual-encoder model.** Separate GCN encoders for the chromophore and the solvent, followed by an interaction layer that models solvent effects on the spectrum.
- **Transfer learning from DLOS.** Encoder and interaction weights pretrained on approximately 100,000 DLOS data are frozen, and only the prediction head is retrained on experimental spectra.
- **Full-spectrum regression.** The model outputs a 336-dimensional absorption curve instead of scalar optical properties.

---

## Table of Contents

1. [Introduction](#introduction)
2. [Methods](#methods)
   - [Construction of the experimental spectral database](#1-construction-of-the-experimental-spectral-database)
   - [Spectral preprocessing](#2-spectral-preprocessing)
   - [Molecular graph representation](#3-molecular-graph-representation)
   - [Model architecture](#4-model-architecture)
   - [Transfer learning and training procedure](#5-transfer-learning-and-training-procedure)
   - [Evaluation metric](#6-evaluation-metric)
3. [Results](#results)
4. [Discussion and Outlook](#discussion-and-outlook)
5. [Repository Structure](#repository-structure)
6. [Requirements and Usage](#requirements-and-usage)
7. [Data Availability](#data-availability)
8. [한국어 요약](#한국어-요약)
9. [Contributions](#contributions)
10. [Acknowledgements](#acknowledgements)
11. [Citation](#citation)
12. [References](#references)

---

## Introduction

Predicting optical spectra directly from molecular structure can speed up the design of dyes, fluorophores, and optoelectronic materials. Quantum-chemical methods such as TD-DFT are widely used for this purpose, but they usually model isolated molecules or approximate solvation, and they often deviate from spectra measured in solution. Data-driven models trained on *experimental* data can capture these environmental effects directly.<sup>[2,3,6]</sup>

Earlier deep-learning studies of optical spectroscopy have mostly predicted scalar quantities such as the absorption maximum (λ<sub>max</sub>), bandwidth, or extinction coefficient,<sup>[2]</sup> or relied on quantum-mechanically computed spectra.<sup>[1,4]</sup> Because a UV–Vis spectrum is a function of wavelength, it can also be learned as a functional output.<sup>[5]</sup> In this work, I predict the entire experimental absorption spectrum of a chromophore in a given solvent. I combine (i) a newly built database of literature spectra, (ii) a molecular-graph GCN that encodes both the chromophore and the solvent, and (iii) transfer learning from the DLOS model, whose experimental database is much larger than the available set of full spectra.<sup>[2,3]</sup>

---

## Methods

### 1. Construction of the experimental spectral database

<p align="center">
  <img src="assets/fig1_data_construction.png" width="900" alt="Construction of the experimental UV-Vis spectral database">
</p>
<p align="center"><b>Figure 1.</b> Construction of the experimental UV–Vis spectral database: (1) absorption spectra are located in research articles, (2) the spectra are digitized, and (3) the digitized data are processed and stored together with the chromophore and solvent identities.</p>

Absorption spectra reported in the literature were collected, digitized, and stored in the group's Deep4Chem (D4C) database<sup>[3]</sup> together with the chromophore SMILES, the solvent SMILES, the absorption maximum, and the molar extinction coefficient. In total, approximately **10,000 experimental spectra** were used for fine-tuning.

### 2. Spectral preprocessing

Spectra from different articles cover different wavelength ranges and sampling intervals and have no common wavelength axis. Each spectrum was therefore standardized as follows (see [`Database_(DLOS)_전처리_설명.ipynb`](Database_%28DLOS%29_전처리_설명.ipynb)):

1. **SMILES canonicalization.** Chromophore and solvent SMILES were canonicalized with RDKit, so that the same molecule drawn in different ways maps to a single entry.
2. **Common wavelength backbone.** Each spectrum was linearly interpolated onto a fixed grid from **330 to 1,000 nm at 2 nm resolution (336 points)**. Grid points outside the measured range of a spectrum were left as missing values (`NaN`) and were excluded from the loss.
3. **UV cutoff.** Regions below 330 nm were removed, because solvent absorption makes them unreliable for many common solvents.<sup>[7]</sup>
4. **Intensity scaling.** Intensities were min–max normalized to 1.0 at the absorption maximum and then rescaled by the experimental molar extinction coefficient (ε), so that the targets are on an absolute ε scale (M<sup>−1</sup> cm<sup>−1</sup>).

> **Note.** `Database_(DLOS)_전처리_설명.ipynb` is a tutorial notebook that walks through the preprocessing pipeline step by step on an earlier snapshot of the database (200–900 nm grid). The final model uses the 330–1,000 nm, 336-point grid described above.

### 3. Molecular graph representation

<p align="center">
  <img src="assets/fig4_graph_representation.png" width="850" alt="Molecular graph representation">
</p>
<p align="center"><b>Figure 2.</b> Molecular graph representation. Each molecule is described by an adjacency matrix <b>A</b> that encodes bond order (single, double, triple, aromatic) and a node-feature matrix <b>H</b>. The weight matrix <b>W</b> is learned by each GCN layer.</p>

The chromophore and the solvent were each converted from SMILES into a molecular graph using RDKit:<sup>[6]</sup>

- **Adjacency matrix A (N × N):** bond-order-weighted connectivity with self-loops (A + I).
- **Node-feature matrix H (N × 47):** one-hot encodings of atom type (C, N, O, S, H, F, Cl, Br, I, Se, Te, Si, P, B, Sn, Ge), number of attached hydrogens, degree, aromaticity, hybridization, ring membership, and formal charge, together with an E/Z stereo descriptor.

Graphs of different sizes in a mini-batch were zero-padded to the largest number of atoms in the batch.

### 4. Model architecture

The overall architecture is shown in the [Overview figure](#deep-learning-prediction-of-experimental-uvvis-absorption-spectra-using-graph-convolutional-networks-and-transfer-learning) at the top of this page. Encoder and interaction weights are taken from the pretrained DLOS model and frozen, and only the prediction layers are trained on experimental spectra. The model follows the DLOS dual-encoder design,<sup>[2]</sup> with a new prediction head for full-spectrum regression:

| Block | Layers | Role | Status |
|---|---|---|---|
| **GCN layers** | 6 × GCN (47 → 128 → … → 128), skip connections, LeakyReLU (0.1), sum readout | Share information with neighboring atoms | Frozen (DLOS) |
| **Chemical space layers** | 2 × MLP (128 → 1,024 → 512) with BatchNorm, separately for chromophore and solvent | Map structure to a property-relevant latent space | Frozen (DLOS) |
| **Interaction layer** | Concatenation (512 + 512) → MLP (1,024 → 512) with BatchNorm | Model solvent effects on properties | Frozen (DLOS) |
| **Prediction layers** | 4 × MLP (512 → 1,024 → 2,048 → 1,024 → 336), LeakyReLU, dropout 0.5 / 0.4 / 0.2 | Regress the full 336-point spectrum | **Newly trained** |

Each GCN layer updates the node features as

$$H^{(l+1)} = \sigma\left(\tilde{A}\,H^{(l)}W^{(l)} + H^{(l)}\right),$$

where $\tilde{A}$ is the adjacency matrix with self-loops, $W^{(l)}$ is a learnable weight matrix (no bias), $\sigma$ is LeakyReLU, and the second term is a residual (skip) connection. A linear projection replaces $H^{(l)}$ in the first layer to match dimensions.

### 5. Transfer learning and training procedure

- **Pretraining (source task).** The DLOS model was pretrained on approximately **100,000** experimental data points of optical properties.<sup>[2]</sup>
- **Fine-tuning (target task).** All GCN, chemical space, and interaction layers were frozen (`requires_grad = False`). The original prediction head was replaced by four new fully connected layers that output 336 values, and only these layers were trained on the approximately 10,000 experimental spectra.
- **Baseline.** For comparison, the same architecture was trained from randomly initialized weights (learning from scratch, LS).
- **Optimization.** Adam optimizer, learning rate η = 1 × 10<sup>−3</sup>, L2 coefficient (weight decay) λ = 5 × 10<sup>−4</sup>, StepLR scheduler (×0.985 every 50 epochs), batch size 256, 4,000 epochs.
- **Loss.** Masked mean absolute error (MAE), computed only over wavelength points that have experimental data.
- **Implementation.** PyTorch and PyTorch Lightning on a single GPU.

Starting from this configuration, three controlled variants were trained to test the sensitivity of fine-tuning to the learning rate, the strength of L2 regularization, and the depth of the prediction head (see [Results](#2-hyperparameter-optimization)).

### 6. Evaluation metric

Because the spectra span several orders of magnitude in ε, absolute errors were complemented by a scale-independent normalized MAE. For spectrum *i* with targets $y_i(\lambda)$ and predictions $\hat{y}_i(\lambda)$ over the measured wavelengths $\Lambda_i$:

$$\text{Norm-MAE}_i = \frac{1}{|\Lambda_i|}\sum_{\lambda \in \Lambda_i}\frac{\left|y_i(\lambda) - \hat{y}_i(\lambda)\right|}{\max_\lambda y_i(\lambda)}$$

Reported values are averages over all spectra in the train or test set. Absolute MAE values are given in units of ε (M<sup>−1</sup> cm<sup>−1</sup>).

---

## Results

### 1. Learning from scratch vs. transfer learning

<table>
  <tr>
    <td align="center"><img src="assets/fig5_loss_scratch.png" width="400" alt="Learning from scratch loss curve"><br><b>(a)</b> Learning from scratch</td>
    <td align="center"><img src="assets/fig6_loss_transfer.png" width="400" alt="Transfer learning loss curve"><br><b>(b)</b> Transfer learning</td>
  </tr>
</table>
<p align="center"><b>Figure 3.</b> Training (black) and validation (red) loss (MAE) over 4,000 epochs.</p>

Trained from scratch on approximately 10,000 spectra, the model plateaued early at a validation loss (MAE) of **6,686**, which shows that the experimental dataset alone is too small to learn a structure–spectrum mapping. With the frozen DLOS encoders, the validation loss dropped sharply within the first few hundred epochs and converged at **2,749**, a 59% reduction relative to LS. Representations learned from the larger DLOS database therefore transfer well to full-spectrum prediction.

### 2. Hyperparameter optimization

Starting from the transfer-learning baseline, the learning rate was lowered, L2 regularization was strengthened, and the prediction head was made shallower.

| Model | Learning rate η | L2 coefficient λ | New prediction layers | Validation loss (MAE) | Train Norm-MAE | Test Norm-MAE |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **TL — base (selected)** | 1 × 10<sup>−3</sup> | 5 × 10<sup>−4</sup> | 4 | **2,749** | 0.0171 | **0.0663** |
| TL — learning rate | 1 × 10<sup>−4</sup> | 5 × 10<sup>−4</sup> | 4 | 3,587 | 0.0140 | 0.0871 |
| TL — L2 coefficient | 1 × 10<sup>−4</sup> | 1 × 10<sup>−3</sup> | 4 | 3,451 | 0.0140 | 0.0863 |
| TL — prediction layer | 1 × 10<sup>−3</sup> | 5 × 10<sup>−4</sup> | 3 | 3,206 | 0.0417 | 0.0776 |

- **Learning rate.** A smaller learning rate lowered the training error (0.0140) but raised the validation loss (3,587) and the test error (0.0871), which suggests overfitting to the training spectra.
- **L2 coefficient.** On top of the lower learning rate, doubling the L2 penalty to strengthen regularization did not restore generalization (validation loss 3,451; test 0.0863).
- **Prediction layers.** Removing one prediction layer reduced model capacity: training error rose to 0.0417, the validation loss to 3,206, and the test error to 0.0776.

Validation loss is the masked MAE (M<sup>−1</sup> cm<sup>−1</sup>) at the end of training (epoch 4,000), read from the loss curves. For reference, learning from scratch converged at 6,686.

All variants performed worse than the base configuration in both validation loss (3,206–3,587 vs. 2,749) and test Norm-MAE (0.0776–0.0871 vs. 0.0663), so the base configuration was selected as the final model.

<details>
<summary><b>Supplementary loss curves for the hyperparameter variants</b></summary>
<br>
<table>
  <tr>
    <td align="center"><img src="assets/figS1_loss_learning_rate.png" width="280" alt="Loss curve, learning rate variant"><br>(S1) Learning rate</td>
    <td align="center"><img src="assets/figS2_loss_l2.png" width="280" alt="Loss curve, L2 coefficient variant"><br>(S2) L2 coefficient</td>
    <td align="center"><img src="assets/figS3_loss_pred_layer.png" width="280" alt="Loss curve, prediction-layer variant"><br>(S3) Prediction layer</td>
  </tr>
</table>
</details>

### 3. Performance on the held-out test set

<p align="center">
  <img src="assets/fig8_mae_distribution.png" width="520" alt="MAE distribution on the test dataset">
</p>
<p align="center"><b>Figure 4.</b> Distribution of per-spectrum MAE for the selected model on the test dataset (n = 1,310). Dashed lines mark the first quartile (Q1), the median (Q2), and the third quartile (Q3).</p>

<table>
  <tr>
    <td align="center"><img src="assets/fig9a_q1.png" width="280" alt="Q1 example"><br><b>(a)</b> Q1, MAE = 694 (ethanol)</td>
    <td align="center"><img src="assets/fig9b_q2.png" width="280" alt="Q2 example"><br><b>(b)</b> Q2, MAE = 1,708 (acetonitrile)</td>
    <td align="center"><img src="assets/fig9c_q3.png" width="280" alt="Q3 example"><br><b>(c)</b> Q3, MAE = 3,720 (ethanol)</td>
  </tr>
</table>
<p align="center"><b>Figure 5.</b> Representative predictions (red) and experimental spectra (blue) at the Q1, Q2, and Q3 error levels.</p>

The per-spectrum MAE distribution is right-skewed, with **Q1 = 694, median = 1,708, and Q3 = 3,720** (M<sup>−1</sup> cm<sup>−1</sup>). At Q1 and Q2, the predicted spectra closely reproduce the peak position, bandwidth, and intensity of single-band spectra. At Q3, the model still locates the main absorption region, but it underestimates the intensity and smooths out the structure of overlapping bands.

---

## Discussion and Outlook

Fine-tuned from DLOS, the model predicts experimental UV–Vis absorption spectra and captures peak positions, bandwidths, and intensities. Accuracy is highest for simpler, single-peak spectra. Errors grow in the upper quartile, where chemically complex systems show overlapping transitions. This suggests that standard atom and bond descriptors limit how well the model can resolve congested spectral features.

Future work will focus on:

1. **Data.** Expanding the dataset with structurally complex chromophores and applying data augmentation.
2. **Architecture.** Introducing attention-based graph layers so that the model can focus on key functional groups and chromophore units.
3. **Objective.** Designing a loss function that weights peak features (position, height, width) more heavily than a uniform MAE.

These improvements could make full-spectrum prediction a practical tool for prescreening candidate molecules in materials discovery.

---

## Repository Structure

```
Deep-learning-development/
├── Database_(DLOS)_전처리_설명.ipynb        # Tutorial: database query, SMILES canonicalization,
│                                           #   wavelength interpolation, ε rescaling, train/test split
├── Model_Torch_lighting_설명.ipynb          # Tutorial: graph dataset, GCN layer, GCNNet, collate/padding,
│                                           #   training with PyTorch Lightning
├── Learning_from_scratch_base.ipynb        # Baseline: training the full model from random initialization
├── Transfer_learning_base.ipynb            # Final model: frozen DLOS encoders + new prediction layers
├── Transfer_learning_learning_rate.ipynb   # Ablation: learning rate 1e-3 → 1e-4
├── Transfer_learning_L2_coefficient.ipynb  # Ablation: stronger L2 regularization (5e-4 → 1e-3)
├── Transfer_learning_pred_layer.ipynb      # Ablation: 4 → 3 newly trained prediction layers
├── assets/                                 # Figures used in this README
└── docs/
    └── poster.pdf                          # Poster presentation
```

The two notebooks whose names end in `_설명` ("explanation") are annotated tutorials, written in Korean, that explain each step of the pipeline. The remaining notebooks contain the experiments reported above.

---

## Requirements and Usage

**Environment**

| Package | Purpose |
|---|---|
| Python 3 | |
| PyTorch, PyTorch Lightning | Model definition and training |
| RDKit | SMILES parsing, canonicalization, and molecular graphs |
| NumPy, pandas, scikit-learn | Data handling and train/test split |
| Matplotlib, seaborn | Visualization |
| SQLAlchemy, PyMySQL | Access to the group database (preprocessing notebook only) |
| torchinfo, prettytable | Model summary and parameter counts |

A CUDA-capable GPU is recommended for training.

**Workflow**

1. `Database_(DLOS)_전처리_설명.ipynb` builds the train and test CSV files: chromophore SMILES, solvent SMILES, and the intensities at each grid point.
2. `Learning_from_scratch_base.ipynb` trains the LS baseline.
3. `Transfer_learning_base.ipynb` loads the pretrained DLOS checkpoint, freezes the encoder and interaction layers, replaces the prediction head, fine-tunes the model, and evaluates it (MAE, Norm-MAE, quartile analysis).
4. `Transfer_learning_{learning_rate, L2_coefficient, pred_layer}.ipynb` run the hyperparameter variants.

The notebooks expect the processed CSV files and the pretrained DLOS checkpoint under `data/`. These files are not part of this repository (see [Data Availability](#data-availability)).

---

## Data Availability

The curated experimental spectral dataset and the pretrained DLOS weights are internal research resources and are **not distributed in this repository**. The Deep4Chem optical-property database that underlies DLOS is publicly described in Ref. [3]. The notebooks are shared to document the methodology, and they include their saved outputs and figures.

---

## 한국어 요약

> **실험 조건의 UV–Vis 흡수 스펙트럼을, 분자 구조와 용매만으로 전체 곡선 형태로 예측하는 딥러닝 모델**<br>
> 학부연구생 프로그램(URP) 연구

**연구 배경**
- UV–Vis 흡수 스펙트럼은 유기 분자의 전자 구조와 광학 특성을 파악하는 기본 도구이다.
- 실험 측정은 합성, 용매 조건, 측정 시간의 제약을 받는다.
- DFT 계산은 단순화된 계산 환경으로 인해 실험 스펙트럼과 차이를 보이는 경우가 많다.
- 이에 **논문에 보고된 실험 스펙트럼**을 학습하여 용매 효과까지 반영한 스펙트럼을 예측하는 데이터 기반 모델을 개발하였다.

**데이터 구축**
- 논문 속 흡수 스펙트럼을 찾아 디지털화하여 약 **10,000개의 실험 스펙트럼** 데이터베이스를 구축하였다.
- 스펙트럼마다 파장 범위와 간격이 달라 **330–1,000 nm 구간을 2 nm 간격**(336개 점)으로 보간하여 통일하였다.
- 330 nm 이하 영역은 용매 흡수의 영향이 커서 제외하였다.
- 세기는 최대 흡수 파장에서 1로 정규화한 뒤 몰 흡광계수(ε)를 곱해 절대 스케일로 변환하였다.

**모델**
- 발색단과 용매의 SMILES를 RDKit으로 분자 그래프(인접 행렬 + 47차원 원자 특징 행렬)로 변환하여 입력한다.
- 구조: GCN 6층 → chemical space MLP 2층 → 발색단·용매 벡터 연결(concatenation) → interaction 층 → prediction 층

**전이학습**
- 실험 스펙트럼 수가 적다는 한계를 보완하기 위해 약 **100,000개의 DLOS 데이터로 사전학습된 가중치**를 활용하였다.
- GCN, chemical space, interaction 층은 **고정**하였다.
- **예측층 4개만 새로 학습**하였다.

**결과**
- 처음부터 학습(LS)한 모델은 검증 손실이 높은 값에서 곧바로 정체되었다.
- 전이학습(TL)을 적용하자 검증 손실(MAE)이 **6,686에서 2,749로** 약 59% 감소하였다.
- 하이퍼파라미터(학습률↓, L2 규제 강화, 예측층 4→3층)를 바꾼 대조 실험의 검증 손실은 각각 3,587, 3,451, 3,206이고 test Norm-MAE는 0.0871, 0.0863, 0.0776으로, 모두 기본 TL 모델(검증 손실 **2,749**, test Norm-MAE **0.0663**)보다 나빴다. 따라서 기본 설정을 최종 모델로 선정하였다.
- test 데이터 1,310개에 대한 스펙트럼별 MAE는 **Q1 694, 중앙값 1,708, Q3 3,720**이었다.
- 단일 피크 스펙트럼은 피크 위치, 폭, 세기를 잘 재현하였으나, 피크가 겹치는 복잡한 분자에서는 오차가 커졌다.

**향후 과제**
- 구조가 복잡한 분자로 데이터 확장, 데이터 증강
- 작용기에 집중하는 attention 기반 구조 도입
- 피크 특징에 가중치를 두는 손실 함수 설계

**노트북 안내**
- 이름이 `_설명`으로 끝나는 두 노트북은 전처리와 모델 구조를 단계별로 설명하는 학습용 노트북이다.
- 나머지 다섯 개는 위 결과를 얻은 실험 노트북이다.

**지도 및 기여**
- 본 연구는 박성남 교수님의 지도와 이기웅 사수의 멘토링 아래 수행하였다.
- 본인은 문헌 흡수 스펙트럼 1,029개(발색단 701종)를 수집·디지털화하였고, 설명용 슬라이드와 노트북, 학습 기준선(LS)과 전이학습 학습, 하이퍼파라미터 연구, 평가·분석, 포스터와 보고서 작성을 수행하였다.
- 전처리 파이프라인과 예측층 구조는 사수와 함께 개발하였다.
- DLOS 사전학습 모델, Deep4Chem DB, 기반 GCN 코드는 연구실에서 제공받았다. 자세한 구분은 [Contributions](#contributions)에 정리하였다.

---

## Contributions

I carried out this project under the supervision of Prof. Sungnam Park, with day-to-day mentoring from Kiwoong Lee. The table below separates my own work from the resources and guidance provided by the research group.

| | Contribution |
|---|---|
| **Dayeon Park** (this repository) | Collection and digitization of **1,029 experimental absorption spectra (701 chromophores)** from the literature for the group's spectral database |
| | Co-development of the spectral preprocessing pipeline (SMILES canonicalization, wavelength interpolation, ε rescaling) |
| | Tutorial slides and annotated notebooks explaining the preprocessing pipeline and the GCN model |
| | Learning-from-scratch baseline training |
| | Transfer-learning setup: freezing the pretrained DLOS layers, co-designing the new prediction head, and training it |
| | Hyperparameter study (learning rate, L2 coefficient, number of prediction layers) |
| | Evaluation and analysis (MAE, Norm-MAE, quartile analysis), figures, poster, and URP report |
| **Prof. Sungnam Park** | Research supervision; corresponding author |
| **Kiwoong Lee** (mentor) | Day-to-day mentoring on database construction, the DLOS codebase, and model training; curation of the group's spectral database; joint development of the preprocessing pipeline and the prediction-head design |
| **Research group resources** | Pretrained DLOS model and weights<sup>[2]</sup>; Deep4Chem optical-property database<sup>[3]</sup>; baseline GCN (DLOS) code on which the notebooks are built |

---

## Acknowledgements

I carried out this research under the supervision of Prof. Sungnam Park as part of the Undergraduate Research Program (URP), Department of Chemistry, Korea University. I thank my mentor, Kiwoong Lee, for close guidance throughout the project, from building the spectral database to training and evaluating the models. The pretrained DLOS model and the Deep4Chem database were developed by the Park group.<sup>[2,3]</sup>

---

## Citation

If you refer to this work, please cite:

```bibtex
@misc{park2026uvvis,
  title        = {Deep Learning Prediction of Experimental {UV--Vis} Absorption Spectra
                  Using Graph Convolutional Networks and Transfer Learning},
  author       = {Park, Dayeon and Lee, Kiwoong and Park, Sungnam},
  year         = {2026},
  howpublished = {Poster presentation, Undergraduate Research Program (URP),
                  Department of Chemistry, Korea University},
  url          = {https://github.com/dayeonx/Deep-learning-development}
}
```

---

## References

1. K. Ghosh, A. Stuke, M. Todorović, P. B. Jørgensen, M. N. Schmidt, A. Vehtari, P. Rinke. Deep Learning Spectroscopy: Neural Networks for Molecular Excitation Spectra. *Adv. Sci.* **2019**, *6*, 1801367. https://doi.org/10.1002/advs.201801367
2. J. F. Joung, M. Han, J. Hwang, M. Jeong, D. H. Choi, S. Park. Deep Learning Optical Spectroscopy Based on Experimental Database: Potential Applications to Molecular Design. *JACS Au* **2021**, *1*, 427–438. https://doi.org/10.1021/jacsau.1c00035
3. J. F. Joung, M. Han, M. Jeong, S. Park. Experimental Database of Optical Properties of Organic Compounds. *Sci. Data* **2020**, *7*, 295. https://doi.org/10.1038/s41597-020-00634-8
4. A. D. McNaughton, R. P. Joshi, C. R. Knutson, A. Fnu, K. J. Luebke, J. P. Malerich, P. B. Madrid, N. Kumar. Machine Learning Models for Predicting Molecular UV–Vis Spectra with Quantum Mechanical Properties. *J. Chem. Inf. Model.* **2023**, *63*, 1462–1471. https://doi.org/10.1021/acs.jcim.2c01662
5. M. Iwayama, S. Wu, C. Liu, R. Yoshida. Functional Output Regression for Machine Learning in Materials Science. *J. Chem. Inf. Model.* **2022**, *62*, 4837–4851. https://doi.org/10.1021/acs.jcim.2c00626
6. M. Jeong, J. F. Joung, J. Hwang, M. Han, C. W. Koh, D. H. Choi, S. Park. Deep Learning for Development of Organic Optoelectronic Devices: Efficient Prescreening of Hosts and Emitters in Deep-Blue Fluorescent OLEDs. *npj Comput. Mater.* **2022**, *8*, 147. https://doi.org/10.1038/s41524-022-00834-3
7. D. D. Tunnicliff. Solvents for Ultraviolet Spectrophotometry. *Talanta* **1959**, *2*, 341–347.
