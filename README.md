
# Industrial Equipment Failure Prediction using Artificial Neural Networks (ANN)

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg?style=flat-square&logo=tensorflow)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.0+-red.svg?style=flat-square&logo=keras)](https://keras.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Latest-blue.svg?style=flat-square&logo=scikit-learn)](https://scikit-learn.org/)
[![Domain](https://img.shields.io/badge/Domain-Predictive%20Maintenance-flash.svg?style=flat-square)](https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)

An end-to-end deep learning framework designed for proactive predictive maintenance within automated smart manufacturing environments. Leveraging data from 10,000 industrial machine components, this system uses Artificial Neural Networks (ANN) coupled with advanced threshold calibration, variance stabilization, and class-imbalance mitigations to predict equipment breakdowns before catastrophic structural failures occur.


## Table of Contents

* [Problem Statement & Operational Context](#problem-statement--operational-context)
* [System Architecture & Workflow Engineering](#system-architecture--workflow-engineering)
* [Dataset Specifications & Data Leakage Control](#dataset-specifications--data-leakage-control)
* [Exploratory Data Analysis Insights](#exploratory-data-analysis-insights)
* [Data Cleaning & Feature Preprocessing](#data-cleaning--feature-preprocessing)
* [Model Development & Iterative Optimization Tournament](#model-development--iterative-optimization-tournament)
* [Threshold Optimization & Calibration](#threshold-optimization--calibration)
* [Final Model Performance & Diagnostics](#final-model-performance--diagnostics)
* [Key Technical & Operational Learnings](#key-technical--operational-learnings)
* [Environment Setup & Dependency Installation](#environment-setup--dependency-installation)
* [Project Directory Structure](#project-directory-structure)
* [Conclusion & Strategic Impact](#conclusion--strategic-impact)
* [Author Info](#author-info)


## Problem Statement & Operational Context

In modern manufacturing facilities, unplanned machine breakdowns cause significant financial losses, including idle labor costs, production delays, and expensive emergency equipment repairs. Traditional reactive ("run-to-failure") and routine preventive ("calendar-scheduled") maintenance models often fail to optimize resource utilization. The former permits high-cost operational downtime, while the latter risks unnecessary replacement of perfectly functional components.

This project addresses these operational challenges by implementing data-driven **Predictive Maintenance**. By modeling continuous sensor arrays—tracking structural thermodynamic gradients, mechanical torque loads, and tool wear states—the network transforms sensor inputs into real-time failure probabilities. This framework allows industrial operators to schedule target maintenance actions exactly when needed, extending machinery lifespan and improving overall equipment effectiveness (OEE).


## System Architecture & Workflow Engineering

The engineering pipeline is organized into a modular, production-ready workflow where each notebook corresponds to a distinct data-transformation lifecycle phase:



[01_EDA & Ingestion] ──> [02_Preprocessing] ──> [03_Baseline ANN] ──> [04_Optimized ANN] ──> [05_Tuner & Threshold]
│                         │                    │                    │                        │
▼                         ▼                    ▼                    ▼                        ▼
• Analyze 10k rows        • Encode Type column • Input Layer (6)    • Class Weights Added    • Keras Tuner Tuning
• Flag Data Leakage       • Standard Scaling   • 32 -> 16 Dense     • Dropout / BatchNorm    • Move Cutoff to 0.80
• Drop Noise Fields       • Stratified Split   • Sigmoid Classifier • FN Reduction Focused   • Export Production Assets


### Modular Directory Lifecycle

1. **`01_Data_Understanding_EDA.ipynb`** Initial exploratory processing, missing value analysis, target profile checks, and data leakage detection.
2. **`02_Data_Preprocessing.ipynb`** Executing category mappings, distance scaling transformations, and class-stratified splits before artifact serialization.
3. **`03_ANN_Baseline.ipynb`** Constructing an unweighted vanilla deep learning benchmark to map standard classification constraints under class imbalance.
4. **`04_ANN_Optimization.ipynb`** Upgrading the baseline with regularization layers, variance stabilizers, and customized cost functions to target minority-class recall.


## Dataset Specifications & Data Leakage Control

* **Core Source Name:** AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository)
* **Dataset Structure:** 10,000 instances tracked across 14 raw structural features.
* **Target Classification:** Binary Machine Failure (`0` = Healthy Operational State, `1` = Imminent Machine Failure).

### Continuous Features & Baseline Operational Range

| Feature Variable | Description | Operational Mean ($\mu$) | Standard Deviation ($\sigma$) | Unique Values |
| :--- | :--- | :---: | :---: | :---: |
| **Air temperature [K]** | Ambient temperature of the testing facility | 300.00 K | 2.00 | 93 |
| **Process temperature [K]** | Temperature generated during internal operation | 310.01 K | 1.48 | 82 |
| **Rotational speed [rpm]** | Main motor rotational frequency | 1538.78 rpm | 179.28 | 941 |
| **Torque [Nm]** | Applied torsional stress profile | 39.99 Nm | 9.97 | 577 |
| **Tool wear [min]** | Cumulative duration of processing tool utilization | 107.95 min | 63.65 | 246 |

### Preventing Data Leakage
The source dataset contains five specific component failure flags: **TWF** (Tool Wear Failure), **HDF** (Heat Dissipation Failure), **PWF** (Power Failure), **OSF** (Overstrain Failure), and **RNF** (Random Failure). 

Linear correlation checks showed these columns are highly correlated with the target variable:



TWF  (r = 0.3629) ───┐
HDF  (r = 0.5758) ───┼───> Direct Indicators of Failure (Causes Data Leakage)
PWF  (r = 0.5228) ───┤
OSF  (r = 0.5311) ───┼───> MUST BE REMOVED BEFORE PIPELINE TRAINING
RNF  (r = 0.0045) ───┘


*Reasoning:* These features capture post-failure diagnostic states rather than pre-failure operational markers. Including them during model training would cause data leakage, making the network appear highly accurate in testing while failing completely in production. Therefore, all five columns were dropped along with non-predictive identifiers (`UDI`, `Product ID`).


## Exploratory Data Analysis Insights

### Structural Class Imbalance
The primary challenge of this dataset is a severe class imbalance. Machine failures represent a tiny fraction of normal operations:



[Class 0: Normal Operations] ─────────────────────────────────────────────── 96.61% (9,661 Samples)
[Class 1: Machine Failures]  ── 3.39% (339 Samples)


A standard model evaluating this distribution can achieve a 96.61% accuracy score simply by guessing `0` every time. This requires using robust evaluation metrics like Precision, Recall, F1-Score, and ROC-AUC instead of raw accuracy.

### Structural Machine Quality Profiles
The continuous attributes are split across three ordinal equipment type divisions representing different performance tiers:
* **L (Low-Quality Variant):** 6,000 instances (60.0% of data profile)
* **M (Medium-Quality Variant):** 2,997 instances (30.0% of data profile)
* **H (High-Quality Variant):** 1,003 instances (10.0% of data profile)


## Data Cleaning & Feature Preprocessing

To ensure optimal numerical processing within the neural network, raw attributes were run through a strict data preparation pipeline:

* **Categorical Encoding:** The structural `Type` column was processed using a `LabelEncoder`, establishing a uniform numerical distance hierarchy:
  $$\text{H (High Quality)} \longrightarrow 0, \quad \text{L (Low Quality)} \longrightarrow 1, \quad \text{M (Medium Quality)} \longrightarrow 2$$
* **Class-Stratified Partitioning:** The dataset was partitioned into an 80% training set and a 20% test set using a stratified split strategy (`stratify=y`). This ensures both partitions preserve the exact 3.39% minority failure distribution, preventing sampling bias.
* **Feature Standardization:** Because neural networks are sensitive to differing data scales, all model input dimensions were adjusted using `StandardScaler` to compute standard normal distributions:
  $$z = \frac{x - \mu}{\sigma}$$
  This centers features around zero with a standard deviation of one, preventing high-magnitude columns (like Rotational Speed) from dominating weight optimization loops over lower-magnitude metrics (like continuous Torque).


## Model Development & Iterative Optimization Tournament

The architecture was developed through an iterative process, testing different optimization strategies to improve minority-class classification performance.

### Step 1: Baseline Neural Network Architecture
The initial model was constructed without class weights or regularization layers to establish a performance baseline:
* **Hidden Structure:** Input Layer (6 continuous features) $\longrightarrow$ Dense Layer (32 units, ReLU activation) $\longrightarrow$ Dense Layer (16 units, ReLU activation) $\longrightarrow$ Output Activation (1 unit, Sigmoid function).
* **Compilation Profile:** Adam Optimizer, Binary Crossentropy Loss function.

### Step 2: Regularized & Cost-Weighted Optimization Architecture
To reduce false negatives and stabilize learning curves, the baseline was upgraded with structural regularization and cost-weighting strategies:
* **Cost Balancing:** Implemented automatic `class_weight` parameters to increase the penalty for misclassifying a minority failure instance.
* **Variance Stabilization:** Integrated `BatchNormalization` elements after hidden layer activations to control internal covariate shifts.
* **Regularization Overlays:** Positioned `Dropout` layers ($p = 0.30$) to reduce hidden co-dependencies and prevent overfitting.
* **Adaptive Learning Controls:** Configured `EarlyStopping` to halt training when validation loss stabilized, along with `ReduceLROnPlateau` to automatically scale down learning rates when performance plateaus.


[Input Features: 6]
│
▼
[Dense: 64 + ReLU] ──> [Batch Normalization] ──> [Dropout: 0.30]
│
▼
[Dense: 32 + ReLU] ──> [Batch Normalization] ──> [Dropout: 0.30]
│
▼
[Dense: 16 + ReLU] ──> [Output Classifier: Dense 1 + Sigmoid]


### Step 3: Hyperparameter Search Automation
To systematically evaluate alternative network layouts, the pipeline used **Keras Tuner Random Search** to optimize for `val_recall`. The search space evaluated the following hyperparameters:
* Number of hidden dense network layers and layer neuron densities.
* Variable dropout rates (ranging between $0.15$ and $0.45$).
* Baseline initial model optimization learning rates ($\eta \in [10^{-4}, 10^{-2}]$).


## Threshold Optimization & Calibration

When optimized purely for recall, the Keras Tuner configuration generated an excessive number of false alarms (Precision $= 0.15$, Recall $= 0.84$). This occurred because the default classification threshold of $0.50$ is unsuited for heavily skewed, cost-weighted data distributions.

To resolve this, an empirical threshold calibration sweep was conducted across eleven candidate increments from $0.30$ to $0.80$:



[Candidate Evaluation Cutoffs: 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


Setting the operational decision boundary to **`0.80`** achieved the optimal balance for real-world maintenance applications. This adjustment suppressed false alarms while maintaining strong failure detection capabilities, maximizing the overall F1-Score.


## Final Model Performance & Diagnostics

### Algorithmic Evaluation Tournament Matrix

| Evaluation Milestone Profile | Overall Accuracy | Class 1: Precision | Class 1: Recall | Class 1: F1-Score | Target Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline ANN Framework** | **97.00%** | 0.72 | 0.26 | 0.39 | Discarded Overfit |
| **Cost-Weighted Optimized ANN** | **90.95%** | 0.26 | **0.90** | 0.40 | High False Alarms |
| **Keras Tuned Configuration** | **83.00%** | 0.15 | 0.84 | 0.26 | Out-of-Box Tuner |
| **Final Calibrated ANN (Threshold 0.80)** | **94.00%** | **0.30** | **0.65** | **0.41** | **Selected Production Asset** |

### Confusion Matrix Comparisons



Baseline ANN (Threshold 0.50)           Final Calibrated ANN (Threshold 0.80)
Predicted State                               Predicted State
Normal   Fail                                 Normal   Fail
Normal  1925      7                    Normal         1830     102   (Low False Alarms)
Fail     50     18                     Fail            24      44  <-- (Captured Failures)
(Missed 50 Failures)



### Strategic Performance Diagnostic Metrics

* **Receiver Operating Characteristic (ROC-AUC Score):** **`0.91`** An ROC-AUC score of 0.91 indicates excellent discriminative capability, demonstrating that the network effectively differentiates between stable operating machinery and failing components independent of the classification threshold.



1.0 ┼───────────────────────────────────────────* * *
│                                     * * *
│                                 * *
│                             * *
│                         * *
│                     * *
│                 * * Final Selected Model:
│             * * ROC-AUC Validation Score = 0.91
│         * *
0.0 ┼─* * * *────────────────────────────────────────
0.0                                           1.0
False Positive Rate


* **Production Framework Selection Rationale:** The Tuned ANN with a $0.80$ operational threshold was selected for production deployment because it delivered the highest aggregate F1-score ($0.41$) and balanced precision-recall trade-offs. This calibration minimizes false alarms while catching $65\%$ of imminent machine failures, providing a practical solution for real-world manufacturing environments.


## Key Technical & Operational Learnings

1. **The Accuracy Paradox on Imbalanced Ingestion:** High baseline accuracy ($97\%$) can mask poor minority class performance. Without targeted evaluation metrics, structural model deficiencies can easily pass unnoticed.
2. **Business Value Alignment via Target Metrics:** In predictive maintenance applications, missed failure detections (false negatives) are far more expensive than false alarms (false positives). Optimization strategies must directly reflect these operational costs.
3. **Imbalance Mitigation via Loss Correction:** Introducing cost-weighted loss matrices significantly improved failure detection, driving true positive captures up from 18 to 61 instances during development.
4. **Post-Training Threshold Calibration:** Adjusting classification thresholds post-training can improve model performance across highly imbalanced datasets without requiring computationally intensive model restructuring.
5. **Managing Risk in Industrial Operations:** Predictive maintenance is essentially a risk management problem. The ideal system must balance the cost of preventive maintenance inspections against the financial impact of catastrophic equipment failure.


## Environment Setup & Dependency Installation

### System Infrastructure Prerequisites
Ensure your local environment uses **Python 3.11+** along with an updated pip package manager.

### 1. Repository Setup
Clone the framework repository to your local runtime space:
```bash
git clone [https://github.com/workkrishnpatel/industrial-failure-ann.git](https://github.com/workkrishnpatel/industrial-failure-ann.git)
cd industrial-failure-ann


### 2. Environment Activation

Initialize an isolated virtual workspace environment to manage dependencies cleanly:

```bash
python -m venv operational_env
source venv/bin/activate  # Windows platform initialization: operational_env\Scripts\activate

```

### 3. Core Package Ingestion

Install all required libraries for data manipulation, neural network training, and pipeline tuning:

```bash
pip install pandas numpy scikit-learn tensorflow keras keras-tuner matplotlib seaborn

```


## Project Directory Structure

industrial-failure-ann/
├── data/
│   └── predictive_maintenance.csv           # Original primary sensor asset source
├── processed_artifacts/
│   ├── X_train_scaled.csv                  # Scaled continuous training features
│   ├── X_test_scaled.csv                   # Scaled continuous testing validation features
│   ├── y_train.csv                         # Balanced ground-truth target training arrays
│   └── y_test.csv                          # Balanced ground-truth target validation testing labels
├── notebooks/
│   ├── 01_Data_Understanding_EDA.ipynb     # Leakage identification, distributions, profiling
│   ├── 02_Data_Preprocessing.ipynb         # Scaling standardizations, ordinal encoding split
│   ├── 03_ANN_Baseline.ipynb               # Non-weighted vanilla neural net exploration
│   └── 04_ANN_Optimization.ipynb           # Tuning, threshold configurations, weighted optimization
├── production_models/
│   ├── best_machine_failure_model.keras    # Best saved production neural network asset
│   └── best_threshold.txt                  # Optimized target operational decision boundary (0.80)
├── requirements.txt                        # Tracked virtual execution environments manifest
└── README.md                               # Operational system technical portfolio



## Conclusion & Strategic Impact

This project outlines an end-to-end predictive maintenance system that converts continuous raw industrial sensor data into actionable machine risk profiles. By implementing a regularized, cost-weighted Artificial Neural Network combined with post-training threshold calibration, the final model overcomes severe dataset class imbalances to achieve an **ROC-AUC score of 0.91** and an overall accuracy of **94%**.

For manufacturing operations, implementing this framework enables a shift from reactive crisis management to proactive maintenance scheduling. Armed with early failure probability alerts, engineering teams can target vulnerable machinery before failures occur, reducing unplanned downtime and improving operational safety.


## Author Info

* **Author:** Krishn Patel
* **Institutional Affiliation:** Indian Institute of Technology Bombay (IIT Bombay)
* **Academic Track:** Master of Science (M.Sc.) in Mathematics
* **Core Specialization:** Advanced Topological Structures, Linear Algebra, Real Analysis, and Python Data Architectures
* **GitHub Profile:** [workkrishnpatel](https://www.google.com/search?q=https://github.com/workkrishnpatel)
* **Email Contact:** work.krishnpatel@gmail.com
