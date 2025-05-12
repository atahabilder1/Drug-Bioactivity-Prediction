# Drug Bioactivity Prediction

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![RDKit](https://img.shields.io/badge/RDKit-2023.9%2B-green.svg)](https://www.rdkit.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **Quantitative Structure-Activity Relationship (QSAR)** machine learning pipeline for predicting drug bioactivity (IC50) against Acetylcholinesterase — a key therapeutic target for Alzheimer's disease treatment.

---

## Table of Contents

- [Overview](#overview)
- [Background](#background)
- [Dataset](#dataset)
- [Methodology](#methodology)
  - [Data Collection](#1-data-collection)
  - [Exploratory Data Analysis](#2-exploratory-data-analysis)
  - [Data Preprocessing](#3-data-preprocessing)
  - [Feature Engineering](#4-feature-engineering)
  - [Model Training](#5-model-training)
  - [Model Evaluation](#6-model-evaluation)
- [Results](#results)
  - [Regression Performance](#regression-performance)
  - [Classification Performance](#classification-performance)
  - [Feature Importance](#feature-importance)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Technologies](#technologies)
- [Documentation](#documentation)
- [Future Improvements](#future-improvements)
- [Author](#author)
- [License](#license)

---

## Overview

Drug discovery is a costly and time-consuming process, often taking 10-15 years and billions of dollars to bring a single drug to market. **Computational approaches** like QSAR modeling can significantly accelerate early-stage drug discovery by predicting biological activity from molecular structure.

This project implements a complete QSAR pipeline that:

- Collects bioactivity data from the **ChEMBL database**
- Generates molecular representations using **Morgan fingerprints** and **RDKit descriptors**
- Trains and evaluates **Random Forest** and **XGBoost** models
- Predicts both continuous pIC50 values (regression) and activity class (classification)

---

## Background

### The Target: Acetylcholinesterase (AChE)

**Acetylcholinesterase** is an enzyme that breaks down the neurotransmitter acetylcholine. In Alzheimer's disease, reduced acetylcholine levels contribute to cognitive decline. **AChE inhibitors** (like Donepezil, Rivastigmine, and Galantamine) are FDA-approved treatments that increase acetylcholine availability.

### What is IC50?

**IC50** (Half-maximal Inhibitory Concentration) measures drug potency — the concentration required to inhibit 50% of enzyme activity.

| IC50 Value | Potency Level |
|------------|---------------|
| < 100 nM | Highly potent |
| 100 nM - 1 μM | Moderately potent |
| 1 μM - 10 μM | Weakly potent |
| > 10 μM | Inactive |

We convert IC50 to **pIC50** (`pIC50 = -log10(IC50)`) for better statistical properties in modeling.

---

## Dataset

| Property | Value |
|----------|-------|
| **Source** | ChEMBL Database (CHEMBL220) |
| **Target** | Acetylcholinesterase |
| **Compounds** | 129 unique molecules |
| **Activity Measure** | IC50 (nM) → pIC50 |
| **Active Compounds** | 63 (48.8%) with pIC50 ≥ 6 |
| **Inactive Compounds** | 66 (51.2%) with pIC50 < 6 |

### pIC50 Distribution

<p align="center">
  <img src="results/figures/pIC50_distribution.png" alt="pIC50 Distribution" width="800"/>
</p>

---

## Methodology

### 1. Data Collection

- Fetched bioactivity data from **ChEMBL** using their Python API
- Filtered for IC50 measurements in nanomolar (nM) units
- Retrieved canonical SMILES representations for each compound

```python
from chembl_webresource_client.new_client import new_client

activity = new_client.activity
activities = activity.filter(
    target_chembl_id="CHEMBL220",
    standard_type="IC50",
    standard_units="nM"
)
```

### 2. Exploratory Data Analysis

- Analyzed distribution of IC50/pIC50 values
- Examined class balance (active vs. inactive)
- Visualized molecular property distributions
- Identified correlations between descriptors

<p align="center">
  <img src="results/figures/descriptor_correlation.png" alt="Descriptor Correlation" width="600"/>
</p>

### 3. Data Preprocessing

| Step | Description |
|------|-------------|
| **SMILES Validation** | Verified molecular structures using RDKit |
| **Duplicate Removal** | Aggregated duplicates using median IC50 |
| **IC50 → pIC50** | Converted using `pIC50 = 9 - log10(IC50)` |
| **Activity Classification** | Active (pIC50 ≥ 6) vs. Inactive (pIC50 < 6) |
| **Outlier Handling** | Applied IQR-based filtering |

### 4. Feature Engineering

Generated **1,034 molecular features**:

#### Morgan Fingerprints (ECFP4)
- **1,024 bits** capturing circular substructures
- Radius = 2 (equivalent to ECFP4)
- Encodes presence/absence of molecular fragments

```python
from rdkit.Chem import AllChem

fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
```

#### Molecular Descriptors (10 features)

| Descriptor | Description |
|------------|-------------|
| `MolWt` | Molecular weight |
| `LogP` | Lipophilicity (partition coefficient) |
| `NumHDonors` | Hydrogen bond donors |
| `NumHAcceptors` | Hydrogen bond acceptors |
| `TPSA` | Topological polar surface area |
| `NumRotatableBonds` | Molecular flexibility |
| `NumAromaticRings` | Aromatic ring count |
| `NumHeavyAtoms` | Non-hydrogen atom count |
| `FractionCSP3` | Fraction of sp³ carbons |
| `NumRings` | Total ring count |

### 5. Model Training

Implemented two ensemble models with hyperparameter tuning:

#### Random Forest
- Ensemble of decision trees with bootstrap sampling
- GridSearchCV for hyperparameter optimization
- 5-fold cross-validation

#### XGBoost
- Gradient boosting with regularization
- Handles sparse fingerprint data efficiently
- Tuned learning rate, max depth, and estimators

```python
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.05, 0.1]
}
```

### 6. Model Evaluation

- **Train/Test Split**: 80/20 stratified split
- **Cross-Validation**: 5-fold CV for robust estimation
- **Metrics**: R², RMSE, MAE (regression); Accuracy, Precision, Recall, F1, AUC (classification)

---

## Results

### Regression Performance

Predicting continuous pIC50 values:

| Model | R² Score | RMSE | MAE |
|-------|----------|------|-----|
| **Random Forest** | 0.60 | 0.72 | 0.58 |
| **XGBoost** | 0.60 | 0.72 | 0.53 |

<p align="center">
  <img src="results/figures/actual_vs_predicted.png" alt="Actual vs Predicted" width="800"/>
</p>

> **Interpretation**: R² = 0.60 indicates the models explain 60% of variance in pIC50, which is acceptable for QSAR modeling where R² > 0.5 is generally considered reasonable.

### Classification Performance

Predicting Active (pIC50 ≥ 6) vs. Inactive (pIC50 < 6):

| Model | Accuracy | Precision | Recall | F1 Score | AUC |
|-------|----------|-----------|--------|----------|-----|
| **Random Forest** | 0.88 | 0.92 | 0.85 | 0.88 | 0.96 |
| **XGBoost** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

<p align="center">
  <img src="results/figures/roc_curve.png" alt="ROC Curve" width="500"/>
</p>

<p align="center">
  <img src="results/figures/confusion_matrix.png" alt="Confusion Matrix" width="700"/>
</p>

### Feature Importance

Top molecular features predictive of AChE inhibition:

| Rank | Feature | Importance | Description |
|------|---------|------------|-------------|
| 1 | **TPSA** | 25.9% | Topological polar surface area |
| 2 | **LogP** | 9.1% | Lipophilicity |
| 3 | **NumHAcceptors** | 7.8% | Hydrogen bond acceptors |
| 4 | **NumHeavyAtoms** | 6.1% | Molecular size |
| 5 | **MolWt** | 4.0% | Molecular weight |

<p align="center">
  <img src="results/figures/feature_importance.png" alt="Feature Importance" width="600"/>
</p>

### Chemical Space Visualization

PCA projection showing separation between active and inactive compounds:

<p align="center">
  <img src="results/figures/chemical_space_pca.png" alt="Chemical Space PCA" width="600"/>
</p>

---

## Project Structure

```
Drug-Bioactivity-Prediction/
│
├── data/
│   ├── raw/                    # Raw data from ChEMBL
│   └── processed/              # Cleaned and processed data
│
├── docs/                       # Detailed documentation
│   ├── README.md               # Documentation index
│   ├── 01_domain_knowledge.md  # Drug discovery background
│   ├── 02_qsar_fundamentals.md # QSAR and IC50 explained
│   ├── 03_molecular_features.md# Fingerprints and descriptors
│   ├── 04_ml_methodology.md    # ML approach details
│   └── 05_evaluation_metrics.md# Metrics interpretation
│
├── models/                     # Saved trained models
│   ├── random_forest_regressor.pkl
│   ├── random_forest_classifier.pkl
│   ├── xgboost_regressor.pkl
│   └── xgboost_classifier.pkl
│
├── notebooks/
│   └── 01_drug_bioactivity_prediction.ipynb  # Main analysis notebook
│
├── results/
│   ├── README.md               # Results summary
│   ├── figures/                # All visualizations
│   │   ├── pIC50_distribution.png
│   │   ├── activity_class_distribution.png
│   │   ├── descriptor_correlation.png
│   │   ├── actual_vs_predicted.png
│   │   ├── confusion_matrix.png
│   │   ├── roc_curve.png
│   │   ├── feature_importance.png
│   │   └── chemical_space_pca.png
│   └── tables/                 # Metrics in CSV format
│       ├── regression_metrics.csv
│       ├── classification_metrics.csv
│       └── feature_importance.csv
│
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/atahabilder1/Drug-Bioactivity-Prediction.git
cd Drug-Bioactivity-Prediction

# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate        # Linux/Mac
# or
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
rdkit>=2023.9.1
chembl_webresource_client>=0.10.8
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.0
tqdm>=4.65.0
```

---

## Usage

### Running the Notebook

```bash
# Start Jupyter
jupyter notebook notebooks/01_drug_bioactivity_prediction.ipynb
```

### Using Trained Models

```python
import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

# Load model
model = joblib.load('models/random_forest_regressor.pkl')

# Generate features for a new molecule
smiles = "CCO"  # Example: Ethanol
mol = Chem.MolFromSmiles(smiles)

# Create fingerprint + descriptors
fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
fp_array = np.array([fp.GetBit(i) for i in range(1024)])

descriptors = [
    Descriptors.MolWt(mol),
    Descriptors.MolLogP(mol),
    # ... other descriptors
]

features = np.concatenate([fp_array, descriptors]).reshape(1, -1)

# Predict pIC50
predicted_pIC50 = model.predict(features)
```

---

## Technologies

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.8+ |
| **Cheminformatics** | RDKit, ChEMBL API |
| **Machine Learning** | scikit-learn, XGBoost |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Development** | Jupyter Notebook |

---

## Documentation

Comprehensive documentation is available in the [`docs/`](docs/) folder:

| Document | Description |
|----------|-------------|
| [Domain Knowledge](docs/01_domain_knowledge.md) | Drug discovery background and AChE target |
| [QSAR Fundamentals](docs/02_qsar_fundamentals.md) | Understanding QSAR, IC50, and pIC50 |
| [Molecular Features](docs/03_molecular_features.md) | Fingerprints and descriptor calculations |
| [ML Methodology](docs/04_ml_methodology.md) | Model selection and training approach |
| [Evaluation Metrics](docs/05_evaluation_metrics.md) | How to interpret model performance |

---

## Future Improvements

- [ ] Integrate larger dataset when ChEMBL API is available
- [ ] Add 3D molecular descriptors for better spatial representation
- [ ] Implement Graph Neural Networks for molecular property prediction
- [ ] Add applicability domain analysis for prediction confidence
- [ ] Expand to multiple drug targets
- [ ] Deploy as a web application for real-time predictions

---

## Author

**Anik Tahabilder**
PhD Student, Computer Science
Wayne State University

[![GitHub](https://img.shields.io/badge/GitHub-atahabilder1-black?logo=github)](https://github.com/atahabilder1)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- [ChEMBL Database](https://www.ebi.ac.uk/chembl/) for bioactivity data
- [RDKit](https://www.rdkit.org/) for cheminformatics tools
- [scikit-learn](https://scikit-learn.org/) and [XGBoost](https://xgboost.readthedocs.io/) for ML implementations
