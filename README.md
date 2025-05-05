# Drug-Bioactivity-Prediction

QSAR model predicting IC50 drug potency using ChEMBL data, Morgan fingerprints, and Random Forest/XGBoost.

## Overview

Machine learning pipeline for computational drug discovery - predicting bioactivity (IC50) of compounds against Alzheimer's disease target (Acetylcholinesterase).

## Results Summary

| Model | R² Score | RMSE | AUC |
|-------|----------|------|-----|
| Random Forest | 0.XX | 0.XX | 0.XX |
| XGBoost | 0.XX | 0.XX | 0.XX |

See [results/README.md](results/README.md) for detailed analysis.

## Features

- ChEMBL bioactivity data collection
- RDKit molecular fingerprints and descriptors
- Random Forest and XGBoost models
- Comprehensive documentation and results

## Project Structure

```
Drug-Bioactivity-Prediction/
├── data/               # Raw and processed data
├── docs/               # Detailed documentation
├── notebooks/          # Jupyter notebooks
├── results/            # Figures, tables, analysis
├── src/                # Source code modules
├── models/             # Saved models
├── requirements.txt
└── README.md
```

## Documentation

Detailed documentation available in [docs/](docs/):
- Domain knowledge (drug discovery)
- QSAR fundamentals
- Molecular features explained
- ML methodology
- Evaluation metrics

## Installation

```bash
git clone https://github.com/tahabilder019/Drug-Bioactivity-Prediction.git
cd Drug-Bioactivity-Prediction
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
jupyter notebook notebooks/01_drug_bioactivity_prediction.ipynb
```

## Technologies

- Python, RDKit, ChEMBL API
- scikit-learn, XGBoost
- Pandas, NumPy, Matplotlib, Seaborn

## Author

**Anik Tahabilder**
PhD Student, Computer Science
Wayne State University

## License

MIT License
