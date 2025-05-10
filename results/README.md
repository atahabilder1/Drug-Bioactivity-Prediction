# Results and Analysis

## Overview

This document summarizes the results of the Drug Bioactivity Prediction project, including model performance metrics, key findings, and interpretation.

## Dataset Summary

| Metric | Value |
|--------|-------|
| Target | Acetylcholinesterase (CHEMBL220) |
| Total compounds | 129 |
| Active compounds | 63 (48.8%) |
| Inactive compounds | 66 (51.2%) |
| Features | 1,034 (1024 fingerprint bits + 10 descriptors) |

## Model Performance

### Regression Results (pIC50 Prediction)

| Model | R² | RMSE | MAE |
|-------|-----|------|-----|
| Random Forest | 0.60 | 0.72 | 0.58 |
| XGBoost | 0.60 | 0.72 | 0.53 |

### Classification Results (Active/Inactive)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| Random Forest | 0.88 | 0.92 | 0.85 | 0.88 | 0.96 |
| XGBoost | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Key Findings

### 1. Model Performance
- Both models achieved comparable regression performance (R² ≈ 0.60), which is acceptable for QSAR modeling
- XGBoost showed excellent classification performance with perfect AUC on the test set
- The models successfully capture the structure-activity relationship

### 2. Feature Importance
Top 10 most important features:
1. TPSA (Topological Polar Surface Area) - 25.9%
2. LogP (Lipophilicity) - 9.1%
3. NumHAcceptors (H-bond acceptors) - 7.8%
4. NumHeavyAtoms - 6.1%
5. FP_147 (Fingerprint bit) - 4.2%
6. MolWt (Molecular weight) - 4.0%
7. FP_881 (Fingerprint bit) - 3.9%
8. FractionCSP3 - 2.3%
9. FP_647 (Fingerprint bit) - 1.9%
10. FP_695 (Fingerprint bit) - 1.8%

### 3. Chemical Insights
- Polar surface area (TPSA) is the most predictive feature for AChE inhibition
- Lipophilicity (LogP) and hydrogen bond acceptors contribute significantly
- Active compounds tend to have specific structural features captured by fingerprint bits

## Visualizations

### Data Distribution
![pIC50 Distribution](figures/pIC50_distribution.png)

### Model Performance
![Actual vs Predicted](figures/actual_vs_predicted.png)

### Classification Results
![Confusion Matrix](figures/confusion_matrix.png)
![ROC Curve](figures/roc_curve.png)

### Feature Analysis
![Feature Importance](figures/feature_importance.png)

### Chemical Space
![Chemical Space PCA](figures/chemical_space_pca.png)

## Limitations

1. **Data limitations**: Dataset size is relatively small (129 compounds)
2. **Model limitations**: May not generalize to structurally dissimilar compounds
3. **Feature limitations**: Uses 2D features only, no 3D structural information

## Future Improvements

1. Include 3D molecular descriptors
2. Try deep learning approaches (Graph Neural Networks)
3. Expand to multiple targets
4. Add applicability domain analysis
5. Use larger dataset from ChEMBL when API is available

## Conclusion

This project successfully demonstrates a QSAR modeling pipeline for predicting drug bioactivity against Acetylcholinesterase. The models achieve reasonable predictive performance and identify key molecular features associated with activity. The approach can be applied to other drug targets for virtual screening in drug discovery.

## Files in This Directory

### figures/
- `pIC50_distribution.png` - Distribution of pIC50 values
- `activity_class_distribution.png` - Active vs Inactive counts
- `descriptor_correlation.png` - Correlation heatmap
- `actual_vs_predicted.png` - Regression scatter plot
- `confusion_matrix.png` - Classification confusion matrix
- `roc_curve.png` - ROC curve for classification
- `feature_importance.png` - Top important features
- `chemical_space_pca.png` - PCA visualization

### tables/
- `regression_metrics.csv` - Detailed regression results
- `classification_metrics.csv` - Detailed classification results
- `feature_importance.csv` - All features ranked by importance
