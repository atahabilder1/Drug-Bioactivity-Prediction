# Evaluation Metrics

## Regression Metrics

### R² Score (Coefficient of Determination)
```
R² = 1 - (SS_res / SS_tot)
```

**Interpretation:**
| R² Value | Quality |
|----------|---------|
| > 0.7 | Good |
| 0.5 - 0.7 | Moderate |
| < 0.5 | Poor |

For QSAR, R² > 0.5 is generally acceptable.

### RMSE (Root Mean Square Error)
```
RMSE = √(Σ(y_pred - y_true)² / n)
```

Lower is better. For pIC50, RMSE < 1.0 is good.

### MAE (Mean Absolute Error)
```
MAE = Σ|y_pred - y_true| / n
```

More robust to outliers than RMSE.

## Classification Metrics

### Confusion Matrix

```
                 Predicted
              Active  Inactive
Actual Active   TP       FN
      Inactive  FP       TN
```

### Accuracy
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

### Precision
```
Precision = TP / (TP + FP)
```
"Of predicted actives, how many are truly active?"

### Recall (Sensitivity)
```
Recall = TP / (TP + FN)
```
"Of true actives, how many did we find?"

### F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
Harmonic mean of precision and recall.

### ROC-AUC
Area under the Receiver Operating Characteristic curve.
- **AUC = 0.5:** Random guessing
- **AUC = 1.0:** Perfect classifier
- **AUC > 0.8:** Good performance

## Interpreting Results

### For Drug Discovery

| Scenario | Priority Metric |
|----------|----------------|
| Early screening | Recall (find all actives) |
| Lead optimization | Precision (reduce false positives) |
| General use | F1-Score or AUC |

### Model Comparison

Compare models using:
1. Cross-validation scores (robustness)
2. Test set performance (generalization)
3. Statistical significance tests

## References

1. Tropsha, A. "Best Practices for QSAR Model Development, Validation, and Exploitation." Molecular Informatics (2010).
2. Cherkasov, A., et al. "QSAR Modeling: Where Have You Been? Where Are You Going To?" Journal of Medicinal Chemistry (2014).
