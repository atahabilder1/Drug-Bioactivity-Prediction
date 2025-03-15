# Machine Learning Methodology

## Problem Formulation

### Regression Task
- **Input:** Molecular features (fingerprints + descriptors)
- **Output:** pIC50 value (continuous)
- **Goal:** Predict exact potency

### Classification Task
- **Input:** Molecular features
- **Output:** Active (1) or Inactive (0)
- **Goal:** Identify promising compounds

## Data Splitting

### Train-Test Split
- **Training set:** 80% - Model learning
- **Test set:** 20% - Final evaluation

### Cross-Validation
5-fold cross-validation for robust performance estimation:
1. Split training data into 5 folds
2. Train on 4 folds, validate on 1
3. Repeat 5 times
4. Average the results

## Models Used

### Random Forest

**How it works:**
- Ensemble of decision trees
- Each tree trained on bootstrap sample
- Final prediction = average (regression) or vote (classification)

**Hyperparameters:**
| Parameter | Description | Search Range |
|-----------|-------------|--------------|
| n_estimators | Number of trees | [100, 200, 500] |
| max_depth | Tree depth | [10, 20, 30, None] |
| min_samples_split | Min samples to split | [2, 5, 10] |

**Advantages:**
- Handles high-dimensional data well
- Provides feature importance
- Robust to overfitting

### XGBoost

**How it works:**
- Gradient boosting ensemble
- Trees built sequentially to correct errors
- Regularization prevents overfitting

**Hyperparameters:**
| Parameter | Description | Search Range |
|-----------|-------------|--------------|
| n_estimators | Number of trees | [100, 200, 500] |
| max_depth | Tree depth | [3, 5, 7] |
| learning_rate | Step size | [0.01, 0.1, 0.3] |
| subsample | Row sampling | [0.8, 1.0] |

**Advantages:**
- Often best performance
- Efficient computation
- Built-in regularization

## Hyperparameter Tuning

Using GridSearchCV:
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20]
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='r2'
)
```

## Feature Importance

Random Forest provides feature importance based on:
- Mean decrease in impurity (Gini importance)
- Permutation importance (more reliable)

## References

1. Breiman, L. "Random Forests." Machine Learning (2001).
2. Chen, T., & Guestrin, C. "XGBoost: A Scalable Tree Boosting System." KDD (2016).
