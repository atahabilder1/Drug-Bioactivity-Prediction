"""
Model training and evaluation module.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import xgboost as xgb
import joblib
from typing import Tuple, Dict, Any


def split_data(X: np.ndarray,
               y: np.ndarray,
               test_size: float = 0.2,
               random_state: int = 42) -> Tuple:
    """
    Split data into training and test sets.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target values
    test_size : float
        Proportion of data for testing
    random_state : int
        Random seed for reproducibility

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    return X_train, X_test, y_train, y_test


# ============== REGRESSION MODELS ==============

def train_random_forest(X_train: np.ndarray,
                        y_train: np.ndarray,
                        n_estimators: int = 200,
                        max_depth: int = None,
                        random_state: int = 42,
                        task: str = 'regression') -> Any:
    """
    Train a Random Forest model.

    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training targets
    n_estimators : int
        Number of trees
    max_depth : int
        Maximum tree depth
    random_state : int
        Random seed
    task : str
        'regression' or 'classification'

    Returns
    -------
    sklearn model
        Trained model
    """
    print(f"Training Random Forest ({task})...")

    if task == 'regression':
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )

    model.fit(X_train, y_train)
    print("Training complete.")

    return model


def train_xgboost(X_train: np.ndarray,
                  y_train: np.ndarray,
                  n_estimators: int = 200,
                  max_depth: int = 5,
                  learning_rate: float = 0.1,
                  random_state: int = 42,
                  task: str = 'regression') -> Any:
    """
    Train an XGBoost model.

    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training targets
    n_estimators : int
        Number of boosting rounds
    max_depth : int
        Maximum tree depth
    learning_rate : float
        Learning rate
    random_state : int
        Random seed
    task : str
        'regression' or 'classification'

    Returns
    -------
    xgboost model
        Trained model
    """
    print(f"Training XGBoost ({task})...")

    if task == 'regression':
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1
        )

    model.fit(X_train, y_train)
    print("Training complete.")

    return model


# ============== HYPERPARAMETER TUNING ==============

def tune_hyperparameters(X_train: np.ndarray,
                         y_train: np.ndarray,
                         model_type: str = 'random_forest',
                         task: str = 'regression',
                         cv: int = 5) -> Tuple[Any, Dict]:
    """
    Tune hyperparameters using GridSearchCV.

    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training targets
    model_type : str
        'random_forest' or 'xgboost'
    task : str
        'regression' or 'classification'
    cv : int
        Number of cross-validation folds

    Returns
    -------
    tuple
        (best_model, best_params)
    """
    print(f"Tuning hyperparameters for {model_type} ({task})...")

    if model_type == 'random_forest':
        if task == 'regression':
            model = RandomForestRegressor(random_state=42, n_jobs=-1)
            scoring = 'r2'
        else:
            model = RandomForestClassifier(random_state=42, n_jobs=-1)
            scoring = 'roc_auc'

        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }

    elif model_type == 'xgboost':
        if task == 'regression':
            model = xgb.XGBRegressor(random_state=42, n_jobs=-1)
            scoring = 'r2'
        else:
            model = xgb.XGBClassifier(random_state=42, n_jobs=-1)
            scoring = 'roc_auc'

        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1]
        }

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_params_


# ============== EVALUATION ==============

def evaluate_regression(y_true: np.ndarray,
                        y_pred: np.ndarray) -> Dict[str, float]:
    """
    Evaluate regression model performance.

    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values

    Returns
    -------
    dict
        Dictionary of metrics
    """
    metrics = {
        'R2': r2_score(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred)
    }

    print("\nRegression Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    return metrics


def evaluate_classification(y_true: np.ndarray,
                            y_pred: np.ndarray,
                            y_prob: np.ndarray = None) -> Dict[str, float]:
    """
    Evaluate classification model performance.

    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    y_prob : np.ndarray, optional
        Predicted probabilities for positive class

    Returns
    -------
    dict
        Dictionary of metrics
    """
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred)
    }

    if y_prob is not None:
        metrics['AUC'] = roc_auc_score(y_true, y_prob)

    print("\nClassification Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Inactive', 'Active']))

    return metrics


def evaluate_model(model: Any,
                   X_test: np.ndarray,
                   y_test: np.ndarray,
                   task: str = 'regression') -> Dict[str, float]:
    """
    Evaluate model on test data.

    Parameters
    ----------
    model : sklearn/xgboost model
        Trained model
    X_test : np.ndarray
        Test features
    y_test : np.ndarray
        Test targets
    task : str
        'regression' or 'classification'

    Returns
    -------
    dict
        Dictionary of metrics
    """
    y_pred = model.predict(X_test)

    if task == 'regression':
        return evaluate_regression(y_test, y_pred)
    else:
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        return evaluate_classification(y_test, y_pred, y_prob)


def cross_validate(model: Any,
                   X: np.ndarray,
                   y: np.ndarray,
                   cv: int = 5,
                   scoring: str = 'r2') -> Dict[str, float]:
    """
    Perform cross-validation.

    Parameters
    ----------
    model : sklearn model
        Model to validate
    X : np.ndarray
        Features
    y : np.ndarray
        Targets
    cv : int
        Number of folds
    scoring : str
        Scoring metric

    Returns
    -------
    dict
        Cross-validation results
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)

    results = {
        'cv_mean': scores.mean(),
        'cv_std': scores.std(),
        'cv_scores': scores
    }

    print(f"\nCross-Validation ({scoring}):")
    print(f"  Mean: {results['cv_mean']:.4f}")
    print(f"  Std:  {results['cv_std']:.4f}")

    return results


def get_feature_importance(model: Any,
                           feature_names: list,
                           top_n: int = 20) -> pd.DataFrame:
    """
    Get feature importance from tree-based model.

    Parameters
    ----------
    model : sklearn/xgboost model
        Trained model with feature_importances_ attribute
    feature_names : list
        List of feature names
    top_n : int
        Number of top features to return

    Returns
    -------
    pd.DataFrame
        DataFrame with feature importances
    """
    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    })

    importance_df = importance_df.sort_values('importance', ascending=False)
    importance_df = importance_df.head(top_n).reset_index(drop=True)

    return importance_df


# ============== MODEL PERSISTENCE ==============

def save_model(model: Any, filepath: str) -> None:
    """
    Save model to file.

    Parameters
    ----------
    model : sklearn/xgboost model
        Model to save
    filepath : str
        Output file path
    """
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath: str) -> Any:
    """
    Load model from file.

    Parameters
    ----------
    filepath : str
        Model file path

    Returns
    -------
    model
        Loaded model
    """
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model


if __name__ == "__main__":
    # Example usage with dummy data
    from sklearn.datasets import make_regression

    X, y = make_regression(n_samples=1000, n_features=100, random_state=42)

    X_train, X_test, y_train, y_test = split_data(X, y)

    # Train and evaluate Random Forest
    rf_model = train_random_forest(X_train, y_train)
    rf_metrics = evaluate_model(rf_model, X_test, y_test, task='regression')

    # Train and evaluate XGBoost
    xgb_model = train_xgboost(X_train, y_train)
    xgb_metrics = evaluate_model(xgb_model, X_test, y_test, task='regression')
