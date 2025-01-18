"""
Utility functions for visualization and data handling.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.decomposition import PCA
import os


# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def ensure_dir(directory: str) -> None:
    """Create directory if it doesn't exist."""
    if not os.path.exists(directory):
        os.makedirs(directory)


def plot_distribution(data: pd.Series,
                      title: str = "Distribution",
                      xlabel: str = "Value",
                      ylabel: str = "Count",
                      save_path: str = None,
                      figsize: tuple = (10, 6)) -> None:
    """
    Plot distribution of a variable.

    Parameters
    ----------
    data : pd.Series
        Data to plot
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    sns.histplot(data, kde=True, ax=ax)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    # Add statistics
    mean_val = data.mean()
    median_val = data.median()
    ax.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.2f}')
    ax.axvline(median_val, color='green', linestyle='--', label=f'Median: {median_val:.2f}')
    ax.legend()

    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_class_distribution(labels: pd.Series,
                            title: str = "Class Distribution",
                            save_path: str = None,
                            figsize: tuple = (8, 6)) -> None:
    """
    Plot class distribution bar chart.

    Parameters
    ----------
    labels : pd.Series
        Class labels
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    counts = labels.value_counts()
    bars = ax.bar(counts.index, counts.values)

    # Add value labels on bars
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{count}\n({count/len(labels)*100:.1f}%)',
                ha='center', va='bottom', fontsize=10)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)

    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_scatter(y_true: np.ndarray,
                 y_pred: np.ndarray,
                 title: str = "Actual vs Predicted",
                 save_path: str = None,
                 figsize: tuple = (8, 8)) -> None:
    """
    Plot actual vs predicted scatter plot for regression.

    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(y_true, y_pred, alpha=0.5, edgecolors='none')

    # Add perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Actual", fontsize=12)
    ax.set_ylabel("Predicted", fontsize=12)
    ax.legend()

    # Add R² annotation
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true, y_pred)
    ax.annotate(f'R² = {r2:.4f}', xy=(0.05, 0.95), xycoords='axes fraction',
                fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          labels: list = ['Inactive', 'Active'],
                          title: str = "Confusion Matrix",
                          save_path: str = None,
                          figsize: tuple = (8, 6)) -> None:
    """
    Plot confusion matrix heatmap.

    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    labels : list
        Class labels
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    cm = confusion_matrix(y_true, y_pred)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)

    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_roc_curve(y_true: np.ndarray,
                   y_prob: np.ndarray,
                   title: str = "ROC Curve",
                   save_path: str = None,
                   figsize: tuple = (8, 6)) -> None:
    """
    Plot ROC curve.

    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_prob : np.ndarray
        Predicted probabilities
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    ax.plot(fpr, tpr, lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random classifier')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')

    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_feature_importance(importance_df: pd.DataFrame,
                            title: str = "Feature Importance",
                            save_path: str = None,
                            figsize: tuple = (10, 8)) -> None:
    """
    Plot feature importance bar chart.

    Parameters
    ----------
    importance_df : pd.DataFrame
        DataFrame with 'feature' and 'importance' columns
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Sort by importance
    importance_df = importance_df.sort_values('importance', ascending=True)

    ax.barh(importance_df['feature'], importance_df['importance'])
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_ylabel("Feature", fontsize=12)

    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame,
                             title: str = "Descriptor Correlation",
                             save_path: str = None,
                             figsize: tuple = (10, 8)) -> None:
    """
    Plot correlation heatmap.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with numerical columns
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, ax=ax)

    ax.set_title(title, fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_pca(X: np.ndarray,
             labels: np.ndarray,
             title: str = "Chemical Space (PCA)",
             save_path: str = None,
             figsize: tuple = (10, 8)) -> None:
    """
    Plot PCA visualization of chemical space.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    labels : np.ndarray
        Class labels
    title : str
        Plot title
    save_path : str, optional
        Path to save figure
    figsize : tuple
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Perform PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    # Plot
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='coolwarm',
                         alpha=0.6, edgecolors='none')

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Activity Class', fontsize=12)

    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def save_metrics_to_csv(metrics: dict,
                        filepath: str,
                        model_name: str = None) -> None:
    """
    Save metrics to CSV file.

    Parameters
    ----------
    metrics : dict
        Dictionary of metrics
    filepath : str
        Output file path
    model_name : str, optional
        Model name to add as column
    """
    df = pd.DataFrame([metrics])
    if model_name:
        df.insert(0, 'Model', model_name)

    ensure_dir(os.path.dirname(filepath))

    # Append if file exists
    if os.path.exists(filepath):
        existing_df = pd.read_csv(filepath)
        df = pd.concat([existing_df, df], ignore_index=True)

    df.to_csv(filepath, index=False)
    print(f"Metrics saved to {filepath}")


if __name__ == "__main__":
    # Example usage
    import numpy as np

    # Test distribution plot
    data = pd.Series(np.random.normal(6, 1, 1000))
    plot_distribution(data, title="Test Distribution", xlabel="pIC50")

    # Test scatter plot
    y_true = np.random.normal(6, 1, 100)
    y_pred = y_true + np.random.normal(0, 0.5, 100)
    plot_scatter(y_true, y_pred)
