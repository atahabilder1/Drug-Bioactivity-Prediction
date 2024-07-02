"""
Drug Bioactivity Prediction
QSAR model for predicting IC50 drug potency using ChEMBL data.
"""

from .data_collection import fetch_bioactivity_data, save_raw_data
from .preprocessing import preprocess_data, convert_to_pIC50, classify_activity
from .feature_engineering import generate_fingerprints, calculate_descriptors, create_feature_matrix
from .model import train_random_forest, train_xgboost, evaluate_model, tune_hyperparameters
from .utils import plot_distribution, plot_scatter, save_model, load_model

__version__ = "1.0.0"
