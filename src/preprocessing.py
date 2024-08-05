"""
Preprocessing module for cleaning and transforming bioactivity data.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm


def convert_to_pIC50(ic50_values: pd.Series) -> pd.Series:
    """
    Convert IC50 values (nM) to pIC50.

    pIC50 = -log10(IC50 * 10^-9) = 9 - log10(IC50)

    Parameters
    ----------
    ic50_values : pd.Series
        IC50 values in nanomolar (nM)

    Returns
    -------
    pd.Series
        pIC50 values
    """
    # Clip extremely low values to avoid infinity
    ic50_clipped = ic50_values.clip(lower=1e-4)
    pIC50 = 9 - np.log10(ic50_clipped)
    return pIC50


def classify_activity(pIC50_values: pd.Series,
                      threshold: float = 6.0) -> pd.Series:
    """
    Classify compounds as active or inactive based on pIC50.

    Parameters
    ----------
    pIC50_values : pd.Series
        pIC50 values
    threshold : float
        Classification threshold (default: 6.0, corresponding to IC50 of 1000 nM)

    Returns
    -------
    pd.Series
        Binary classification (1 = Active, 0 = Inactive)
    """
    return (pIC50_values >= threshold).astype(int)


def validate_smiles(smiles: str) -> bool:
    """
    Validate a SMILES string using RDKit.

    Parameters
    ----------
    smiles : str
        SMILES string to validate

    Returns
    -------
    bool
        True if valid, False otherwise
    """
    if pd.isna(smiles):
        return False
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None


def filter_valid_smiles(df: pd.DataFrame,
                        smiles_col: str = 'canonical_smiles') -> pd.DataFrame:
    """
    Filter DataFrame to keep only valid SMILES.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame
    smiles_col : str
        Column name containing SMILES

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame
    """
    print("Validating SMILES...")

    valid_mask = df[smiles_col].apply(validate_smiles)
    df_valid = df[valid_mask].copy()

    removed = len(df) - len(df_valid)
    print(f"Removed {removed} invalid SMILES. Remaining: {len(df_valid)}")

    return df_valid


def handle_outliers(df: pd.DataFrame,
                    column: str,
                    method: str = 'iqr',
                    factor: float = 1.5) -> pd.DataFrame:
    """
    Handle outliers in a numeric column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame
    column : str
        Column name to check for outliers
    method : str
        Method for outlier detection ('iqr' or 'zscore')
    factor : float
        Factor for outlier threshold

    Returns
    -------
    pd.DataFrame
        DataFrame with outliers removed
    """
    if method == 'iqr':
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR

        mask = (df[column] >= lower_bound) & (df[column] <= upper_bound)

    elif method == 'zscore':
        mean = df[column].mean()
        std = df[column].std()
        mask = np.abs((df[column] - mean) / std) <= factor

    else:
        raise ValueError(f"Unknown method: {method}")

    df_filtered = df[mask].copy()
    removed = len(df) - len(df_filtered)
    print(f"Removed {removed} outliers from {column}")

    return df_filtered


def preprocess_data(df: pd.DataFrame,
                    smiles_col: str = 'canonical_smiles',
                    value_col: str = 'standard_value',
                    remove_outliers: bool = True) -> pd.DataFrame:
    """
    Main preprocessing pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw bioactivity data
    smiles_col : str
        Column name for SMILES
    value_col : str
        Column name for IC50 values
    remove_outliers : bool
        Whether to remove outliers

    Returns
    -------
    pd.DataFrame
        Preprocessed DataFrame with pIC50 and activity class
    """
    print("Starting preprocessing pipeline...")

    # Make a copy
    df = df.copy()

    # Filter valid SMILES
    df = filter_valid_smiles(df, smiles_col)

    # Convert IC50 to pIC50
    print("Converting IC50 to pIC50...")
    df['pIC50'] = convert_to_pIC50(df[value_col])

    # Remove outliers if requested
    if remove_outliers:
        df = handle_outliers(df, 'pIC50', method='iqr', factor=1.5)

    # Classify activity
    print("Classifying activity...")
    df['activity_class'] = classify_activity(df['pIC50'])

    # Add activity labels
    df['activity_label'] = df['activity_class'].map({1: 'Active', 0: 'Inactive'})

    # Print summary
    print(f"\nPreprocessing complete!")
    print(f"Total compounds: {len(df)}")
    print(f"Active compounds: {df['activity_class'].sum()} ({df['activity_class'].mean()*100:.1f}%)")
    print(f"Inactive compounds: {len(df) - df['activity_class'].sum()} ({(1-df['activity_class'].mean())*100:.1f}%)")
    print(f"\npIC50 statistics:")
    print(df['pIC50'].describe())

    return df


def save_processed_data(df: pd.DataFrame,
                        filepath: str = "data/processed/processed_data.csv") -> None:
    """
    Save processed data to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        Processed DataFrame
    filepath : str
        Output file path
    """
    df.to_csv(filepath, index=False)
    print(f"Processed data saved to {filepath}")


def load_processed_data(filepath: str = "data/processed/processed_data.csv") -> pd.DataFrame:
    """
    Load processed data from CSV.

    Parameters
    ----------
    filepath : str
        Input file path

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame
    """
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    return df


if __name__ == "__main__":
    # Example usage
    from data_collection import load_raw_data

    df = load_raw_data("data/raw/bioactivity_data.csv")
    df_processed = preprocess_data(df)
    save_processed_data(df_processed)
