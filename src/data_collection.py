"""
Data collection module for fetching bioactivity data from ChEMBL.
"""

import pandas as pd
from chembl_webresource_client.new_client import new_client
from tqdm import tqdm


def fetch_bioactivity_data(target_id: str = "CHEMBL220",
                           standard_type: str = "IC50",
                           standard_units: str = "nM") -> pd.DataFrame:
    """
    Fetch bioactivity data from ChEMBL for a given target.

    Parameters
    ----------
    target_id : str
        ChEMBL target ID (default: CHEMBL220 for Acetylcholinesterase)
    standard_type : str
        Type of activity measurement (default: IC50)
    standard_units : str
        Units for the measurement (default: nM)

    Returns
    -------
    pd.DataFrame
        DataFrame containing bioactivity data
    """
    print(f"Fetching bioactivity data for target: {target_id}")

    # Initialize ChEMBL client
    activity = new_client.activity

    # Fetch activities
    activities = activity.filter(
        target_chembl_id=target_id,
        standard_type=standard_type,
        standard_units=standard_units
    )

    # Convert to DataFrame
    print("Converting to DataFrame...")
    df = pd.DataFrame.from_records(activities)

    print(f"Retrieved {len(df)} records")
    return df


def filter_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter bioactivity data for quality.

    Parameters
    ----------
    df : pd.DataFrame
        Raw bioactivity DataFrame

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame
    """
    print("Filtering data...")

    initial_count = len(df)

    # Keep only records with valid SMILES
    df = df[df['canonical_smiles'].notna()]
    print(f"After removing null SMILES: {len(df)}")

    # Keep only records with valid standard_value
    df = df[df['standard_value'].notna()]
    print(f"After removing null values: {len(df)}")

    # Convert standard_value to numeric
    df['standard_value'] = pd.to_numeric(df['standard_value'], errors='coerce')
    df = df[df['standard_value'].notna()]

    # Remove negative values
    df = df[df['standard_value'] > 0]
    print(f"After removing invalid values: {len(df)}")

    # Select relevant columns
    columns_to_keep = [
        'molecule_chembl_id',
        'canonical_smiles',
        'standard_value',
        'standard_type',
        'standard_units',
        'pchembl_value',
        'assay_chembl_id',
        'target_chembl_id'
    ]

    available_columns = [col for col in columns_to_keep if col in df.columns]
    df = df[available_columns]

    print(f"Filtered from {initial_count} to {len(df)} records")
    return df


def remove_duplicates(df: pd.DataFrame,
                      smiles_col: str = 'canonical_smiles',
                      value_col: str = 'standard_value') -> pd.DataFrame:
    """
    Remove duplicate molecules, keeping the median value.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame
    smiles_col : str
        Column name for SMILES strings
    value_col : str
        Column name for activity values

    Returns
    -------
    pd.DataFrame
        DataFrame with duplicates removed
    """
    print("Removing duplicates...")

    initial_count = len(df)

    # Group by SMILES and take median of activity values
    df_grouped = df.groupby(smiles_col).agg({
        value_col: 'median',
        'molecule_chembl_id': 'first'
    }).reset_index()

    print(f"Removed duplicates: {initial_count} -> {len(df_grouped)} unique molecules")
    return df_grouped


def save_raw_data(df: pd.DataFrame, filepath: str) -> None:
    """
    Save raw data to CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save
    filepath : str
        Output file path
    """
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load raw data from CSV file.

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


def collect_data(target_id: str = "CHEMBL220",
                 output_path: str = "data/raw/bioactivity_data.csv") -> pd.DataFrame:
    """
    Main function to collect and save bioactivity data.

    Parameters
    ----------
    target_id : str
        ChEMBL target ID
    output_path : str
        Path to save the raw data

    Returns
    -------
    pd.DataFrame
        Collected and filtered data
    """
    # Fetch data
    df = fetch_bioactivity_data(target_id)

    # Filter data
    df = filter_data(df)

    # Remove duplicates
    df = remove_duplicates(df)

    # Save data
    save_raw_data(df, output_path)

    return df


if __name__ == "__main__":
    # Run data collection
    df = collect_data()
    print(f"\nFinal dataset shape: {df.shape}")
    print(f"\nDataset summary:")
    print(df.describe())
