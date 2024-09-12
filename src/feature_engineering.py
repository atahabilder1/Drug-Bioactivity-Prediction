"""
Feature engineering module for generating molecular fingerprints and descriptors.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from tqdm import tqdm


def mol_from_smiles(smiles: str):
    """
    Create RDKit molecule object from SMILES.

    Parameters
    ----------
    smiles : str
        SMILES string

    Returns
    -------
    rdkit.Chem.Mol or None
        RDKit molecule object
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol
    except:
        return None


def generate_fingerprints(smiles_list: list,
                          radius: int = 2,
                          n_bits: int = 1024) -> np.ndarray:
    """
    Generate Morgan fingerprints for a list of SMILES.

    Parameters
    ----------
    smiles_list : list
        List of SMILES strings
    radius : int
        Fingerprint radius (default: 2 for ECFP4)
    n_bits : int
        Number of bits in fingerprint (default: 1024)

    Returns
    -------
    np.ndarray
        Array of fingerprint vectors (n_molecules x n_bits)
    """
    print(f"Generating Morgan fingerprints (radius={radius}, bits={n_bits})...")

    fingerprints = []

    for smiles in tqdm(smiles_list, desc="Fingerprints"):
        mol = mol_from_smiles(smiles)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
            fp_array = np.zeros((n_bits,), dtype=int)
            for bit in fp.GetOnBits():
                fp_array[bit] = 1
            fingerprints.append(fp_array)
        else:
            # Return zeros for invalid molecules
            fingerprints.append(np.zeros(n_bits, dtype=int))

    fingerprints = np.array(fingerprints)
    print(f"Generated fingerprints shape: {fingerprints.shape}")

    return fingerprints


def calculate_descriptors(smiles_list: list) -> pd.DataFrame:
    """
    Calculate molecular descriptors using RDKit.

    Parameters
    ----------
    smiles_list : list
        List of SMILES strings

    Returns
    -------
    pd.DataFrame
        DataFrame with molecular descriptors
    """
    print("Calculating molecular descriptors...")

    descriptor_names = [
        'MolWt',           # Molecular weight
        'LogP',            # Lipophilicity
        'NumHDonors',      # H-bond donors
        'NumHAcceptors',   # H-bond acceptors
        'TPSA',            # Topological polar surface area
        'NumRotatableBonds',  # Rotatable bonds
        'NumAromaticRings',   # Aromatic rings
        'NumHeavyAtoms',      # Heavy atoms
        'FractionCSP3',       # Fraction of sp3 carbons
        'NumRings'            # Total rings
    ]

    all_descriptors = []

    for smiles in tqdm(smiles_list, desc="Descriptors"):
        mol = mol_from_smiles(smiles)

        if mol is not None:
            desc = {
                'MolWt': Descriptors.MolWt(mol),
                'LogP': Descriptors.MolLogP(mol),
                'NumHDonors': Descriptors.NumHDonors(mol),
                'NumHAcceptors': Descriptors.NumHAcceptors(mol),
                'TPSA': Descriptors.TPSA(mol),
                'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
                'NumAromaticRings': Descriptors.NumAromaticRings(mol),
                'NumHeavyAtoms': Descriptors.HeavyAtomCount(mol),
                'FractionCSP3': Descriptors.FractionCSP3(mol),
                'NumRings': Descriptors.RingCount(mol)
            }
        else:
            # Return NaN for invalid molecules
            desc = {name: np.nan for name in descriptor_names}

        all_descriptors.append(desc)

    df_descriptors = pd.DataFrame(all_descriptors)
    print(f"Calculated descriptors shape: {df_descriptors.shape}")

    return df_descriptors


def create_feature_matrix(smiles_list: list,
                          radius: int = 2,
                          n_bits: int = 1024,
                          include_descriptors: bool = True) -> tuple:
    """
    Create combined feature matrix from fingerprints and descriptors.

    Parameters
    ----------
    smiles_list : list
        List of SMILES strings
    radius : int
        Fingerprint radius
    n_bits : int
        Number of fingerprint bits
    include_descriptors : bool
        Whether to include molecular descriptors

    Returns
    -------
    tuple
        (feature_matrix, feature_names)
    """
    print("\nCreating feature matrix...")

    # Generate fingerprints
    fingerprints = generate_fingerprints(smiles_list, radius, n_bits)
    fp_names = [f'FP_{i}' for i in range(n_bits)]

    if include_descriptors:
        # Calculate descriptors
        descriptors_df = calculate_descriptors(smiles_list)

        # Handle missing values in descriptors
        descriptors_df = descriptors_df.fillna(descriptors_df.median())

        # Combine features
        feature_matrix = np.hstack([fingerprints, descriptors_df.values])
        feature_names = fp_names + list(descriptors_df.columns)
    else:
        feature_matrix = fingerprints
        feature_names = fp_names

    print(f"\nFinal feature matrix shape: {feature_matrix.shape}")
    print(f"Total features: {len(feature_names)}")
    print(f"  - Fingerprint bits: {n_bits}")
    if include_descriptors:
        print(f"  - Descriptors: {len(descriptors_df.columns)}")

    return feature_matrix, feature_names


def get_fingerprint_dataframe(smiles_list: list,
                              radius: int = 2,
                              n_bits: int = 1024) -> pd.DataFrame:
    """
    Get fingerprints as a DataFrame.

    Parameters
    ----------
    smiles_list : list
        List of SMILES strings
    radius : int
        Fingerprint radius
    n_bits : int
        Number of fingerprint bits

    Returns
    -------
    pd.DataFrame
        DataFrame with fingerprint bits as columns
    """
    fingerprints = generate_fingerprints(smiles_list, radius, n_bits)
    column_names = [f'FP_{i}' for i in range(n_bits)]
    return pd.DataFrame(fingerprints, columns=column_names)


def check_lipinski(smiles: str) -> dict:
    """
    Check Lipinski's Rule of Five for a molecule.

    Parameters
    ----------
    smiles : str
        SMILES string

    Returns
    -------
    dict
        Dictionary with Lipinski properties and violations
    """
    mol = mol_from_smiles(smiles)

    if mol is None:
        return {'valid': False}

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)

    violations = 0
    if mw > 500:
        violations += 1
    if logp > 5:
        violations += 1
    if hbd > 5:
        violations += 1
    if hba > 10:
        violations += 1

    return {
        'valid': True,
        'MolWt': mw,
        'LogP': logp,
        'HBD': hbd,
        'HBA': hba,
        'violations': violations,
        'drug_like': violations <= 1
    }


if __name__ == "__main__":
    # Example usage
    test_smiles = ['CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O']

    # Generate features
    X, feature_names = create_feature_matrix(test_smiles)
    print(f"\nFeature matrix shape: {X.shape}")

    # Check Lipinski for aspirin
    lipinski = check_lipinski('CC(=O)Oc1ccccc1C(=O)O')
    print(f"\nLipinski for Aspirin: {lipinski}")
