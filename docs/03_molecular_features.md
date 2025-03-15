# Molecular Features: Fingerprints and Descriptors

## Overview

Molecules must be converted to numerical representations for machine learning. Two main approaches:
1. **Molecular Fingerprints** - Binary bit vectors
2. **Molecular Descriptors** - Calculated properties

## Molecular Fingerprints

### What are Fingerprints?
Binary vectors where each bit indicates presence/absence of specific structural features.

### Morgan Fingerprints (ECFP)

**Extended Connectivity Fingerprints** capture circular substructures around each atom.

**Parameters:**
- **Radius:** Number of bonds to consider (typically 2)
- **nBits:** Length of bit vector (typically 1024 or 2048)

**How it works:**
1. For each atom, identify its neighborhood
2. Hash the neighborhood to a bit position
3. Set that bit to 1

**Example:**
```python
from rdkit import Chem
from rdkit.Chem import AllChem

mol = Chem.MolFromSmiles('CCO')  # Ethanol
fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
```

**Advantages:**
- Captures local structural features
- Fixed-length representation
- Works well for similarity searching

## Molecular Descriptors

### Physicochemical Descriptors

| Descriptor | Description | Drug-likeness Rule |
|------------|-------------|-------------------|
| **MolWt** | Molecular weight | < 500 Da (Lipinski) |
| **LogP** | Lipophilicity | < 5 (Lipinski) |
| **NumHDonors** | H-bond donors | ≤ 5 (Lipinski) |
| **NumHAcceptors** | H-bond acceptors | ≤ 10 (Lipinski) |
| **TPSA** | Polar surface area | < 140 Å² |
| **NumRotatableBonds** | Flexibility | < 10 |

### Lipinski's Rule of Five

A drug-like compound should have:
- MW ≤ 500
- LogP ≤ 5
- HBD ≤ 5
- HBA ≤ 10

Violations suggest poor oral bioavailability.

### RDKit Descriptor Calculation

```python
from rdkit import Chem
from rdkit.Chem import Descriptors

mol = Chem.MolFromSmiles('CCO')

descriptors = {
    'MolWt': Descriptors.MolWt(mol),
    'LogP': Descriptors.MolLogP(mol),
    'NumHDonors': Descriptors.NumHDonors(mol),
    'NumHAcceptors': Descriptors.NumHAcceptors(mol),
    'TPSA': Descriptors.TPSA(mol),
    'NumRotatableBonds': Descriptors.NumRotatableBonds(mol)
}
```

## Feature Combination Strategy

For best results, combine:
1. **Morgan fingerprints (1024 bits)** - Structural features
2. **Physicochemical descriptors (~10)** - Global properties

Total features: ~1034

## References

1. Rogers, D., & Hahn, M. "Extended-Connectivity Fingerprints." JCIM (2010).
2. Lipinski, C.A. "Lead- and drug-like compounds: the rule-of-five revolution." Drug Discovery Today (2004).
