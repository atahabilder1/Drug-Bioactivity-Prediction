# QSAR Fundamentals

## What is QSAR?

**Quantitative Structure-Activity Relationship (QSAR)** is a computational modeling method that relates chemical structure to biological activity. The core principle: similar structures have similar activities.

## The QSAR Equation

```
Activity = f(Molecular Descriptors)
```

Where:
- **Activity** = Biological response (e.g., IC50)
- **Molecular Descriptors** = Numerical representations of structure

## Understanding IC50

### Definition
**IC50** (Half-maximal Inhibitory Concentration) is the concentration of a drug required to inhibit a biological process by 50%.

### Interpretation
| IC50 Value | Potency |
|------------|---------|
| < 10 nM | Extremely potent |
| 10-100 nM | Very potent |
| 100-1000 nM | Moderately potent |
| 1-10 μM | Weak |
| > 10 μM | Very weak / Inactive |

### pIC50 Transformation

We convert IC50 to pIC50 for better ML performance:

```
pIC50 = -log10(IC50 in Molar)
pIC50 = -log10(IC50 × 10⁻⁹)  [when IC50 is in nM]
pIC50 = 9 - log10(IC50)      [simplified]
```

**Why pIC50?**
- Converts to linear scale (better for regression)
- Higher values = more potent (intuitive)
- Normally distributed (better for ML)

| IC50 (nM) | pIC50 |
|-----------|-------|
| 1 | 9.0 |
| 10 | 8.0 |
| 100 | 7.0 |
| 1000 | 6.0 |
| 10000 | 5.0 |

## Activity Classification

For classification tasks:
- **Active:** pIC50 ≥ 6 (IC50 < 1000 nM)
- **Inactive:** pIC50 < 6 (IC50 ≥ 1000 nM)

## QSAR Workflow

1. **Data Collection** - Gather compounds with known activity
2. **Data Preprocessing** - Clean and standardize
3. **Feature Generation** - Calculate molecular descriptors
4. **Model Training** - Build ML model
5. **Validation** - Test on unseen data
6. **Prediction** - Apply to new compounds

## References

1. Hansch, C., & Fujita, T. "p-σ-π Analysis. A Method for the Correlation of Biological Activity and Chemical Structure." JACS (1964).
2. Tropsha, A. "Best Practices for QSAR Model Development, Validation, and Exploitation." Molecular Informatics (2010).
