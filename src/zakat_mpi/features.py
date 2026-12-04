"""
Binary Data Analysis Module for MPI Dataset.

This module provides specialized analysis for binary/categorical survey data:
- Tetrachoric Correlation Matrix
- Multiple Correspondence Analysis (MCA)
- Binary data utilities
"""

import numpy as np
import pandas as pd
from scipy import integrate, stats
from scipy.optimize import brentq


def calculate_tetrachoric_correlation(x, y):
    """
    Calculate tetrachoric correlation between two binary variables.

    Tetrachoric correlation estimates the Pearson correlation between
    two latent continuous variables that underlie the observed binary data.
    It is the rho at which a standard bivariate normal, cut at thresholds
    matching the observed margins, gives the observed share of (1, 1) pairs.
    That share is computed exactly with Plackett's identity:

        P(X > h, Y > k; rho) = P(X > h) P(Y > k) + integral_0^rho phi2(h, k; r) dr

    Args:
        x: Binary array (0/1)
        y: Binary array (0/1)

    Returns:
        float: Tetrachoric correlation coefficient
    """
    x = (np.asarray(x).flatten() > 0).astype(int)
    y = (np.asarray(y).flatten() > 0).astype(int)

    # 2x2 table
    a = np.sum((x == 1) & (y == 1))  # both deprived
    b = np.sum((x == 1) & (y == 0))
    c = np.sum((x == 0) & (y == 1))
    d = np.sum((x == 0) & (y == 0))

    # Continuity correction when a cell is empty
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5

    total = a + b + c + d
    p1 = (a + b) / total   # P(X = 1)
    p2 = (a + c) / total   # P(Y = 1)
    p11 = a / total        # P(X = 1, Y = 1)

    # Thresholds of the latent standard normals
    h = stats.norm.ppf(1 - p1)
    k = stats.norm.ppf(1 - p2)

    def density(r):
        one_minus = 1.0 - r * r
        return np.exp(-(h * h - 2 * r * h * k + k * k) / (2 * one_minus)) / (2 * np.pi * np.sqrt(one_minus))

    def objective(rho):
        return p1 * p2 + integrate.quad(density, 0.0, rho)[0] - p11

    lo, hi = -0.9999, 0.9999
    f_lo, f_hi = objective(lo), objective(hi)
    if f_lo >= 0:
        return lo
    if f_hi <= 0:
        return hi
    return float(brentq(objective, lo, hi, xtol=1e-8))


def tetrachoric_correlation_matrix(df, columns=None):
    """
    Calculate tetrachoric correlation matrix for binary variables.

    Args:
        df: DataFrame with binary (0/1) columns
        columns: List of column names (uses all if None)

    Returns:
        DataFrame: Tetrachoric correlation matrix
    """
    if columns is None:
        columns = df.columns.tolist()

    n_vars = len(columns)
    corr_matrix = np.eye(n_vars)

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            rho = calculate_tetrachoric_correlation(
                df[columns[i]].values,
                df[columns[j]].values
            )
            corr_matrix[i, j] = rho
            corr_matrix[j, i] = rho

    return pd.DataFrame(corr_matrix, index=columns, columns=columns)


def identify_redundant_features(corr_matrix, threshold=0.9):
    """
    Identify redundant features based on high tetrachoric correlation.

    Args:
        corr_matrix: Tetrachoric correlation matrix
        threshold: Correlation threshold for redundancy

    Returns:
        list: List of tuples (var1, var2, correlation) for redundant pairs
    """
    redundant = []
    columns = corr_matrix.columns.tolist()

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            corr = corr_matrix.iloc[i, j]
            if abs(corr) > threshold:
                redundant.append((columns[i], columns[j], corr))

    return redundant


def drop_redundant(binary_df, corr_matrix, threshold=0.9):
    """
    Drop one indicator from each redundant pair: the one with the lower variance.

    Args:
        binary_df: DataFrame of 0/1 indicators
        corr_matrix: Tetrachoric correlation matrix of those indicators
        threshold: Absolute correlation above which a pair is redundant

    Returns:
        tuple: (kept columns, dropped columns, redundant pairs)
    """
    pairs = identify_redundant_features(corr_matrix, threshold=threshold)
    dropped = set()
    for var1, var2, _ in pairs:
        dropped.add(var2 if binary_df[var1].var() >= binary_df[var2].var() else var1)
    kept = [col for col in corr_matrix.columns if col not in dropped]
    return kept, [col for col in corr_matrix.columns if col in dropped], pairs


def perform_mca(df, columns=None, n_components=None):
    """
    Perform Multiple Correspondence Analysis (MCA) on categorical/binary data.

    MCA is correspondence analysis of the indicator matrix, which has one 0/1
    column per category of each variable (for a binary indicator: `name_0` and
    `name_1`). It is the counterpart of PCA for categorical data.

    Args:
        df: DataFrame with categorical/binary columns
        columns: List of column names (uses all if None)
        n_components: Number of components to return (default: min(n_vars-1, 10))

    Returns:
        dict with:
            - 'coordinates': Row (household) principal coordinates
            - 'explained_inertia': Share of the total inertia per component
            - 'total_inertia': Total inertia
            - 'column_coordinates': Category principal coordinates
            - 'eigenvalues': Principal inertias (eigenvalues) per component
            - 'n_components': Number of components returned
    """
    if columns is None:
        columns = df.columns.tolist()

    data = df[columns].copy()
    for col in columns:
        values = data[col]
        if pd.api.types.is_float_dtype(values) and values.dropna().eq(values.dropna().round()).all():
            values = values.astype("Int64")
        data[col] = values.astype("category")

    # Indicator matrix: one column per observed category
    indicator_df = pd.get_dummies(data, prefix_sep='_')
    Z = indicator_df.values.astype(float)

    # Correspondence matrix and masses
    P = Z / Z.sum()
    row_masses = P.sum(axis=1)
    col_masses = P.sum(axis=0)

    # Standardised residuals
    r_inv_sqrt = 1.0 / np.sqrt(row_masses)
    c_inv_sqrt = 1.0 / np.sqrt(col_masses)
    S = r_inv_sqrt[:, None] * (P - np.outer(row_masses, col_masses)) * c_inv_sqrt[None, :]

    U, singular_values, Vt = np.linalg.svd(S, full_matrices=False)
    eigenvalues = singular_values ** 2

    # At most J - Q non-trivial dimensions (J categories, Q variables)
    max_dims = max(1, Z.shape[1] - len(columns))
    eigenvalues = eigenvalues[:max_dims]
    total_inertia = eigenvalues.sum()
    explained_inertia = eigenvalues / total_inertia if total_inertia > 0 else eigenvalues

    if n_components is None:
        n_components = min(len(columns) - 1, 10)
    n_components = max(1, min(n_components, max_dims))

    sv = singular_values[:n_components]
    row_coords = r_inv_sqrt[:, None] * U[:, :n_components] * sv
    col_coords = c_inv_sqrt[:, None] * Vt[:n_components, :].T * sv

    component_names = [f'Dim{i+1}' for i in range(n_components)]

    row_coord_df = pd.DataFrame(row_coords, index=df.index, columns=component_names)
    col_coord_df = pd.DataFrame(col_coords, index=indicator_df.columns, columns=component_names)

    return {
        'coordinates': row_coord_df,
        'explained_inertia': explained_inertia[:n_components],
        'total_inertia': total_inertia,
        'column_coordinates': col_coord_df,
        'eigenvalues': eigenvalues[:n_components],
        'n_components': n_components
    }


def is_binary_column(series, threshold=0.1):
    """
    Check if a column is binary or nearly binary.

    Args:
        series: pandas Series
        threshold: Maximum proportion of values outside {0,1} to allow

    Returns:
        bool: True if column is binary
    """
    unique_vals = series.dropna().unique()

    # Check if only 0 and 1
    if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
        return True

    # Check if only 2 unique values
    if len(unique_vals) == 2:
        return True

    return False


def get_binary_columns(df):
    """
    Identify binary columns in a DataFrame.

    Args:
        df: pandas DataFrame

    Returns:
        list: Column names that are binary
    """
    binary_cols = []
    for col in df.columns:
        if is_binary_column(df[col]):
            binary_cols.append(col)
    return binary_cols


def binarize_dataframe(df, columns=None):
    """
    Convert DataFrame columns to binary (0/1) format.

    Args:
        df: pandas DataFrame
        columns: Columns to convert (uses all if None)

    Returns:
        DataFrame with binary values
    """
    if columns is None:
        columns = df.columns.tolist()

    result = df[columns].copy()

    for col in columns:
        unique_vals = result[col].dropna().unique()

        if len(unique_vals) <= 2:
            # Already binary or can be made binary
            if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                result[col] = result[col].astype(int)
            else:
                # Map to 0/1
                sorted_vals = sorted(unique_vals)
                result[col] = result[col].map({sorted_vals[0]: 0, sorted_vals[-1]: 1})
        else:
            # Convert to binary based on median
            median_val = result[col].median()
            result[col] = (result[col] > median_val).astype(int)

    return result
