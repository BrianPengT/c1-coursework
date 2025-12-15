import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

N_FEATURES = 5

def load_dataset(filepath: str):
    """Load a 5D dataset, validate dimensions, and drop missing rows.

    Parameters
    ----------
    filepath : str
        Path to a ``.pkl`` file containing a dict with keys ``'X'`` and ``'y'``.

    Returns
    -------
    X_clean : np.ndarray
        Cleaned feature array with shape ``(n_samples_clean, 5)``.
    y_clean : np.ndarray
        Cleaned target array with shape ``(n_samples_clean, 1)``.
    """
    print(f"Loading data from {filepath}...")
    
    # Load data from .pkl file
    try:
        data = pickle.load(open(filepath, "rb"))
        X = data['X']
        y = data['y']
    except Exception as e:
        raise ValueError(f"Failed to load or parse .pkl file: {e}")

    # Ensure X and y are numpy arrays
    try:
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    except Exception as e:
        raise ValueError(f"Failed to convert X or y to numpy arrays: {e}")

    # Input dimension validation
    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(f"Input features must be 5-dimensional (2D array). Found {X.shape} shape.")

    if X.shape[0] != y.shape[0]:
        raise ValueError(f"Number of samples in X and y must match. Found {X.shape[0]} and {y.shape[0]}.")

    # Handle missing values: remove samples with NaNs in X or y
    mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y).flatten()
    X_clean = X[mask]
    y_clean = y[mask]

    print(f"Original samples: {X.shape[0]}. Clean samples after handling missing values: {X_clean.shape[0]}")

    return X_clean, y_clean


def split_and_standardize(X: np.ndarray, y: np.ndarray, test_size: float=0.2, val_size: float=0.2, random_state: int=0):
    """Split data into train/validation/test and standardize features and targets.

    Parameters
    ----------
    X : np.ndarray
        Cleaned feature array with shape ``(n_samples_clean, 5)``.
    y : np.ndarray
        Cleaned target array with shape ``(n_samples_clean, 1)``.
    test_size : float, default=0.2
        Proportion of samples assigned to the test split.
    val_size : float, default=0.2
        Proportion of samples assigned to the validation split (w.r.t. the full dataset).
    random_state : int, default=0
        Random seed for the splits.

    Returns
    -------
    dict
        Dictionary with standardized splits (``X_train``, ``y_train``, ``X_val``, ``y_val``, ``X_test``, ``y_test``)
        and fitted scalers (``scaler_X``, ``scaler_y``).
    """
    total_size = X.shape[0]
    val_size_int = int(total_size * val_size)
    test_size_int = int(total_size * test_size)
    train_size_int = total_size - val_size_int - test_size_int
    print(f"Splitting data: {train_size_int} train, {val_size_int} val, {test_size_int} test samples.")
    if train_size_int <= 0 or val_size_int <= 0 or test_size_int <= 0:
        raise ValueError("Train, validation, and test sets must all have positive sizes.")

    # Splitting
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size_int, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size_int, random_state=random_state
    )

    # Standardization
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train)

    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)
    y_val_scaled = scaler_y.transform(y_val)
    y_test_scaled = scaler_y.transform(y_test)

    return {
        'X_train': X_train_scaled, 'y_train': y_train_scaled,
        'X_val': X_val_scaled, 'y_val': y_val_scaled,
        'X_test': X_test_scaled, 'y_test': y_test_scaled,
        'scaler_X': scaler_X, 'scaler_y': scaler_y
    }