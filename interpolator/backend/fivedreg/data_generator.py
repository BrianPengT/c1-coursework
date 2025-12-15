#!/usr/bin/env python3
import numpy as np
import pickle
import argparse
from typing import Optional

def generate_dataset(n_samples: int=1000,
                     means=[0, 0, 0, 0, 0], stds=[1, 1, 1, 1, 1],
                     noise_level: float=0.0, seed: int=0, missing_values: bool=False,
                     save_path: Optional[str]=None):
    """Generate a synthetic 5D regression dataset with optional noise and missing values.

    Parameters
    ----------
    n_samples : int, default=1000
        Number of samples to generate.
    means : list of float, default=[0, 0, 0, 0, 0]
        Mean for each feature.
    stds : list of float, default=[1, 1, 1, 1, 1]
        Standard deviation for each feature.
    noise_level : float, default=0.0
        Standard deviation of Gaussian noise added to the target.
    seed : int, default=0
        Random seed for reproducibility.
    missing_values : bool, default=False
        If ``True``, randomly inject NaNs into features or targets.
    save_path : str or None, default=None
        Destination path to persist the generated dataset (pickle format).

    Returns
    -------
    dict
        Dictionary containing ``'X'`` (features) and ``'y'`` (targets).
    """
    np.random.seed(seed)
    try:
        means = np.asarray(means, dtype=np.float32)
        stds = np.asarray(stds, dtype=np.float32)
    except Exception as e:
        raise ValueError(f"Failed to convert means or stds to numpy arrays: {e}")
    if means.shape != (5,) or stds.shape != (5,):
        raise ValueError("Means and stds must be lists of length 5.")
    if n_samples < 10:
        raise ValueError("n_samples must be at least 10.")
    X = np.random.randn(n_samples, 5).astype(np.float32)
    X = X * stds + means
    
    y = (
        2.5 * X[:, 0]**2 +
        1.8 * X[:, 1] * X[:, 2] +
        -0.5 * np.sin(X[:, 3] * np.pi) +
        1.2 * X[:, 4]**3 +
        0.3 * X[:, 0] * X[:, 1] * X[:, 2]
    ) + np.random.randn(n_samples) * noise_level
    y = y.reshape(-1, 1).astype(np.float32)
    
    if missing_values:
        n_missing = max(5, n_samples // 20)
        for _ in range(n_missing):
            idx = np.random.randint(0, n_samples)
            feat = np.random.randint(0, 6)
            if feat == 5:
                y[idx, 0] = np.nan
            else:
                X[idx, feat] = np.nan
    
    if save_path:
        with open(save_path, 'wb') as f:
            pickle.dump({'X': X, 'y': y}, f)
    
    return {'X': X, 'y': y}


def main():
    """Command-line interface for generating a synthetic 5D dataset.
    
    Arguments
    ----------
    -n --samples : int, default=1000
        Number of samples to generate.
    -m --means : float (5 values), default=[0, 0, 0, 0, 0]
        Means for each of the 5 features.
    -s --stds : float (5 values), default=[1, 1, 1, 1, 1]
        Standard deviations for each of the 5 features.
    -o --output : str, default='sample_dataset.pkl'
        Output file path.
    --noise : float, default=0.0
        Noise level.
    --seed : int, default=0
        Random seed.
    --missing : flag
        Include missing values in the dataset.
    """
    parser = argparse.ArgumentParser(description='Generate synthetic 5D dataset')
    parser.add_argument('-n', '--samples', type=int, default=1000,
                        help='Number of samples to generate (default: 1000)')
    parser.add_argument('-m', '--means', type=float, nargs=5, default=[0, 0, 0, 0, 0],
                        help='Means for each of the 5 features (default: [0, 0, 0, 0, 0])')
    parser.add_argument('-s', '--stds', type=float, nargs=5, default=[1, 1, 1, 1, 1],
                        help='Standard deviations for each of the 5 features (default: [1, 1, 1, 1, 1])')
    parser.add_argument('-o', '--output', type=str, default='sample_dataset.pkl',
                        help='Output file path (default: sample_dataset.pkl)')
    parser.add_argument('--noise', type=float, default=0.0,
                        help='Noise level (default: 0.0)')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed (default: 0)')
    parser.add_argument('--missing', action='store_true',
                        help='Include missing values in the dataset')
    args = parser.parse_args()
    
    data = generate_dataset(n_samples=args.samples,
                            means=args.means, stds=args.stds,
                            noise_level=args.noise, seed=args.seed,
                            missing_values=args.missing, save_path=args.output)
    
    print(f"Dataset shape: X={data['X'].shape}, y={data['y'].shape}")
    print(f"Dataset saved to {args.output}")

if __name__ == '__main__':
    main()
