import pytest
import pickle
import numpy as np
from fivedreg.data_generator import generate_dataset
from fivedreg.data import load_dataset, split_and_standardize
from fivedreg.model import Interpolator
import os
import subprocess
import sys

split = None

@pytest.fixture(scope="session")
def shared_tmp(tmp_path_factory):
    """Generate a shared temporary directory for test artifacts.
    """
    print("Creating shared temporary directory for tests...")
    return tmp_path_factory.mktemp("shared")

@pytest.mark.dependency()
def test_data_generator(shared_tmp):
    """Ensure the data generator produces correctly shaped data and handles errors.
    
    * Checks for proper error handling with invalid inputs.
    * Validates that generated data matches expected shapes and contains missing values when specified.
    * Verifies the consistency of data generated via python function and command line script.
    * Creates several test pickle files for downstream tests.

    Parameters
    ----------
    shared_tmp : pathlib.Path
        Shared temporary directory for test artifacts.
    """
    print("Testing data generator...")
    n_samples = 200
    means = [1, 2, 3, 4, 5]
    stds = [0.5, 1.0, 1.5, 2.0, 2.5]
    
    with pytest.raises(ValueError, match="Failed to convert means or stds to numpy arrays"):
        generate_dataset(n_samples=n_samples, means=["a", 2, 3, 4, 5], stds=stds)
    with pytest.raises(ValueError, match="Means and stds must be lists of length 5."):
        generate_dataset(n_samples=n_samples, means=[1, 2, 3], stds=stds)
    with pytest.raises(ValueError, match="n_samples must be at least 10."):
        generate_dataset(n_samples=5, means=means, stds=stds)
    
    script_path = os.path.join(os.path.dirname(__file__), '..', 'fivedreg', 'data_generator.py')
    subprocess.run([sys.executable, script_path,
                    '--samples', str(n_samples),
                    '--means'] + list(map(str, means)) +
                    ['--stds'] + list(map(str, stds)) +
                    ['--missing',
                    '--output', str(shared_tmp / "test_dataset_good.pkl")],
                   check=True)
    generate_dataset(n_samples=n_samples,
                     means=means, stds=stds,
                     missing_values=True, save_path=shared_tmp / "test_dataset_good_copy.pkl")
    assert open(shared_tmp / "test_dataset_good.pkl", 'rb').read() == open(shared_tmp / "test_dataset_good_copy.pkl", 'rb').read()
    
    with open(shared_tmp / "test_dataset_good.pkl", 'rb') as f:
        data = pickle.load(f)
    X, y = data['X'], data['y']
    assert X.shape == (n_samples, 5)
    assert y.shape == (n_samples, 1)
    assert np.isnan(X).any() or np.isnan(y).any()
    
    with open(shared_tmp / "useless.txt", 'wb') as f:
        f.write(b"A useless string.")
    with open(shared_tmp / "test_dataset_bad0.pkl", 'wb') as f:
        pickle.dump({'X': X[:, :4], 'y': "A useless string"}, f)
    with open(shared_tmp / "test_dataset_bad1.pkl", 'wb') as f:
        pickle.dump({'X': X[:, :4], 'y': y}, f)
    with open(shared_tmp / "test_dataset_bad2.pkl", 'wb') as f:
        pickle.dump({'X': X, 'y': y[:-1]}, f)
    print("Data generator tests passed.")
    
@pytest.mark.dependency(depends=["test_data_generator"])
def test_load_dataset(shared_tmp):
    """Validate dataset loading logic and error handling paths.
    
    * Ensures proper exceptions are raised for invalid files.
    * Confirms that valid datasets are loaded correctly with expected shapes and no missing values.

    Parameters
    ----------
    shared_tmp : pathlib.Path
        Shared temporary directory containing prepared pickle files.
    """
    print("Testing dataset loading...")
    with pytest.raises(ValueError, match="Failed to load or parse .pkl file"):
        load_dataset(shared_tmp / "useless.txt")
    with pytest.raises(ValueError, match="Failed to convert X or y to numpy arrays"):
        load_dataset(shared_tmp / "test_dataset_bad0.pkl")
    with pytest.raises(ValueError, match="Input features must be 5-dimensional"):
        load_dataset(shared_tmp / "test_dataset_bad1.pkl")
    with pytest.raises(ValueError, match="Number of samples in X and y must match"):
        load_dataset(shared_tmp / "test_dataset_bad2.pkl")
    
    X_clean, y_clean = load_dataset(shared_tmp / "test_dataset_good.pkl")
    assert X_clean.shape[1] == 5
    assert X_clean.shape[0] == y_clean.shape[0]
    assert not np.isnan(X_clean).any()
    assert not np.isnan(y_clean).any()
    print("Dataset loading tests passed.")

@pytest.mark.dependency(depends=["test_load_dataset"])
def test_split_and_standardize(shared_tmp):
    """Check the split-and-standardize utility for correct sizes and scaling.
    
    * Validates that improper split sizes raise errors.
    * Confirms that the resulting splits have expected sizes.
    * Ensures that training data is standardized to zero mean and unit variance.

    Parameters
    ----------
    shared_tmp : pathlib.Path
        Shared temporary directory containing prepared pickle files.
    """
    print("Testing data splitting and standardization...")
    X_clean, y_clean = load_dataset(shared_tmp / "test_dataset_good.pkl")
    
    wrong_sizes = [(0.0, 0.1), (0.5, 0.6)]
    for test_size, val_size in wrong_sizes:
        with pytest.raises(ValueError, match="Train, validation, and test sets must all have positive sizes."):
            split_and_standardize(X_clean, y_clean, test_size=test_size, val_size=val_size)
    
    global split
    split = split_and_standardize(X_clean, y_clean)
    X_train, X_val, X_test = split['X_train'], split['X_val'], split['X_test']
    
    n_total = X_clean.shape[0]
    n_test = int(n_total * 0.2)
    n_val = int(n_total * 0.2)
    n_train = n_total - n_test - n_val
    
    assert X_train.shape[0] == n_train
    assert X_val.shape[0] == n_val
    assert X_test.shape[0] == n_test
    
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-1)
    assert np.allclose(X_train.std(axis=0), 1, atol=1e-1)
    print("Data splitting and standardization tests passed.")

@pytest.mark.dependency(depends=["test_split_and_standardize"])
def test_Interpolator():
    """Check the Interpolator model's training, prediction, and evaluation.
    
    * Validates that predictions and evaluations cannot be made before fitting.
    * Ensures that after fitting, predictions have the correct shape.
    """
    print("Testing Interpolator...")
    global split
    X_train, y_train = split['X_train'], split['y_train']
    X_val, y_val = split['X_val'], split['y_val']
    X_test, y_test = split['X_test'], split['y_test']
    X_scaler, y_scaler = split['scaler_X'], split['scaler_y']

    model = Interpolator(patience=3, max_epochs=500, seed=0)
    with pytest.raises(RuntimeError, match="Model has not been fitted yet"):
        model.predict(X_test)
    with pytest.raises(RuntimeError, match="Model has not been fitted yet"):
        model.evaluate(X_test, y_test)
    model.fit(X_train, y_train, X_val, y_val, verbose=True)
    y_pred = model.predict(X_test)
    assert y_pred.shape == y_test.shape
    print("Evaluation on train set [mse (for scaled data), r2]:", model.evaluate(X_train, y_train))
    print("Evaluation on val set:", model.evaluate(X_val, y_val))
    print("Evaluation on test set:", model.evaluate(X_test, y_test))
    print("Interpolator tests passed.")
    