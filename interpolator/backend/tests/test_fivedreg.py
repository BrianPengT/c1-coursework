import pytest
import pickle
import numpy as np
from fivedreg.data_generator import generate_dataset
from fivedreg.data import load_dataset, split_and_standardize
from fivedreg.model import Interpolator

split = None

@pytest.fixture(scope="session")
def shared_tmp(tmp_path_factory):
    print("Creating shared temporary directory for tests...")
    return tmp_path_factory.mktemp("shared")

@pytest.mark.dependency()
def test_data_generator(shared_tmp):
    """Test the data generator function to ensure it creates data with correct shapes and missing values.
    """
    print("Testing data generator...")
    n_samples = 200
    means = [1, 2, 3, 4, 5]
    stds = [0.5, 1.0, 1.5, 2.0, 2.5]
    generate_dataset(n_samples=n_samples, means=means, stds=stds, missing_values=True, save_path=shared_tmp / "test_dataset_good.pkl")
    with open(shared_tmp / "test_dataset_good.pkl", 'rb') as f:
        data = pickle.load(f)
    X, y = data['X'], data['y']
    assert X.shape == (n_samples, 5)
    assert y.shape == (n_samples, 1)
    assert np.isnan(X).any() or np.isnan(y).any()
    
    with open(shared_tmp / "test_dataset_bad1.pkl", 'wb') as f:
        pickle.dump({'X': X[:, :4], 'y': y}, f)
    with open(shared_tmp / "test_dataset_bad2.pkl", 'wb') as f:
        pickle.dump({'X': X, 'y': y[:-1]}, f)
    print("Data generator tests passed.")
    
@pytest.mark.dependency(depends=["test_data_generator"])
def test_load_dataset(shared_tmp):
    """Test the dataset loading and error handling.
    """
    print("Testing dataset loading...")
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
    """Test the data splitting and standardization process.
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
    print("Testing Interpolator...")
    global split
    try:
        X_train, y_train = split['X_train'], split['y_train']
        X_val, y_val = split['X_val'], split['y_val']
        X_test, y_test = split['X_test'], split['y_test']
        X_scaler, y_scaler = split['scaler_X'], split['scaler_y']
    except Exception as e:
        pytest.fail(f"Failed to retrieve split data: {e}")
    model = Interpolator()
    model.fit(X_train, y_train, X_val, y_val, verbose=True)
    y_pred = model.predict(X_test)
    assert y_pred.shape == y_test.shape
    print("Evaluation on train set [mse (for scaled data), r2]:", model.evaluate(X_train, y_train))
    print("Evaluation on val set:", model.evaluate(X_val, y_val))
    print("Evaluation on test set:", model.evaluate(X_test, y_test))
    print("Interpolator tests passed.")
    