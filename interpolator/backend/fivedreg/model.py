import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Adam
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from typing import Optional, List

DEVICE = torch.device('cpu')

class MLP(nn.Module):
    """A Multi-Layer Perceptron.
    
    Parameters:
    - in_dim: int, input feature dimension.
    - hidden_layers: list of int, sizes of hidden layers.
    - out_dim: int, output dimension.
    - act: torch.nn activation class, activation function.
    """
    def __init__(self, in_dim: int=5, hidden_layers: List[int]=[64, 64, 64], out_dim: int=1, act: nn.Module=nn.ReLU):
        super().__init__()
        
        layers = [nn.Linear(in_dim, hidden_layers[0]), act()]
        for i in range(len(hidden_layers) - 1):
            layers += [nn.Linear(hidden_layers[i], hidden_layers[i+1]), act()]
        layers += [nn.Linear(hidden_layers[-1], out_dim)]
        
        self.net = nn.Sequential(*layers)

    def forward(self, x): 
        return self.net(x)

def train_model(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, 
                batch_size: int=256, max_epochs: int=200, patience: Optional[int]=None,
                mlp_kwargs: dict={}, opt_kwargs: dict={}, seed: Optional[int]=0, verbose: bool=False, 
                verbose_epoch: int=20):
    """Trains the MLP model on provided training and validation data, using MSE loss and Adam optimizer.
    
    Parameters:
    - X_train, y_train: np.ndarray, training feature and target arrays.
    - X_val, y_val: np.ndarray, validation feature and target arrays.
    - batch_size: int, training batch size.
    - max_epochs: int, maximum number of training epochs.
    - patience: (optional) int, epochs to wait for improvement before early stopping.
    - mlp_kwargs: dict, keyword arguments for MLP model.
        - in_dim: int, input feature dimension.
        - hidden_layers: list of int, sizes of hidden layers.
        - out_dim: int, output dimension.
        - act: torch.nn activation class, activation function.
    - opt_kwargs: dict, keyword arguments for Adam optimizer.
    - seed: (optional) int, random seed for reproducibility.
    - verbose: bool, whether to print training progress.
    - verbose_epoch: int, frequency of verbose output in number of epochs.
    """
    
    if seed is not None:
        torch.manual_seed(seed)

    # Load data
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32, device=DEVICE), 
        torch.tensor(y_train, dtype=torch.float32, device=DEVICE)
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32, device=DEVICE), 
        torch.tensor(y_val, dtype=torch.float32, device=DEVICE)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    # Initialize model, optimizer, and loss function
    model = MLP(**mlp_kwargs).to(DEVICE)
    opt = Adam(model.parameters(), **opt_kwargs)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    no_improve = 0
    
    if verbose:
        print(f"Starting training on {len(train_ds)} samples.")
    
    # Training loop
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        
        # Training phase
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            train_loss += loss.item() * xb.size(0)

        # Validation phase
        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for xb, yb in val_loader:
                pred = model(xb)
                val_loss += loss_fn(pred, yb).item() * xb.size(0)
        
        train_loss /= len(train_ds); val_loss /= len(val_ds)

        # Early Stopping
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            # Store best weights
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and epoch % verbose_epoch == 0:
            print(f"Epoch {epoch:4d} | train MSE {train_loss:.5f} | val MSE {val_loss:.5f}")

        if patience is not None and no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}. Best val MSE: {best_val:.5f}")
            break

    if verbose:
        print(f"Training completed. Best val MSE: {best_val:.5f}")

    # Load best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model.cpu()

class Interpolator:
    """Wrapper class to provide a fit(X, y) and predict(X) interface for the PyTorch MLP. This class assumes that the input data is already standardized.
    
    Parameters:
    - batch_size: int, training batch size.
    - max_epochs: int, maximum number of training epochs.
    - patience: (optional) int, epochs to wait for improvement before early stopping.
    - mlp_kwargs: dict, keyword arguments for MLP model.
        - in_dim: int, input feature dimension.
        - hidden_layers: list of int, sizes of hidden layers.
        - out_dim: int, output dimension.
        - act: torch.nn activation class, activation function.
    - opt_kwargs: dict, keyword arguments for Adam optimizer.
    - seed: (optional) int, random seed for reproducibility.
    - verbose_epoch: int, frequency of verbose output in number of epochs.
    """
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model = None

    def fit(self,
            X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
            verbose: bool=False):
        """Trains the MLP using the given training and validation data.
        
        Parameters:
        - X_train, y_train: np.ndarray, training feature and target arrays.
        - X_val, y_val: np.ndarray, validation feature and target arrays.
        
        Returns:
        - self
        """
        self.model = train_model(X_train, y_train, X_val, y_val, verbose=verbose, **self.kwargs)
        return self

    def predict(self, X: np.ndarray):
        """Makes predictions on new, standardized data.
        
        Parameters:
        - X: np.ndarray (n_samples, 5), feature array.
        
        Returns:
        - np.ndarray (n_samples, 1), predicted target values.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
            
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            predictions_tensor = self.model(X_tensor)
            
        return predictions_tensor.cpu().numpy()
    
    def evaluate(self, X: np.ndarray, y: np.ndarray):
        """Evaluates the model on given standardized data using MSE loss and R2 score.
        
        Parameters:
        - X: np.ndarray (n_samples, 5), feature array.
        - y: np.ndarray (n_samples, 1), target array.
        
        Returns:
        - mse: float, Mean Squared Error.
        - r2: float, R2 Score.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
        
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        
        with torch.no_grad():
            predictions_tensor = self.model(X_tensor)
            mse = mean_squared_error(y, predictions_tensor.cpu().numpy())
            r2 = r2_score(y, predictions_tensor.cpu().numpy())
        
        return mse, r2