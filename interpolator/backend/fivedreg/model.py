import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Adam
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from typing import Optional, List

DEVICE = torch.device('cpu')

class MLP(nn.Module):
    """Multi-layer perceptron used for interpolation.

    Parameters
    ----------
    in_dim : int, default=5
        Input feature dimension.
    hidden_layers : list of int, default=[64, 64, 64]
        Width of each hidden layer.
    out_dim : int, default=1
        Output dimension.
    act : torch.nn.Module, default=torch.nn.ReLU
        Activation class applied after each linear layer except the last.
    """
    def __init__(self, in_dim: int=5, hidden_layers: List[int]=[64, 64, 64], out_dim: int=1, act: nn.Module=nn.ReLU):
        """Initialize the MLP architecture.
        """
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
    """Train an MLP on standardized data using MSE loss and Adam.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature array.
    y_train : np.ndarray
        Training target array.
    X_val : np.ndarray
        Validation feature array.
    y_val : np.ndarray
        Validation target array.
    batch_size : int, default=256
        Training batch size.
    max_epochs : int, default=200
        Maximum number of epochs.
    patience : int or None, default=None
        Number of epochs without validation improvement before early stopping. ``None`` disables early stopping.
    mlp_kwargs : dict, default={}
        Keyword arguments forwarded to ``MLP``.
    opt_kwargs : dict, default={}
        Keyword arguments forwarded to ``torch.optim.Adam``.
    seed : int or None, default=0
        Random seed for reproducibility. ``None`` leaves the global seed unchanged.
    verbose : bool, default=False
        If ``True``, print training progress.
    verbose_epoch : int, default=20
        Epoch interval at which progress is printed when ``verbose`` is ``True``.

    Returns
    -------
    torch.nn.Module
        Trained model with the best validation checkpoint loaded.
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
    """Provide a scikit-learn-like interface around the PyTorch MLP.

    Attributes
    ----------
    batch_size : int, default=256
        Training batch size.
    max_epochs : int, default=200
        Maximum number of epochs.
    patience : int or None, default=None
        Number of epochs without improvement before early stopping. ``None`` disables early stopping.
    mlp_kwargs : dict, default={}
        Keyword arguments for the underlying ``MLP``.
    opt_kwargs : dict, default={}
        Keyword arguments for ``torch.optim.Adam``.
    seed : int or None, default=None
        Random seed for reproducibility. ``None`` leaves the global seed unchanged.
    verbose_epoch : int, default=20
        Epoch interval for verbose output when enabled.
    """
    def __init__(self, **kwargs):
        """Initialize the Interpolator with training hyperparameters and an empty model.
        """
        self.kwargs = kwargs
        self.model = None

    def fit(self,
            X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
            verbose: bool=False):
        """Train the wrapped MLP on standardized data.

        Parameters
        ----------
        X_train : np.ndarray
            Training feature array.
        y_train : np.ndarray
            Training target array.
        X_val : np.ndarray
            Validation feature array.
        y_val : np.ndarray
            Validation target array.
        verbose : bool, default=False
            If ``True``, print training progress.

        Returns
        -------
        Interpolator
            Instance with a fitted model.
        """
        self.model = train_model(X_train, y_train, X_val, y_val, verbose=verbose, **self.kwargs)
        return self

    def predict(self, X: np.ndarray):
        """Generate predictions for standardized feature inputs.

        Parameters
        ----------
        X : np.ndarray
            Standardized feature array with shape ``(n_samples, 5)``.

        Returns
        -------
        np.ndarray
            Predicted targets with shape ``(n_samples, 1)``.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call .fit() first.")
            
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            predictions_tensor = self.model(X_tensor)
            
        return predictions_tensor.cpu().numpy()
    
    def evaluate(self, X: np.ndarray, y: np.ndarray):
        """Evaluate the fitted model on standardized data.

        Parameters
        ----------
        X : np.ndarray
            Standardized feature array with shape ``(n_samples, 5)``.
        y : np.ndarray
            Standardized target array with shape ``(n_samples, 1)``.

        Returns
        -------
        mse : float
            Mean squared error.
        r2 : float
            R2 score.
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