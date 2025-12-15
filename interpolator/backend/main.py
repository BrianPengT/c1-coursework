import os
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from fivedreg.data import load_dataset, split_and_standardize
from fivedreg.model import Interpolator

# Initialize FastAPI app
app = FastAPI(title="5D Interpolator Backend")

# Add CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploaded_data" 

# Global model variable
model, scaler_X, scaler_y, data_path = None, None, None, None

class PredictionInput(BaseModel):
    """Input payload containing five feature values for inference."""
    features: list[float] 
    
    def to_numpy(self):
        """Validate and convert features to a NumPy array.

        Returns
        -------
        np.ndarray
            Feature array with shape ``(1, 5)``.
        """
        if len(self.features) != 5:
            raise ValueError("Prediction input must contain exactly 5 features.")
        return np.array(self.features).reshape(1, 5)

class TrainConfig(BaseModel):
    """Training configuration for the interpolator model.

    Attributes
    ----------
    max_iterations : int, default=200
        Maximum number of training epochs.
    learning_rate : float, default=0.001
        Learning rate for the Adam optimizer.
    batch_size : int, default=256
        Training batch size.
    hidden_depth : int, default=3
        Number of hidden layers in the MLP.
    hidden_dim : int, default=64
        Width of each hidden layer in the MLP.
    """
    max_iterations: int = 200
    learning_rate: float = 0.001
    batch_size: int = 256
    hidden_depth: int = 3
    hidden_dim: int = 64
    
@app.get("/health")
def health_check():
    """Health check endpoint.

    Returns
    -------
    dict
        Status information including whether a model is loaded and the current data path.
    """
    return {"status": "ok", "model_loaded": model is not None, "data_path": data_path}

@app.post("/upload")
async def upload_data(file: UploadFile = File(...)):
    """Upload a dataset in pickle format and return basic statistics.

    Parameters
    ----------
    file : fastapi.UploadFile
        Pickle file containing a dataset dict with keys ``'X'`` and ``'y'``.

    Returns
    -------
    dict
        Confirmation message and dataset statistics (sample counts and scaler summary).
        
        * ``'message'`` : str, confirmation message including file path.
        * ``'preview'`` : dict, dataset statistics including:   
            * ``'num_samples'`` : int, number of samples in the dataset.
            * ``'num_features'`` : int, number of features in the dataset.
            * ``'feature_means'`` : list[float], mean of each feature before standardization.
            * ``'feature_stds'`` : list[float], standard deviation of each feature before standardization.
            * ``'target_mean'`` : float, mean of the target variable before standardization.
            * ``'target_std'`` : float, standard deviation of the target variable before standardization.
    """
    global data_path
    if not file.filename.endswith(".pkl"):
        raise HTTPException(status_code=400, detail="Only .pkl files are supported.")
    
    try:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        data_path = file_path
        
        # Load and preprocess to get statistics
        X, y = load_dataset(file_path)
        splits = split_and_standardize(X, y)
        
        # Extract statistics from scalers
        preview = {
            "num_samples": X.shape[0],
            "num_features": X.shape[1],
            "feature_means": splits['scaler_X'].mean_.tolist(),
            "feature_stds": splits['scaler_X'].scale_.tolist(),
            "target_mean": float(splits['scaler_y'].mean_[0]),
            "target_std": float(splits['scaler_y'].scale_[0])
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload file: {e}")
    
    return {
        "message": f"File uploaded successfully to {file_path}.",
        "preview": preview
    }

@app.post("/train")
def train_interpolator(config: TrainConfig):
    """Train the interpolator model using the uploaded dataset.

    Parameters
    ----------
    config : TrainConfig
        Training hyperparameters and architecture settings.
        
        * ``max_iterations`` : int, maximum number of training epochs, default is 200.
        * ``learning_rate`` : float, learning rate for the Adam optimizer, default is 0.001.
        * ``batch_size`` : int, training batch size, default is 256.
        * ``hidden_depth`` : int, number of hidden layers in the MLP, default is 3.
        * ``hidden_dim`` : int, width of each hidden layer in the MLP, default is 64.

    Returns
    -------
    dict
        Confirmation message including R2 scores for train, validation, and test splits.
    """
    global model, scaler_X, scaler_y, data_path
    if data_path is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded. Please upload a .pkl file first.")
    
    # Load and preprocess dataset
    try:
        X, y = load_dataset(data_path)
        splits = split_and_standardize(X, y)
        X_train = splits['X_train']
        y_train = splits['y_train']
        X_val = splits['X_val']
        y_val = splits['y_val']
        X_test = splits['X_test']
        y_test = splits['y_test']
        scaler_X = splits['scaler_X']
        scaler_y = splits['scaler_y']
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Input Error: {ve}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error loading or preprocessing dataset: {e}")
    
    try:
        model = Interpolator(max_epochs=config.max_iterations, batch_size=config.batch_size,
                             mlp_kwargs={"hidden_layers": [config.hidden_dim] * config.hidden_depth},
                             opt_kwargs={"lr": config.learning_rate})
        model.fit(X_train, y_train, X_val, y_val, verbose=True)
        train_r2 = model.evaluate(X_train, y_train)[1]
        val_r2 = model.evaluate(X_val, y_val)[1]
        test_r2 = model.evaluate(X_test, y_test)[1]
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Training Error: {ve}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error during model training: {e}")
    return {"message": f"Model trained successfully. R2-scores on train: {train_r2:.4f}, val: {val_r2:.4f}, test: {test_r2:.4f}."}

@app.post("/predict")
def predict_interpolation(input_data: PredictionInput):
    """Make a prediction using the trained interpolator model.

    Parameters
    ----------
    input_data : PredictionInput
        Input feature values wrapped in a request body.
        
        * ``features`` : list[float], list of five feature values.

    Returns
    -------
    dict
        Predicted target value in the ``prediction`` field.
    """
    global model, scaler_X, scaler_y
    if model is None or scaler_X is None or scaler_y is None:
        raise HTTPException(status_code=400, detail="Model is not trained. Please train the model first.")
    
    try:
        X_input = input_data.to_numpy()
        X_scaled = scaler_X.transform(X_input)
        y_pred_scaled = model.predict(X_scaled)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)
        return {"prediction": float(y_pred[0, 0])}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=f"Prediction Error: {ve}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error during prediction: {e}")