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
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Global model variable
model, scaler_X, scaler_y, data_path = None, None, None, None

class PredictionInput(BaseModel):
    """A list of 5 floats representing the input features for prediction."""
    features: list[float] 
    
    def to_numpy(self):
        """Check the length of features and convert to a NumPy array (shape: (1, 5)).
        """
        if len(self.features) != 5:
            raise ValueError("Prediction input must contain exactly 5 features.")
        return np.array(self.features).reshape(1, 5)

class TrainConfig(BaseModel):
    """Configuration parameters for training the interpolator model.
    
    Parameters:
    - max_iterations: int = 200, maximum number of training iterations.
    - learning_rate: float = 0.001, learning rate for Adam optimizer.
    - batch_size: int = 256, training batch size.
    - hidden_depth: int = 3, number of hidden layers in the MLP.
    - hidden_dim: int = 64, number of neurons in each hidden layer.
    """
    max_iterations: int = 200
    learning_rate: float = 0.001
    batch_size: int = 256
    hidden_depth: int = 3
    hidden_dim: int = 64
    
@app.get("/health")
def health_check():
    """Health check endpoint to verify that the backend is running.
    """
    return {"status": "ok", "model_loaded": model is not None, "data_path": data_path}

@app.post("/upload")
async def upload_data(file: UploadFile = File(...)):
    """Endpoint to upload a .pkl dataset file.
    
    Parameters:
    - file: UploadFile, the .pkl file containing the dataset.
    
    Returns:
    - message: str, confirmation message with the saved file path.
    - preview: dict, dataset statistics including cleaned sample count and scaler statistics.
    """
    global data_path
    if not file.filename.endswith(".pkl"):
        raise HTTPException(status_code=400, detail="Only .pkl files are supported.")
    
    try:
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
    """Endpoint to train the interpolator model using the uploaded dataset.
    
    Parameters:
    - config: TrainConfig, configuration parameters for training.
    
    Returns:
    - message: str, confirmation message after training.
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
    """Endpoint to make a prediction using the trained interpolator model.
    
    Parameters:
    - input_data: PredictionInput, input features for prediction.
    
    Returns:
    - prediction: float, the predicted target value.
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