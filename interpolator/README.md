# 5D Interpolator

5D Interpolator is a full-stack web application for **5-dimensional numerical interpolation** using PyTorch multilayer perceptron (MLP) models.

## Architecture

The system consists of three main components:

**Backend (FastAPI + Python)**
   - API for dataset upload, model training, and inference
   - ``fivedreg`` Python package encapsulating data handling and ML models
   - Data preprocessing with standardization and train/validation/test splitting
   - PyTorch-based MLP with configurable depth and width

**Frontend (Next.js)**
   - Interactive web UI for end-to-end workflow
   - Dataset upload
   - Configurable training controls (epochs, learning rate, batch size, model depth/width)
   - Real-time prediction interface

**Docker Deployment**
   - Isolated backend and frontend services
   - Multi-container setup via ``docker-compose.yml``

## Data Format

Datasets are dictionaries stored in a ``.pkl`` file with:

```python
{
    'X': np.ndarray of shape (n_samples, 5),  # 5 input features
    'y': np.ndarray of shape (n_samples, 1)   # or shape (n_samples,). Target output
}
```

Full-stack web application for 5-dimensional numerical interpolation using PyTorch MLP models.

## Quick Start

At the project root, run:

```bash
./start.sh
```

If you have Docker, you can alternatively run:

```bash
./start_docker.sh
```

**Access:**
- Frontend: http://localhost:3000
- Backend: http://localhost:8000
- Backend Docs: http://localhost:8000/docs

## Frontend Usage

1. **Upload** the `.pkl` file via web interface
2. **Train** with hyperparameters (`max_iterations`, `learning_rate`, `batch_size`, `hidden_depth`, `hidden_dim`)
3. **Predict** by entering 5 feature values

## Backend Endpoints

- `GET /health` - Health check
- `POST /upload` - Upload dataset (`.pkl` file)
- `POST /train` - Train model with config: `{max_iterations, learning_rate, batch_size, hidden_depth, hidden_dim}`
- `POST /predict` - Predict with: `{features: [x1, x2, x3, x4, x5]}`


## Documentation

Full documentation available at `docs/` directory. To build docs, run at the project root:

```bash
./build_docs.sh
```

After building, you may find the index at `docs/build/html/index.html`.

## Performance and Profiling

You may find the notebook `backend/profiling/profiling.ipynb` that contains performance profiling of the backend. The notebook is also included in the documentation.

## LLM Usage

* GitHub Copilot auto-complete is used for both backend and frontend development to speed up coding tasks, especially for docstring writing.
* GitHub Copilot Agents assist in frontend UI design, backend API integration, and documentation.