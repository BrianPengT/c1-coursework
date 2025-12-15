Overview
================

5D Interpolator is a full-stack web application for **5-dimensional numerical interpolation** using PyTorch multilayer perceptron (MLP) models.

Architecture
~~~~~~~~~~~~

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

Data Format
~~~~~~~~~~~

Datasets are dictionaries stored in a ``.pkl`` file with:

.. code-block:: python

    {
        'X': np.ndarray of shape (n_samples, 5),  # 5 input features
        'y': np.ndarray of shape (n_samples, 1)   # or shape (n_samples,). Target output
    }