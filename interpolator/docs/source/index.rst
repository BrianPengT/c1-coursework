.. 5D Interpolator documentation master file, created by
   sphinx-quickstart on Mon Dec 15 11:17:36 2025.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

5D Interpolator documentation
=============================

Complete documentation for the 5D Interpolator project—a full-stack web application for 5-dimensional numerical interpolation using PyTorch MLP models.

**Key Components:**

- **Backend:** FastAPI with Python ``fivedreg`` package for model training and prediction
- **Frontend:** Next.js interactive UI for data upload, training, and inference
- **Python API:** Core ``fivedreg`` module with data loading, synthetic data generation, and MLP models

.. toctree::
   :maxdepth: 2
   :caption: Contents

   overview
   installation
   backend
   frontend
   fivedreg
   user_example
   tests
   profiling