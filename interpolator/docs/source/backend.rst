Backend
=======

Endpoints
---------
- ``GET /health`` – Health check
- ``POST /upload`` – Upload dataset (``.pkl`` file)
- ``POST /train`` – Train model with config: ``{max_iterations, learning_rate, batch_size, hidden_depth, hidden_dim}``
- ``POST /predict`` – Predict with: ``{features: [x1, x2, x3, x4, x5]}``

Python modules
------------------

.. automodule:: main
    :members:
    :undoc-members:
    :show-inheritance:
    :exclude-members: PredictionInput, TrainConfig