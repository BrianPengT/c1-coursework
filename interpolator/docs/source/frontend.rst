Frontend
========

Uploading a dataset
-------------------
1. Open http://localhost:3000.
2. Use the upload control to select and submit a ``.pkl`` dataset (must include ``X`` and ``y`` arrays with correct shapes).

After uploading, a preview of dataset statistics is displayed. The dataset is automatically split into train (60%), validation (20%), and test (20%) sets and standardized.

Training
------------------------------------

Configurable hyperparameters
    - ``max_iterations`` (int): training epochs. Typical 50–500; default 200.
    - ``learning_rate`` (float): optimizer step size. Typical 1e-4–1e-2; default 0.001.
    - ``batch_size`` (int): batch size. Typical 64–1024; default 256.
    - ``hidden_depth`` (int): number of hidden layers. Typical 1–5; default 3.
    - ``hidden_dim`` (int): hidden layer width. Typical 16–256; default 64.

After training, train/validation/test performance metrics (MSE, R²) are displayed.

Making a prediction
-------------------
1. After training, enter five numeric feature values to the prediction form, default [0, 0, 0, 0, 0].
2. Submit and view the prediction.
