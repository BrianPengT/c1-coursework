User Example
============

This user example walks through a complete workflow: generating synthetic data, starting the application, and using the frontend to train and predict.

Step 1: Generate a Synthetic Dataset
-------------------------------------

Use the ``fivedreg.data_generator`` module to create a synthetic 5D dataset with the following attributes:

- 2000 samples
- Feature means: [1, 2, 3, 4, 5]
- Feature standard deviations: [0.1, 0.2, 0.3, 0.4, 0.5]
- Gaussian noise with standard deviation 0.1
- Random seed: 0
- Inject random missing values (NaNs)
- The dataset will be saved as ``my_dataset.pkl``.

There are two ways to generate the dataset:

**Python API**

.. code-block:: python

    from fivedreg.data_generator import generate_dataset
    
    data = generate_dataset(
        n_samples=2000,
        means=[1, 2, 3, 4, 5],
        stds=[0.1, 0.2, 0.3, 0.4, 0.5],
        noise_level=0.1,
        seed=0,
        missing_values=True,
        save_path='my_dataset.pkl'
    )
    
    print(f"Generated X: {data['X'].shape}, y: {data['y'].shape}")

**Command Line**

Starting from the ``backend/fivedreg`` directory, run:

.. code-block:: bash

    python -m fivedreg.data_generator \
        --samples 2000 \
        --means 1 2 3 4 5 \
        --stds 0.1 0.2 0.3 0.4 0.5 \
        --noise 0.1 \
        --seed 0 \
        --missing \
        --output my_dataset.pkl


Step 2: Install and Run the Application
----------------------------------------

See the :doc:`installation` page for detailed setup instructions.


Step 3: Upload the Dataset
--------------------------

1. Open http://localhost:3000 in your web browser
2. Click the file input and select your ``.pkl`` file (e.g., ``my_dataset.pkl``)
3. Click **Upload to Server**
4. A preview of the dataset is displayed. Example output:

.. code-block:: text

    Success: File uploaded successfully to uploaded_data/my_dataset.pkl.

    Dataset Statistics
    Samples (cleaned): 1905
    Features: 5
    Feature means: [0.996, 1.997, 2.982, 3.997, 4.989]
    Feature stds: [0.100, 0.197, 0.299, 0.396, 0.478]
    Target mean: 168.131
    Target std: 43.556


Step 4: Train the Model
-----------------------

1. After uploading, configure hyperparameters (or use defaults):

    - **Max Iterations:** 200 (number of training epochs)
    - **Learning Rate:** 0.001 (Adam optimizer step size)
    - **Batch Size:** 256 (samples per training batch)
    - **Hidden Depth:** 3 (number of hidden layers)
    - **Hidden Dim:** 64 (units per hidden layer)

2. Click **Start Training** and wait for the training to complete
3. Once finished, R2-scores for train, validation, and test sets are displayed. Example output:

.. code-block:: text

    Model trained successfully. R2-scores on train: 0.9998, val: 0.9994, test: 0.9993.

Step 5: Make Predictions
------------------------

1. Enter five numeric feature values in the input fields, for example:

   - Feature 1: ``1``
   - Feature 2: ``2``
   - Feature 3: ``3``
   - Feature 4: ``4``
   - Feature 5: ``5``

2. Click **Predict**
3. The predicted target value appears below the form. Example output:

.. code-block:: text

    Prediction Result
    165.452927

4. You may change the input features and make additional predictions as desired.