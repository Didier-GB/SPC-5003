# Machine Learning SPC5003 coding repository

Four models, each trained on synthetic data that I made for this repository.

| file | model | task | written with |
|---|---|---|---|
| `linear_regression.ipynb` | Linear regression | predict drinks sold from temperature and price | NumPy |
| `logistic_regression.ipynb` | Logistic regression | predict a late delivery from distance and orders waiting | NumPy |
| `mlp.ipynb` | Multi-layer perceptron | predict if a beanbag lands in a scoring ring | NumPy |
| `cnn.ipynb` | Convolutional neural network | tell a T shape from an L shape in an image | PyTorch |
| `utils.py` | shared functions | data splitting, scaling, activations, metrics, plots | NumPy, Matplotlib |

The completed tutorial notebooks are in the `tutorials` folder.

## Dependencies

Python 3 with NumPy, Matplotlib, PyTorch and Jupyter:

    pip install numpy matplotlib torch notebook

## How to run

1. Download or clone the repository.
2. Open a terminal in the repository folder and run `jupyter notebook`.
3. Open one of the four model notebooks.
4. Choose **Run All**.

Each notebook runs on its own. Keep `utils.py` in the same folder as the notebooks. No data files are needed, because each notebook creates its own data.

## How the code works

Every notebook follows the same steps:

1. Create the synthetic data with a fixed random seed.
2. Split it into training (60%), validation (20%) and test (20%) sets.
3. Set up the model (a class) and its cost function.
4. Train with gradient descent (the CNN uses mini-batches and the Adam optimiser).
5. Plot the training and validation cost.
6. Check the model on the test set.

The feature and target variables are explained at the top of each notebook.
