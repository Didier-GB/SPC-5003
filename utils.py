"""Functions that are shared by the four model notebooks."""
import numpy as np
import matplotlib.pyplot as plt


def split_data(X, y, frac_train=0.6, frac_val=0.2, seed=0):
    """Shuffle the examples, then split them into training, validation and test sets."""
    rng = np.random.default_rng(seed)
    n = len(X)                                   # total number of examples
    idx = rng.permutation(n)                     # row numbers in a random order
    n_train, n_val = int(frac_train * n), int(frac_val * n)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]             # everything that is left
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx]


class StandardScaler:
    """Give every feature (column) mean 0 and standard deviation 1."""

    def fit(self, X):
        self.mean = X.mean(axis=0)               # mean of each column
        self.std = X.std(axis=0)                 # standard deviation of each column
        return self

    def transform(self, X):
        return (X - self.mean) / self.std


def sigmoid(z):
    """Map any number to the range 0 to 1."""
    return 1 / (1 + np.exp(-z))


def relu(z):
    """max(0, z), used in hidden layers."""
    return np.maximum(0, z)


def relu_slope(z):
    """Derivative of ReLU: 1 where z > 0, otherwise 0."""
    return np.where(z > 0, 1.0, 0.0)


def binary_cross_entropy(y_true, y_prob, eps=1e-12):
    """Average cross-entropy cost for 0/1 targets."""
    y_prob = np.clip(y_prob, eps, 1 - eps)       # avoid log(0)
    return -np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))


def classification_metrics(y_true, y_pred):
    """Return accuracy, precision, recall, F1 and the confusion matrix."""
    tp = np.sum((y_true == 1) & (y_pred == 1))   # true positives
    tn = np.sum((y_true == 0) & (y_pred == 0))   # true negatives
    fp = np.sum((y_true == 0) & (y_pred == 1))   # false positives
    fn = np.sum((y_true == 1) & (y_pred == 0))   # false negatives
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / max(tp + fp, 1)             # max() avoids dividing by zero
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    cm = np.array([[tn, fp], [fn, tp]])          # rows = actual, columns = predicted
    return accuracy, precision, recall, f1, cm


def print_metrics(y_true, y_pred):
    """Print the classification metrics and return the confusion matrix."""
    accuracy, precision, recall, f1, cm = classification_metrics(y_true, y_pred)
    print(f"accuracy {accuracy:.3f}, precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}")
    return cm


def plot_costs(J_train, J_val, title, xlabel="iteration"):
    """Plot the training and validation cost curves."""
    plt.figure(figsize=(7, 4))
    plt.plot(J_train, label="training")
    plt.plot(J_val, label="validation", linestyle="--")
    plt.xlabel(xlabel)
    plt.ylabel("cost J")
    plt.title(title)
    plt.legend()
    plt.show()


def plot_confusion_matrix(cm, class_names):
    """Show a 2 x 2 confusion matrix with the counts written in the cells."""
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            colour = "white" if cm[i, j] > cm.max() / 2 else "black"
            plt.text(j, i, cm[i, j], ha="center", va="center", color=colour)
    plt.xticks([0, 1], class_names)
    plt.yticks([0, 1], class_names)
    plt.xlabel("predicted")
    plt.ylabel("actual")
    plt.title("Confusion matrix (test data)")
    plt.tight_layout()
    plt.show()
