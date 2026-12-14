"""mae_ml_models.py: your classical machine learning models (Weeks 2-10).

This is YOUR file. Keep it in your course folder (Google Drive:
MyDrive/mae-ml-course-work/). The labs and homeworks import it all semester,
so the code you write in Week 2 is reused in Weeks 3, 4, 5, 6 and in HW1-HW3.

How this file works
-------------------
* Every class and function for the semester is already here as a *stub*.
  A stub raises NotImplementedError until you write it, in the lab of the
  week named in its "Due:" line. Until then, the error is expected.
* Keep the class, method and attribute names exactly as they are. The
  course check functions (mae_ml_utils.py) look for these names.
* Docstrings list what each method takes and returns, with array shapes.
  n_examples is the number of rows (examples), n_features the number of
  columns (features), as in Raschka.
* Run mae_ml_utils.module_status(mae_ml_models) to see what is written
  and what is still a stub.

Conventions (shared with scikit-learn, so your models work inside
Pipeline, cross_val_score and GridSearchCV from Weeks 4-6)
---------------------------------------------------------
* __init__ only stores the hyperparameters, unchanged, under the same
  names as its arguments. It does no computation.
* Everything learned from data is created in fit() and its name ends with
  an underscore: w_, b_, losses_.
* fit() returns self.
* random_state seeds the random number generator, as in Raschka.

Primary reference: Raschka, Liu and Mirjalili, Machine Learning with
PyTorch and Scikit-Learn (2022). Chapter and page are given per class.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

SKELETON_VERSION = "2026.2"   # 2026.2: S1 notation (alpha, cost J with 1/2m)


# ---------------------------------------------------------------------------
# Week 2: linear regression trained by batch gradient descent
# ---------------------------------------------------------------------------
class LinearRegressionGD(RegressorMixin, BaseEstimator):
    """Linear regression trained by full-batch gradient descent.

    Due: Week 2 (Week 5 adds the l2 option)
    Reference: Raschka Ch. 9, p. 279 (built on AdalineGD, Ch. 2, p. 39).

    Parameters
    ----------
    alpha : float
        Learning rate, alpha in the S1 slides. (Raschka calls it eta and
        writes his update with a factor 2; his eta is half our alpha.)
    n_iter : int
        Number of passes (epochs) over the training data.
    random_state : int
        Seed for the random initial weights.
    l2 : float
        Strength of the L2 penalty. 0.0 means no penalty. Not used until
        Week 5: leave it at 0.0 before then.

    Attributes (created by fit)
    ---------------------------
    w_ : ndarray, shape (n_features,)
        Weights after training.
    b_ : ndarray, shape (1,)
        Bias (intercept) after training.
    losses_ : list of float, length n_iter
        Cost J after each epoch: J = (1/2m) * sum((output - y)**2), half the
        mean squared error, as in the S1 slides.
    """

    def __init__(self, alpha=0.01, n_iter=50, random_state=1, l2=0.0):
        self.alpha = alpha
        self.n_iter = n_iter
        self.random_state = random_state
        self.l2 = l2

    def fit(self, X, y):
        """Learn w_ and b_ from the training data by gradient descent.

        Due: Week 2

        X : ndarray, shape (n_examples, n_features)
        y : ndarray, shape (n_examples,)
        Returns self. Creates w_, b_ and losses_.
        """
        raise NotImplementedError("LinearRegressionGD.fit is due in Week 2. Until then this error is expected.")

    def net_input(self, X):
        """Weighted sum of the inputs plus the bias.

        Due: Week 2

        X : ndarray, shape (n_examples, n_features)
        Returns ndarray, shape (n_examples,).
        """
        raise NotImplementedError("LinearRegressionGD.net_input is due in Week 2. Until then this error is expected.")

    def activation(self, z):
        """Activation applied to the net input. For linear regression it
        returns z unchanged; LogisticRegressionGD (Week 3) overrides it.

        Due: Week 2

        z : ndarray, shape (n_examples,)
        Returns ndarray, shape (n_examples,).
        """
        raise NotImplementedError("LinearRegressionGD.activation is due in Week 2. Until then this error is expected.")

    def loss(self, y, output):
        """Cost for one epoch, as in the S1 slides: J = (1/2m) * sum((output - y)**2),
        which is half the mean squared error. From Week 5, add the L2 penalty
        when l2 > 0. LogisticRegressionGD (Week 3) overrides it.

        Due: Week 2

        y : ndarray, shape (n_examples,)
        output : ndarray, shape (n_examples,)
        Returns float.
        """
        raise NotImplementedError("LinearRegressionGD.loss is due in Week 2. Until then this error is expected.")

    def predict(self, X):
        """Predicted target values.

        Due: Week 2

        X : ndarray, shape (n_examples, n_features)
        Returns ndarray, shape (n_examples,).
        """
        raise NotImplementedError("LinearRegressionGD.predict is due in Week 2. Until then this error is expected.")


# ---------------------------------------------------------------------------
# Week 3: logistic regression as a subclass of LinearRegressionGD
# ---------------------------------------------------------------------------
def sigmoid(z):
    """Logistic sigmoid, 1 / (1 + exp(-z)). Reused by NeuralNetMLP in Week 10.

    Due: Week 3
    Reference: Raschka Ch. 3, p. 61; Ch. 11, p. 347.

    z : ndarray, any shape
    Returns ndarray, same shape as z, with values between 0 and 1.
    """
    raise NotImplementedError("sigmoid is due in Week 3. Until then this error is expected.")


class LogisticRegressionGD(ClassifierMixin, LinearRegressionGD):
    """Binary logistic regression: LinearRegressionGD with a sigmoid
    activation and the log loss. It inherits __init__, fit and net_input
    unchanged and overrides only the methods below.

    Due: Week 3
    Reference: Raschka Ch. 3, p. 66.

    Parameters and attributes are the same as LinearRegressionGD, except:
    losses_ : list of float, length n_iter
        Mean log loss after each epoch.
    """

    def activation(self, z):
        """Sigmoid of the net input: the predicted probability of class 1.

        Due: Week 3

        z : ndarray, shape (n_examples,)
        Returns ndarray, shape (n_examples,).
        """
        raise NotImplementedError("LogisticRegressionGD.activation is due in Week 3. Until then this error is expected.")

    def loss(self, y, output):
        """Mean log loss (binary cross-entropy) for one epoch.

        Due: Week 3

        y : ndarray of 0s and 1s, shape (n_examples,)
        output : ndarray of probabilities, shape (n_examples,)
        Returns float.
        """
        raise NotImplementedError("LogisticRegressionGD.loss is due in Week 3. Until then this error is expected.")

    def predict(self, X):
        """Predicted class labels: 1 where the probability is at least 0.5,
        otherwise 0.

        Due: Week 3

        X : ndarray, shape (n_examples, n_features)
        Returns ndarray of 0s and 1s, shape (n_examples,).
        """
        raise NotImplementedError("LogisticRegressionGD.predict is due in Week 3. Until then this error is expected.")


# ---------------------------------------------------------------------------
# Week 10: a multilayer perceptron from scratch
# ---------------------------------------------------------------------------
def int_to_onehot(y, num_labels):
    """One-hot encode integer class labels.

    Due: Week 10
    Reference: Raschka Ch. 11, p. 347.

    y : ndarray of ints from 0 to num_labels - 1, shape (n_examples,)
    num_labels : int
    Returns ndarray, shape (n_examples, num_labels).
    """
    raise NotImplementedError("int_to_onehot is due in Week 10. Until then this error is expected.")


class NeuralNetMLP:
    """A multilayer perceptron with one hidden layer, trained by
    backpropagation. The Week 10 lab gives the full instructions.

    Due: Week 10
    Reference: Raschka Ch. 11, pp. 348-350.

    This class follows Raschka's design, not scikit-learn's: the weights are
    created as soon as the network is created, and the separate function
    train_mlp (below) trains it. The same layout (weights created in
    __init__, a forward method) is how PyTorch networks are written in
    Week 11. Because it has no fit/predict, it does NOT work with
    scikit-learn tools such as cross_val_score or GridSearchCV. If you want
    that, see the optional wrapper NeuralNetMLPClassifier at the end of
    this file.

    Parameters
    ----------
    num_features : int
    num_hidden : int
    num_classes : int
    random_state : int
        Seed for the random initial weights (Raschka calls it random_seed).

    Attributes (created by __init__)
    --------------------------------
    weight_h : ndarray, shape (num_hidden, num_features)
    bias_h : ndarray, shape (num_hidden,)
    weight_out : ndarray, shape (num_classes, num_hidden)
    bias_out : ndarray, shape (num_classes,)
    """

    def __init__(self, num_features, num_hidden, num_classes, random_state=123):
        """Store the sizes and create the weights and biases.

        Due: Week 10
        """
        raise NotImplementedError("NeuralNetMLP.__init__ is due in Week 10. Until then this error is expected.")

    def forward(self, x):
        """Forward pass.

        Due: Week 10

        x : ndarray, shape (n_examples, num_features)
        Returns (a_h, a_out): hidden activations, shape (n_examples, num_hidden),
        and output activations, shape (n_examples, num_classes).
        """
        raise NotImplementedError("NeuralNetMLP.forward is due in Week 10. Until then this error is expected.")

    def backward(self, x, a_h, a_out, y):
        """Backward pass: gradients of the loss for every weight and bias.

        Due: Week 10

        x : ndarray, shape (n_examples, num_features)
        a_h, a_out : the two arrays returned by forward
        y : ndarray of integer class labels, shape (n_examples,)
        Returns (d_loss__dw_out, d_loss__db_out, d_loss__d_w_h, d_loss__d_b_h),
        with the same shapes as weight_out, bias_out, weight_h and bias_h.
        """
        raise NotImplementedError("NeuralNetMLP.backward is due in Week 10. Until then this error is expected.")


def train_mlp(model, X_train, y_train, X_valid, y_valid, num_epochs,
              learning_rate=0.1, minibatch_size=100):
    """Train a NeuralNetMLP by mini-batch gradient descent.

    Due: Week 10
    Reference: Raschka Ch. 11, p. 354 (Raschka calls it train).

    model : NeuralNetMLP
    X_train, X_valid : ndarray, shape (n_examples, num_features)
    y_train, y_valid : ndarray of integer class labels, shape (n_examples,)
    Returns (epoch_loss, epoch_train_acc, epoch_valid_acc): three lists of
    length num_epochs.
    """
    raise NotImplementedError("train_mlp is due in Week 10. Until then this error is expected.")


# ---------------------------------------------------------------------------
# Week 10, optional: NeuralNetMLP wrapped for scikit-learn tools
# ---------------------------------------------------------------------------
class NeuralNetMLPClassifier(ClassifierMixin, BaseEstimator):
    """OPTIONAL. Wraps your NeuralNetMLP and train_mlp in the scikit-learn
    style of Weeks 2-6 (fit and predict), so the network works with
    Pipeline, cross_val_score and GridSearchCV. It reuses your network:
    you do not write a second one.

    Due: Week 10 (optional)

    Parameters
    ----------
    num_hidden : int
    num_epochs : int
    learning_rate : float
    minibatch_size : int
    random_state : int

    Attributes (created by fit)
    ---------------------------
    model_ : NeuralNetMLP
        The trained network.
    classes_ : ndarray, shape (num_classes,)
        The class labels seen in fit, as scikit-learn expects of a classifier.
    losses_ : list of float, length num_epochs
    """

    def __init__(self, num_hidden=50, num_epochs=50, learning_rate=0.1,
                 minibatch_size=100, random_state=123):
        self.num_hidden = num_hidden
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.minibatch_size = minibatch_size
        self.random_state = random_state

    def fit(self, X, y):
        """Create a NeuralNetMLP sized to the data, train it with train_mlp,
        and store it as model_.

        Due: Week 10 (optional)

        X : ndarray, shape (n_examples, n_features)
        y : ndarray of integer class labels, shape (n_examples,)
        Returns self.
        """
        raise NotImplementedError("NeuralNetMLPClassifier.fit is optional, from Week 10. Until then this error is expected.")

    def predict(self, X):
        """Predicted class labels: the class with the largest output activation.

        Due: Week 10 (optional)

        X : ndarray, shape (n_examples, n_features)
        Returns ndarray of class labels, shape (n_examples,).
        """
        raise NotImplementedError("NeuralNetMLPClassifier.predict is optional, from Week 10. Until then this error is expected.")
