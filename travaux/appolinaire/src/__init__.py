"""Neural Network Research Papers - Implementation Repository."""

# Top-level API for the nn-research-papers project

# Neural network components (DNN/CNN)
from src.nn.layers import Dense, SingleNeuron
from src.nn.activations import ReLU, Sigmoid, Softmax, Dropout, sigmoid, softmax
from src.nn.losses import MulticlassCrossEntropy, MulticlassFocalLoss, BinaryCrossEntropy
from src.nn.optim import SGD, Adam, ReduceLROnPlateau
from src.nn.models import Sequential
from src.nn.training import train_multiclass_classifier, TrainingHistory
from src.nn import regularization

# Data loading
from src.data.nsl_kdd import load_nsl_kdd, NSLKDD_CLASSES

# Evaluation
from src.evaluation import (
    classification_report,
    ClassificationReport,
    multiclass_accuracy,
)

# Experiments
from src.nn.experiments import NSLKDDModelConfig, run_nsl_kdd_comparison

__all__ = [
    # Layers
    "Dense",
    "SingleNeuron",
    # Activations
    "ReLU",
    "Sigmoid",
    "Softmax",
    "Dropout",
    "sigmoid",
    "softmax",
    # Losses
    "MulticlassCrossEntropy",
    "MulticlassFocalLoss",
    "BinaryCrossEntropy",
    # Optimizers
    "SGD",
    "Adam",
    "ReduceLROnPlateau",
    # Models
    "Sequential",
    # Training
    "train_multiclass_classifier",
    "TrainingHistory",
    "regularization",
    # Data
    "load_nsl_kdd",
    "NSLKDD_CLASSES",
    # Evaluation
    "classification_report",
    "ClassificationReport",
    "multiclass_accuracy",
    # Experiments
    "NSLKDDModelConfig",
    "run_nsl_kdd_comparison",
]
