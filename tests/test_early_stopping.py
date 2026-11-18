import numpy as np

from src.nn.activations import Softmax
from src.nn.layers import Dense
from src.nn.losses import MulticlassCrossEntropy
from src.nn.models import Sequential
from src.nn.optim import SGD
from src.nn.training.sequential import train_multiclass_classifier


def test_training_stops_after_validation_patience():
    X = np.eye(2)
    y = np.eye(2)
    model = Sequential([Dense(2, 2, seed=0), Softmax()])

    history = train_multiclass_classifier(
        model=model,
        X=X,
        y=y,
        loss=MulticlassCrossEntropy(),
        optimizer=SGD(lr=0.0),
        epochs=10,
        batch_size=2,
        validation_data=(X, y),
        early_stopping_patience=2,
    )

    assert len(history) == 3
