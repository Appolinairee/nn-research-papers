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


def test_early_stopping_restores_parameters_from_before_validation_degraded():
    X = np.eye(2)
    y = np.eye(2)
    validation = X, y[:, ::-1]

    def fit(epochs):
        dense = Dense(2, 2, seed=0)
        dense.W[:] = 0
        model = Sequential([dense, Softmax()])
        history = train_multiclass_classifier(
            model, MulticlassCrossEntropy(from_logits=True), SGD(lr=0.5),
            X, y, epochs=epochs, batch_size=2, validation_data=validation,
            early_stopping=2, shuffle=False,
        )
        return dense, history

    expected, _ = fit(1)
    restored, history = fit(10)

    assert len(history) == 3
    assert history.best_epoch().epoch == 1
    assert history[-1].val_loss > history[0].val_loss
    np.testing.assert_allclose(restored.W, expected.W)
    np.testing.assert_allclose(restored.b, expected.b)
