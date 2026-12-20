import numpy as np

from src.models.cnn import create_cnn_1d, create_cnn_nsl_kdd
from src.nn.losses import MulticlassCrossEntropy
from src.nn.optim import Adam
from src.nn.training import train_multiclass_classifier


def test_cnn_nsl_kdd_output_shape():
    model = create_cnn_nsl_kdd(input_dim=125, num_classes=5, seed=0)
    X = np.random.default_rng(0).normal(size=(4, 125)).astype(np.float32)
    proba = model.predict_proba(X)
    assert proba.shape == (4, 5)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_cnn_nsl_kdd_binary_output_shape():
    model = create_cnn_nsl_kdd(input_dim=125, num_classes=5, binary=True, seed=0)
    X = np.random.default_rng(0).normal(size=(4, 125)).astype(np.float32)
    proba = model.predict_proba(X)
    assert proba.shape == (4, 1)
    assert np.all((proba >= 0) & (proba <= 1))


def test_cnn_trains_and_loss_decreases():
    rng = np.random.default_rng(0)
    n, d, k = 600, 40, 3
    X = rng.normal(size=(n, d)).astype(np.float32)
    # learnable signal: class = argmax of 3 random projections
    W_true = rng.normal(size=(d, k)).astype(np.float32)
    y_idx = (X @ W_true).argmax(axis=1)
    y = np.eye(k, dtype=np.float32)[y_idx]
    Xtr, ytr = X[:400], y[:400]
    Xv, yv = X[400:], y[400:]

    model = create_cnn_1d(d, k, conv_specs=((3, 8), (3, 8), (3, 8)),
                          pool_sizes=(2, 2), dense_dim=16, dropout_rate=0.0, seed=0)
    loss = MulticlassCrossEntropy(from_logits=True)
    history = train_multiclass_classifier(
        model, loss, Adam(lr=1e-3), Xtr, ytr, Xv, yv,
        epochs=15, batch_size=64, early_stopping=None,
        eval_batch_size=128, selection_metric="val_loss", seed=0, verbose=False,
    )
    losses = [m.loss for m in history.epochs]
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]} -> {losses[-1]}"
