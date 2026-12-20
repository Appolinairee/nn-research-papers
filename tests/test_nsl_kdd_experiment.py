from src.nn.activations import Dropout, ReLU, Softmax
from src.nn.experiments.nsl_kdd import (
    NSLKDDModelConfig,
    build_nsl_kdd_cross_entropy,
    build_nsl_kdd_loss,
    build_nsl_kdd_model,
)
from src.nn.losses import MulticlassCrossEntropy
from src.nn.layers import Dense
from src.nn.experiments.nsl_kdd import build_nsl_kdd_losses
from src.nn.losses import MulticlassFocalLoss
from src.nn.experiments.nsl_kdd import extract_penultimate_activation
from src.nn.layers import Dense
from src.nn.activations import ReLU, Softmax
from src.nn.models import Sequential
import numpy as np
import json
from pathlib import Path


def test_build_nsl_kdd_model_uses_article_architecture():
    model = build_nsl_kdd_model(NSLKDDModelConfig(), input_dim=41)
    dense_layers = [layer for layer in model.layers if isinstance(layer, Dense)]

    assert [
        dense_layers[0].input_dim,
        *(layer.output_dim for layer in dense_layers),
    ] == [41, 512, 256, 128, 5]
    assert sum(isinstance(layer, ReLU) for layer in model.layers) == 3
    assert sum(isinstance(layer, Dropout) for layer in model.layers) == 3
    assert isinstance(model.layers[-1], Softmax)


def test_build_nsl_kdd_loss_uses_unweighted_focal_defaults():
    loss = build_nsl_kdd_loss(NSLKDDModelConfig())

    assert loss.gamma == 2.0
    assert loss.alpha == 1.0
    assert loss.from_logits


def test_build_nsl_kdd_cross_entropy_returns_reference_loss():
    assert isinstance(build_nsl_kdd_cross_entropy(), MulticlassCrossEntropy)


def test_build_nsl_kdd_losses_returns_both_comparison_losses():
    losses = build_nsl_kdd_losses(NSLKDDModelConfig())

    assert tuple(losses) == ("cross_entropy", "focal_loss")
    assert isinstance(losses["cross_entropy"], MulticlassCrossEntropy)
    assert isinstance(losses["focal_loss"], MulticlassFocalLoss)


def test_extract_penultimate_activation_returns_output_before_last_dense():
    model = Sequential([
        Dense(input_dim=3, output_dim=4, seed=1),
        ReLU(),
        Dense(input_dim=4, output_dim=2, seed=2),
        Softmax(),
    ])
    X = np.asarray([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])

    activation = extract_penultimate_activation(model, X)

    assert activation.shape == (2, 4)
    assert np.isfinite(activation).all()


def test_colab_notebook_uses_available_public_comparison_api():
    notebook_path = Path("notebooks/nsl_kdd_focal_loss_mlp.ipynb")
    notebook = json.loads(notebook_path.read_text())

    sources = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    source_text = "\n".join(sources)

    assert "run_nsl_kdd_comparison" in source_text
    assert "extract_penultimate_activation" not in source_text
    for source in sources:
        compile(source, str(notebook_path), "exec")


def test_paired_training_restores_best_macro_f1_and_accepts_a_weighted_run():
    from src.data.nsl_kdd import NSLKDDData
    from src.evaluation.classification import classification_report
    from src.nn.experiments import run_nsl_kdd_comparison

    y = np.repeat(np.eye(5), 4, axis=0)
    X = y.copy()
    data = NSLKDDData(
        X, X, X, y, y, y, y.argmax(axis=1), y.argmax(axis=1), y.argmax(axis=1),
        tuple(f"feature_{i}" for i in range(X.shape[1])),
    )
    # Gamma zero gives identical paired trajectories even with dropout.
    config = NSLKDDModelConfig(
        architecture=[7], focal_gamma=0.0, dropout_rate=0.2, epochs=10,
        batch_size=4, learning_rate=0.04, early_stopping=3,
    )
    comparison = run_nsl_kdd_comparison(
        data=data, config=config, seed=42, focal_class_weights=(1.0, 1.0, 1.0, 1.0, 2.0),
        verbose=False,
    )
    assert set(comparison) == {
        "cross_entropy", "focal_loss", "weighted_cross_entropy", "weighted_focal_loss"
    }
    np.testing.assert_allclose(
        comparison["weighted_cross_entropy"].probabilities,
        comparison["weighted_focal_loss"].probabilities,
    )
    cross_entropy = comparison["cross_entropy"]
    focal_loss = comparison["focal_loss"]
    np.testing.assert_allclose(cross_entropy.probabilities, focal_loss.probabilities)
    for result in comparison.values():
        assert result.report.confusion_matrix.sum() == len(X)
        best_epoch = result.history.best_epoch()
        assert best_epoch.val_macro_f1 == max(epoch.val_macro_f1 for epoch in result.history)
        observed = classification_report(result.model, X, y, class_count=5).macro_f1
        assert observed == best_epoch.val_macro_f1
