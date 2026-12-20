import numpy as np

from src.nn.losses import MulticlassFocalLoss


def test_multiclass_focal_loss_reduces_the_weight_of_easy_examples():
    loss = MulticlassFocalLoss(gamma=2.0, alpha=0.25)
    y_true = np.array([[1.0, 0.0], [1.0, 0.0]])
    y_pred = np.array([[0.99, 0.01], [0.6, 0.4]])

    value = loss.forward(y_true, y_pred)

    expected = np.mean(
        [
            -0.25 * (1.0 - 0.99) ** 2 * np.log(0.99),
            -0.25 * (1.0 - 0.6) ** 2 * np.log(0.6),
        ]
    )
    assert np.isclose(value, expected)


def test_multiclass_focal_loss_backward_matches_finite_difference():
    loss = MulticlassFocalLoss(gamma=2.0, alpha=0.25)
    y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_pred = np.array([[0.7, 0.3], [0.4, 0.6]])
    loss.forward(y_true, y_pred)
    gradient = loss.backward()

    epsilon = 1e-6
    numerical = np.zeros_like(y_pred)
    for row in range(y_pred.shape[0]):
        for column in range(y_pred.shape[1]):
            plus = y_pred.copy()
            minus = y_pred.copy()
            plus[row, column] += epsilon
            minus[row, column] -= epsilon
            numerical[row, column] = (
                loss.forward(y_true, plus) - loss.forward(y_true, minus)
            ) / (2 * epsilon)

    np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-6)


def test_logits_focal_matches_cross_entropy_when_gamma_is_zero():
    from src.nn.losses import MulticlassCrossEntropy

    targets = np.array([[1.0, 0.0], [0.25, 0.75]])
    logits = np.array([[-1000.0, 0.0], [4.0, 1.0]])
    focal = MulticlassFocalLoss(gamma=0.0, alpha=1.0, from_logits=True)
    cross_entropy = MulticlassCrossEntropy(from_logits=True)

    np.testing.assert_allclose(focal.forward(targets, logits), cross_entropy.forward(targets, logits))
    np.testing.assert_allclose(focal.backward(), cross_entropy.backward())


def test_weighted_logits_focal_gradient_matches_finite_differences():
    loss = MulticlassFocalLoss(
        gamma=2.0, alpha=1.0, from_logits=True, class_weights=(0.4, 3.0)
    )
    targets = np.eye(2)
    logits = np.array([[0.0, 1000.0], [0.3, -0.2]])
    loss.forward(targets, logits)
    analytical = loss.backward()
    numerical = np.empty_like(logits)
    for index in np.ndindex(logits.shape):
        step = np.zeros_like(logits)
        step[index] = 1e-5
        numerical[index] = (
            loss.forward(targets, logits + step) - loss.forward(targets, logits - step)
        ) / (2e-5)
    np.testing.assert_allclose(analytical, numerical, atol=1e-8)
    np.testing.assert_allclose(analytical[0], [-0.2, 0.2])
