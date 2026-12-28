import numpy as np

from src.nn.losses import BinaryAsymmetricLoss, BinaryCrossEntropy


def test_asl_with_zero_margin_and_gammas_matches_bce():
    y_true = np.array([[1.0], [0.0], [1.0], [0.0]])
    y_pred = np.array([[0.9], [0.2], [0.7], [0.4]])
    asl = BinaryAsymmetricLoss(gamma_pos=0.0, gamma_neg=0.0, margin=0.0)
    bce = BinaryCrossEntropy()
    np.testing.assert_allclose(asl.forward(y_true, y_pred), bce.forward(y_true, y_pred))
    asl.forward(y_true, y_pred)
    bce.forward(y_true, y_pred)
    np.testing.assert_allclose(asl.backward(), bce.backward(), rtol=1e-6, atol=1e-8)


def test_asl_margin_zeros_easy_negatives():
    # p = 0.03 < margin = 0.05 on a negative example -> zero loss
    loss = BinaryAsymmetricLoss(gamma_neg=4.0, margin=0.05)
    easy_neg = loss.forward(np.array([[0.0]]), np.array([[0.03]]))
    hard_neg = loss.forward(np.array([[0.0]]), np.array([[0.8]]))
    assert easy_neg == 0.0
    assert hard_neg > 0.0


def test_asl_positive_term_is_plain_ce_when_gamma_pos_zero():
    # positive example: -(1-p)^0 * log(p) = -log(p), independent of margin
    loss = BinaryAsymmetricLoss(gamma_pos=0.0, gamma_neg=4.0, margin=0.5)
    value = loss.forward(np.array([[1.0]]), np.array([[0.8]]))
    assert np.isclose(value, -np.log(0.8))


def test_asl_backward_matches_finite_difference():
    loss = BinaryAsymmetricLoss(gamma_pos=0.5, gamma_neg=4.0, margin=0.05)
    y_true = np.array([[1.0], [0.0], [0.0], [1.0]])
    y_pred = np.array([[0.8], [0.7], [0.02], [0.4]])
    loss.forward(y_true, y_pred)
    gradient = loss.backward()

    epsilon = 1e-6
    numerical = np.zeros_like(y_pred)
    for row in range(y_pred.shape[0]):
        plus = y_pred.copy()
        minus = y_pred.copy()
        plus[row, 0] += epsilon
        minus[row, 0] -= epsilon
        numerical[row, 0] = (
            loss.forward(y_true, plus) - loss.forward(y_true, minus)
        ) / (2 * epsilon)

    np.testing.assert_allclose(gradient, numerical, rtol=1e-4, atol=1e-6)
