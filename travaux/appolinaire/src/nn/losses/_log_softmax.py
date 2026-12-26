from src.core.backend import NumpyBackend
from src.core.types import Array


def log_softmax(logits: Array, backend: NumpyBackend) -> Array:
    """Compute log probabilities without exponentiating large logits."""
    xp = backend.xp
    logits = backend.asarray(logits)
    shifted = logits - xp.max(logits, axis=1, keepdims=True)
    # Exclude one maximum and put its exp(0) back with log1p. Small
    # probabilities of the other classes can then influence the result.
    other_exp = xp.exp(shifted)
    other_exp[xp.arange(len(logits)), xp.argmax(logits, axis=1)] = 0
    return shifted - xp.log1p(xp.sum(other_exp, axis=1, keepdims=True))


def log_softmax_backward(gradient: Array, log_probabilities: Array, backend: NumpyBackend) -> Array:
    """Propagate derivatives with respect to log probabilities to the logits."""
    xp = backend.xp
    probabilities = xp.exp(log_probabilities)
    remaining_mass = -xp.expm1(log_probabilities)
    other_gradient = xp.sum(gradient, axis=1, keepdims=True) - gradient
    return remaining_mass * gradient - probabilities * other_gradient
