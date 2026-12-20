"""L2 regularization for dense weights."""

from src.nn.layers import Dense


class L2Regularization:
    def __init__(self, lambda_: float = 0.01, *, strength: float | None = None):
        self.lambda_ = lambda_ if strength is None else strength

    def penalty(self, model) -> float:
        return 0.5 * self.lambda_ * sum(
            layer.backend.scalar(layer.backend.sum(layer.W ** 2))
            for layer in model.layers
            if isinstance(layer, Dense)
        )

    def add_to_gradients(self, model) -> None:
        for layer in model.layers:
            if isinstance(layer, Dense):
                layer.dW += self.lambda_ * layer.W

    def apply(self, model, optimizer) -> None:
        self.add_to_gradients(model)
        model.apply_gradients(optimizer)
