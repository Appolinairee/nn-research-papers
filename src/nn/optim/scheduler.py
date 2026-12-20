"""Learning rate schedulers."""

from dataclasses import dataclass


@dataclass
class ReduceLROnPlateau:
    """Reduce learning rate when a metric has stopped improving.
    
    Attributes:
        factor: Factor by which the learning rate will be reduced (new_lr = lr * factor)
        patience: Number of epochs with no improvement after which learning rate will be reduced
        min_lr: Lower bound on the learning rate
        verbose: If True, prints a message when learning rate is reduced
        best_loss: Best loss value seen so far
        counter: Number of epochs since last improvement
    """
    factor: float = 0.5
    patience: int = 10
    min_lr: float = 1e-6
    verbose: bool = True
    best_loss: float | None = None
    counter: int = 0
    
    def __post_init__(self) -> None:
        if not 0 < self.factor < 1 or self.patience < 1 or self.min_lr < 0:
            raise ValueError("expected 0 < factor < 1, positive patience and non-negative min_lr")

    def step(self, current_loss: float, optimizer) -> None:
        """Update learning rate based on current loss.
        
        Args:
            current_loss: Current validation loss
            optimizer: Optimizer whose learning rate will be adjusted
        """
        if self.best_loss is None or current_loss < self.best_loss:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1
            
            if self.counter >= self.patience:
                old_lr = optimizer.lr
                new_lr = max(old_lr * self.factor, self.min_lr)
                
                if new_lr < old_lr:
                    optimizer.lr = new_lr
                    if self.verbose:
                        print(f"ReduceLROnPlateau: reducing learning rate to {new_lr:.6f}")
                
                self.counter = 0
