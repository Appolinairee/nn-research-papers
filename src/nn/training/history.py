"""Training history tracking."""

from dataclasses import dataclass
from typing import List


@dataclass
class EpochMetrics:
    """Metrics for a single training epoch.
    
    Attributes:
        epoch: Epoch number
        loss: Training loss
        accuracy: Training accuracy
        val_loss: Validation loss (if available)
        val_accuracy: Validation accuracy (if available)
    """
    epoch: int
    loss: float
    accuracy: float
    val_loss: float | None = None
    val_accuracy: float | None = None
    val_macro_f1: float | None = None

    @property
    def validation_loss(self) -> float | None:
        return self.val_loss

    @property
    def validation_accuracy(self) -> float | None:
        return self.val_accuracy


@dataclass
class TrainingHistory:
    """Training history container.
    
    Attributes:
        epochs: List of epoch metrics
    """
    epochs: List[EpochMetrics]
    
    def __len__(self) -> int:
        return len(self.epochs)
    
    def __getitem__(self, idx: int) -> EpochMetrics:
        return self.epochs[idx]
    
    selection_metric: str = "val_loss"

    def best_epoch(self, metric: str | None = None) -> EpochMetrics | None:
        """Find the epoch with the best value for a given metric.
        
        Args:
            metric: Metric name. Defaults to the configured selection metric.
            
        Returns:
            Epoch with best metric value, or None if no valid values
        """
        metric = self.selection_metric if metric is None else metric
        valid_epochs = [e for e in self.epochs if getattr(e, metric, None) is not None]
        
        if not valid_epochs:
            return None
        
        select = min if metric.endswith("loss") else max
        return select(valid_epochs, key=lambda epoch: getattr(epoch, metric))
