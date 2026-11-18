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
    
    def best_epoch(self, metric: str = "val_loss") -> EpochMetrics | None:
        """Find the epoch with the best value for a given metric.
        
        Args:
            metric: Metric name ("val_loss", "val_accuracy", "loss", "accuracy")
            
        Returns:
            Epoch with best metric value, or None if no valid values
        """
        valid_epochs = [e for e in self.epochs if getattr(e, metric, None) is not None]
        
        if not valid_epochs:
            return None
        
        # For loss metrics, lower is better; for accuracy, higher is better
        reverse = "accuracy" in metric
        return max(valid_epochs, key=lambda e: getattr(e, metric), reverse=reverse) if reverse else min(valid_epochs, key=lambda e: getattr(e, metric))
