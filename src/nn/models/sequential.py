"""Sequential neural network model."""

from dataclasses import dataclass, field
from typing import List

from src.core.backend import NumpyBackend
from src.core.types import Array
from src.nn.activations import Softmax


@dataclass
class Sequential:
    """Sequential neural network model.
    
    A linear stack of layers that are executed in order.
    
    Attributes:
        layers: List of layers
    """
    layers: List = field(default_factory=list)
    
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)

    def forward(self, X: Array, training: bool = False, *, logits: bool = False) -> Array:
        """Forward pass through all layers.
        
        Args:
            X: Input data
            training: Whether in training mode (affects dropout, etc.)
            
        Returns:
            Output predictions
        """
        A = X
        for layer in self._output_layers(logits):
            if hasattr(layer, 'forward'):
                # Pass training flag if layer supports it
                if 'training' in layer.forward.__code__.co_varnames:
                    A = layer.forward(A, training=training)
                else:
                    A = layer.forward(A)
        return A
    
    def _output_layers(self, logits: bool) -> list:
        if logits and self.layers and isinstance(self.layers[-1], Softmax):
            return self.layers[:-1]
        return self.layers

    def predict_logits(self, X: Array) -> Array:
        return self.forward(X, logits=True)

    def backward(self, dA: Array, *, logits: bool = False) -> Array:
        """Backward pass through all layers.
        
        Args:
            dA: Gradient from loss function
            
        Returns:
            Gradient with respect to input
        """
        for layer in reversed(self._output_layers(logits)):
            if hasattr(layer, 'backward'):
                dA = layer.backward(dA)
        return dA
    
    def predict_proba(self, X: Array) -> Array:
        """Get probability predictions (inference mode).
        
        Args:
            X: Input data
            
        Returns:
            Probability predictions
        """
        return self.forward(X, training=False)
    
    def predict(self, X: Array) -> Array:
        """Get class predictions.
        
        Args:
            X: Input data
            
        Returns:
            Class predictions (argmax of probabilities)
        """
        return self.backend.argmax(self.predict_proba(X), axis=1)
    
    def apply_gradients(self, optimizer) -> None:
        """Apply gradients to all layers.
        
        Args:
            optimizer: Optimizer to use
        """
        for layer in self.layers:
            if hasattr(layer, 'apply_gradients'):
                layer.apply_gradients(optimizer)
