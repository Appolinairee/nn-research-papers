"""Model architectures for different ML approaches."""

from .cnn import create_cnn_1d, create_cnn_nsl_kdd
from .dnn import create_dnn_binary, create_dnn_nsl_kdd

__all__ = ["create_cnn_1d", "create_cnn_nsl_kdd", "create_dnn_binary", "create_dnn_nsl_kdd"]
