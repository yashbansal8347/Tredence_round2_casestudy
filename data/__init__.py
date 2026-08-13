"""Dataset loading.

scikit-learn appears here and *only* here, purely as a download client for a
standard public dataset.  No sklearn model, transform, metric, optimizer or
gradient is used anywhere in this repository.
"""

from .datasets import Batcher, Dataset, load_fashion_mnist, load_spirals

__all__ = ["Dataset", "Batcher", "load_fashion_mnist", "load_spirals"]
