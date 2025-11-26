# Type stubs for tensorflow and keras
# Esto ayuda a Pylance a resolver los imports de TensorFlow/Keras

from typing import Any, Optional, List, Tuple, Union
import numpy as np

class Model:
    def fit(self, *args: Any, **kwargs: Any) -> Any: ...
    def predict(self, *args: Any, **kwargs: Any) -> np.ndarray: ...
    def compile(self, *args: Any, **kwargs: Any) -> None: ...
    def summary(self, *args: Any, **kwargs: Any) -> None: ...
    def save(self, *args: Any, **kwargs: Any) -> None: ...

class Sequential(Model):
    def __init__(self, layers: Optional[List[Any]] = None) -> None: ...

class Layer:
    pass

class Dense(Layer):
    def __init__(self, units: int, activation: Optional[str] = None, input_shape: Optional[Tuple[int, ...]] = None, name: Optional[str] = None) -> None: ...

class Dropout(Layer):
    def __init__(self, rate: float, name: Optional[str] = None) -> None: ...

class EarlyStopping:
    def __init__(self, monitor: str = "val_loss", patience: int = 10, restore_best_weights: bool = True, verbose: int = 1) -> None: ...

# Keras module
class keras:
    models: Any
    layers: Any
    callbacks: Any

# TensorFlow module
class tensorflow:
    keras: Any
    def random_set_seed(self, seed: int) -> None: ...
