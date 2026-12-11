from flame.tensor import Tensor
from flame.utils import functions
import random

class Parameter(Tensor):
    def __init__(self, shape=None, data=None):
        if data is None:
            data = functions.generate_random_list(shape=shape)
        super().__init__(data, requires_grad=True)
