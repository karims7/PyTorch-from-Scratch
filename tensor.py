import ctypes
import os


class CTensor(ctypes.Structure):
    _fields_ = [
        ('data', ctypes.POINTER(ctypes.c_float)),
        ('strides', ctypes.POINTER(ctypes.c_int)),
        ('shape', ctypes.POINTER(ctypes.c_int)),
        ('ndim', ctypes.c_int),
        ('size', ctypes.c_int),
        ('device', ctypes.c_char_p),
    ]


class Tensor:
    _C = ctypes.CDLL("COMPILED_LIB.so")

    def __init__(self, data, requires_grad=False, device="cpu"):

        self.data_ctype, self.shape_ctype, self.ndim_ctype, self.shape, self.ndim = self._parse_data(data)
        self.device = device
        self.requires_grad = requires_grad
        self.grad = None
        self.grad_fn = None

        Tensor._C.create_tensor.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_char_p
        ]
        Tensor._C.create_tensor.restype = ctypes.POINTER(CTensor)

        self.tensor = Tensor._C.create_tensor(
            self.data_ctype,
            self.shape_ctype,
            self.ndim_ctype,
            self.device.encode('utf-8')
        )

    def _parse_data(self, data):
        flat_data, shape = self.flatten(data)
        data_ctype = (ctypes.c_float * len(flat_data))(*flat_data)
        shape_ctype = (ctypes.c_int * len(shape))(*shape)
        ndim_ctype = ctypes.c_int(len(shape))
        return data_ctype, shape_ctype, ndim_ctype, shape, len(shape)

    def flatten(self, nested_list):
        """
        Convert a nested list tensor to a flat list with its shape.

        Example:
            nested_list: [[1, 2, 3], [-5, 2, 0]]
            returns:
                flat_data: [1, 2, 3, -5, 2, 0]
                shape: [2, 3]
        """
        def flatten_recursively(nested_list):
            flat_data = []
            shape = []
            if isinstance(nested_list, list):
                for sublist in nested_list:
                    inner_data, inner_shape = flatten_recursively(sublist)
                    flat_data.extend(inner_data)
                shape.append(len(nested_list))
                shape.extend(inner_shape)
            else:
                flat_data.append(nested_list)
            return flat_data, shape

        flat_data, shape = flatten_recursively(nested_list)
        return flat_data, shape

    # -----------------------------------------------
    # Indexing
    # -----------------------------------------------

    def __getitem__(self, indices):
        """
        Access tensor by index: tensor[i, j, k...]
        """
        if len(indices) != self.ndim:
            raise ValueError("Number of indices must match the number of dimensions")

        Tensor._C.get_item.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(ctypes.c_int)]
        Tensor._C.get_item.restype = ctypes.c_float

        indices = (ctypes.c_int * len(indices))(*indices)
        value = Tensor._C.get_item(self.tensor, indices)

        return value

    # -----------------------------------------------
    # Device
    # -----------------------------------------------

    def to(self, device):
        self.device = device

        Tensor._C.to_device.argtypes = [ctypes.POINTER(CTensor), ctypes.c_char_p]
        Tensor._C.to_device.restype = None
        Tensor._C.to_device(self.tensor, device.encode('utf-8'))

        return self

    # -----------------------------------------------
    # Shape operations
    # -----------------------------------------------

    def reshape(self, new_shape):
        """
        Reshape tensor.
        result = tensor.reshape([1, 2])
        """
        new_shape_ctype = (ctypes.c_int * len(new_shape))(*new_shape)
        new_ndim_ctype = ctypes.c_int(len(new_shape))

        Tensor._C.reshape_tensor.argtypes = [
            ctypes.POINTER(CTensor),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int
        ]
        Tensor._C.reshape_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.reshape_tensor(self.tensor, new_shape_ctype, new_ndim_ctype)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = new_shape.copy()
        result_data.ndim = len(new_shape)
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad
        result_data.grad = None
        result_data.grad_fn = None

        return result_data

    @property
    def T(self):
        """
        Transpose tensor.
        """
        Tensor._C.transpose_tensor.argtypes = [ctypes.POINTER(CTensor)]
        Tensor._C.transpose_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.transpose_tensor(self.tensor)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = self.shape[::-1]
        result_data.ndim = self.ndim
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad
        result_data.grad = None
        result_data.grad_fn = None

        return result_data

    @property
    def numel(self):
        return self.tensor.contents.size

    def ones_like(self):
        ones = Tensor([[1.0] * self.shape[-1]] * (self.numel // self.shape[-1]))
        return ones

    def zeros_like(self):
        zeros = Tensor([[0.0] * self.shape[-1]] * (self.numel // self.shape[-1]))
        return zeros

    # -----------------------------------------------
    # Tensor operations
    # -----------------------------------------------

    def __add__(self, other):
        """
        Add tensors: result = tensor1 + tensor2
        """
        if self.shape != other.shape:
            raise ValueError("Tensors must have the same shape for addition")

        Tensor._C.add_tensor.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
        Tensor._C.add_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.add_tensor(self.tensor, other.tensor)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = self.shape.copy()
        result_data.ndim = self.ndim
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad or other.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import AddBackward
            result_data.grad_fn = AddBackward(self, other)
        else:
            result_data.grad_fn = None

        return result_data

    def __sub__(self, other):
        """
        Subtract tensors: result = tensor1 - tensor2
        """
        if self.shape != other.shape:
            raise ValueError("Tensors must have the same shape for subtraction")

        Tensor._C.sub_tensor.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
        Tensor._C.sub_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.sub_tensor(self.tensor, other.tensor)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = self.shape.copy()
        result_data.ndim = self.ndim
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad or other.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import SubBackward
            result_data.grad_fn = SubBackward(self, other)
        else:
            result_data.grad_fn = None

        return result_data

    def __mul__(self, other):
        """
        Element-wise multiply tensors: result = tensor1 * tensor2
        """
        if isinstance(other, (int, float)):
            other = Tensor([[other]])

        Tensor._C.elementwise_mul_tensor.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
        Tensor._C.elementwise_mul_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.elementwise_mul_tensor(self.tensor, other.tensor)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = self.shape.copy()
        result_data.ndim = self.ndim
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad or other.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import ElementwiseMulBackward
            result_data.grad_fn = ElementwiseMulBackward(self, other)
        else:
            result_data.grad_fn = None

        return result_data

    def __rmul__(self, other):
        return self.__mul__(other)

    def __matmul__(self, other):
        """
        Matrix multiply tensors: result = tensor1 @ tensor2
        """
        Tensor._C.matmul_tensor.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
        Tensor._C.matmul_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.matmul_tensor(self.tensor, other.tensor)

        result_shape = [self.shape[0], other.shape[1]]

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = result_shape
        result_data.ndim = 2
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad or other.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import MatMulBackward
            result_data.grad_fn = MatMulBackward(self, other)
        else:
            result_data.grad_fn = None

        return result_data

    def __pow__(self, power):
        """
        Power: result = tensor ** power
        """
        Tensor._C.pow_tensor.argtypes = [ctypes.POINTER(CTensor), ctypes.c_float]
        Tensor._C.pow_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.pow_tensor(self.tensor, ctypes.c_float(power))

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = self.shape.copy()
        result_data.ndim = self.ndim
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import PowBackward
            result_data.grad_fn = PowBackward(self, power)
        else:
            result_data.grad_fn = None

        return result_data

    def __truediv__(self, other):
        """
        Division: result = tensor1 / tensor2
        """
        if isinstance(other, (int, float)):
            other = Tensor([[other]])

        Tensor._C.div_tensor.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
        Tensor._C.div_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.div_tensor(self.tensor, other.tensor)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = self.shape.copy()
        result_data.ndim = self.ndim
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad or other.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import TrueDivBackward
            result_data.grad_fn = TrueDivBackward(self, other)
        else:
            result_data.grad_fn = None

        return result_data

    def __neg__(self):
        return self * Tensor([[-1.0]])

    def log(self):
        Tensor._C.log_tensor.argtypes = [ctypes.POINTER(CTensor)]
        Tensor._C.log_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.log_tensor(self.tensor)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = self.shape.copy()
        result_data.ndim = self.ndim
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import LogBackward
            result_data.grad_fn = LogBackward(self)
        else:
            result_data.grad_fn = None

        return result_data

    def sin(self):
        Tensor._C.sin_tensor.argtypes = [ctypes.POINTER(CTensor)]
        Tensor._C.sin_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.sin_tensor(self.tensor)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = self.shape.copy()
        result_data.ndim = self.ndim
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import SinBackward
            result_data.grad_fn = SinBackward(self)
        else:
            result_data.grad_fn = None

        return result_data

    def cos(self):
        Tensor._C.cos_tensor.argtypes = [ctypes.POINTER(CTensor)]
        Tensor._C.cos_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.cos_tensor(self.tensor)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = self.shape.copy()
        result_data.ndim = self.ndim
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import CosBackward
            result_data.grad_fn = CosBackward(self)
        else:
            result_data.grad_fn = None

        return result_data

    def sum(self):
        Tensor._C.sum_tensor.argtypes = [ctypes.POINTER(CTensor)]
        Tensor._C.sum_tensor.restype = ctypes.POINTER(CTensor)
        result_tensor_ptr = Tensor._C.sum_tensor(self.tensor)

        result_data = Tensor.__new__(Tensor)
        result_data.tensor = result_tensor_ptr
        result_data.shape = [1]
        result_data.ndim = 1
        result_data.device = self.device
        result_data.requires_grad = self.requires_grad
        result_data.grad = None

        if result_data.requires_grad:
            from autograd.functions import SumBackward
            result_data.grad_fn = SumBackward(self)
        else:
            result_data.grad_fn = None

        return result_data

    # -----------------------------------------------
    # Autograd
    # -----------------------------------------------

    def backward(self, gradient=None):
        if not self.requires_grad:
            return

        if gradient is None:
            if self.shape == [1]:
                gradient = Tensor([1])
            else:
                raise RuntimeError("Gradient argument must be specified for non-scalar tensors.")

        if self.grad is None:
            self.grad = gradient
        else:
            self.grad += gradient

        if self.grad_fn is not None:
            grads = self.grad_fn.backward(gradient)
            for tensor, grad in zip(self.grad_fn.input, grads):
                if isinstance(tensor, Tensor):
                    tensor.backward(grad)

    def zero_grad(self):
        self.grad = None

    def detach(self):
        self.grad = None
        self.grad_fn = None

    # -----------------------------------------------
    # Display
    # -----------------------------------------------

    def __repr__(self):
        return f"Tensor(shape={self.shape}, device={self.device})"

    def __str__(self):
        return self.__repr__()