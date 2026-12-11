from .module import *
import flame.distributed as dist
import os
import flame

class DistributedDataParallel(Module):
    def __init__(self, module):
        super().__init__()

        self.module = module

        self.broadcast_parameters()
        self.register_grads_hooks()

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def broadcast_parameters(self):
        for _, _, parameter in self.parameters():
            dist.broadcast_tensor(parameter)

    @staticmethod
    def allreduce_grads_hook(grad):
        avg_grad = grad
        if isinstance(grad, flame.Tensor):
            dist.allreduce_sum_tensor(grad)
            avg_grad = grad / dist.get_world_size()
        return avg_grad

    def register_grads_hooks(self):
        for _, _, parameter in self.parameters():
            parameter.register_hook(self.allreduce_grads_hook)
