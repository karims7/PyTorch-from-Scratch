# PyFlame (mini PyTorch From Scratch)

## Overview

This project is a recreation of PyTorch built from scratch using:

- C / C++
- CUDA
- Python (ctypes binding)

I want to understand how deep learning frameworks actually work internally.

---

## What I Am Building

A mini deep learning framework that includes:

- Custom **Tensor system**
- Manual **memory layout using stride math**
- C-based **Tensor structs**
- Python ↔ C integration using **ctypes**
- Custom **CUDA kernels for GPU acceleration**
- A full **automatic differentiation (backpropagation) engine**
- Neural network **Module system**
- Trainable **Parameter class**
- Basic **optimizer system (SGD)**
- Single and multi-GPU training support

---

## Core Concepts I Want to Understand

This project exists to deeply understand:

- Why reshape is fast (stride-based memory views)
- How backward actually propagates gradients (chain rule + computation graph)
- Why GPU operations are fast (parallel execution model)
- How optimizers update parameters mathematically
- How tensors are stored internally in memory
- How frameworks move data between CPU and GPU
- How neural networks are built from basic tensor operations

---

## Architecture Overview

Python  
→ User-facing API  
→ Model building  
→ Training loop

C / C++  
→ Tensor struct  
→ Memory management  
→ CPU math operations

CUDA  
→ Parallel GPU kernels  
→ Device memory management

Autograd Engine  
→ Tracks operations  
→ Stores gradient functions  
→ Recursively applies chain rule

Optimizer  
→ Uses gradients  
→ Updates parameters

---

This project emphasizes:

- Understanding over convenience
- Low-level implementation details
- Systems + machine learning internals
- Building intuition for deep learning frameworks

---

## Final Goal

By the end of this project, I will explore:

- How tensors are stored in memory
- How reshape and transpose work without copying data
- How automatic differentiation works internally
- How GPU kernels accelerate computation
- How a full training pipeline is constructed from scratch

---

## Examples

### 1 - Tensor operations

```python
import flame

x1 = flame.Tensor([[1, 2],
                   [3, 4]], requires_grad=True).to("cuda")

x2 = flame.Tensor([[4, 3],
                   [2, 1]], requires_grad=True).to("cuda")

x3 = x1 @ x2
result = x3.sum()
result.backward()

print(x1.grad)
```

### 2 - Create a model

```python
import flame
import flame.nn as nn
import flame.optim as optim

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.fc1 = nn.Linear(1, 10)
        self.sigmoid = nn.Sigmoid()
        self.fc2 = nn.Linear(10, 1)

    def forward(self, x):
        out = self.fc1(x)
        out = self.sigmoid(out)
        out = self.fc2(out)

        return out
```

### 3 - Single GPU training

```python
import flame
import flame.nn as nn
import flame.optim as optim
from flame.utils.data.dataloader import DataLoader
from flame.flamevision import transforms as T
import random
random.seed(1)

BATCH_SIZE = 32
device = "cuda"
epochs = 10

transform = T.Compose(
    [
        T.ToTensor(),
        T.Reshape([-1, 784, 1])
    ]
)

target_transform = T.Compose(
    [
        T.ToTensor()
    ]
)

train_data, test_data = flame.flamevision.datasets.MNIST.splits(transform=transform, target_transform=target_transform)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE)

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.fc1 = nn.Linear(784, 30)
        self.sigmoid1 = nn.Sigmoid()
        self.fc2 = nn.Linear(30, 10)
        self.sigmoid2 = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.sigmoid1(out)
        out = self.fc2(out)
        out = self.sigmoid2(out)

        return out

model = MyModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)
loss_list = []

for epoch in range(epochs):
    for idx, batch in enumerate(train_loader):

        inputs, target = batch

        inputs = inputs.to(device)
        target = target.to(device)

        outputs = model(inputs)

        loss = criterion(outputs, target)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss[0]:.4f}')
    loss_list.append(loss[0])
```

### 4 - Multi-GPU training

```python
import os
import flame
import flame.distributed as dist
import flame.nn as nn
import flame.optim as optim
from flame.nn.parallel import DistributedDataParallel
from flame.utils.data.distributed import DistributedSampler
from flame.flamevision import transforms as T
import random
random.seed(1)

local_rank = int(os.getenv('OMPI_COMM_WORLD_LOCAL_RANK', -1))
rank = int(os.getenv('OMPI_COMM_WORLD_RANK', -1))
world_size = int(os.getenv('OMPI_COMM_WORLD_SIZE', -1))

dist.init_process_group(
    rank,
    world_size
)

BATCH_SIZE = 32
device = local_rank
epochs = 10

transform = T.Compose(
    [
        T.ToTensor(),
        T.Reshape([-1, 784, 1])
    ]
)

target_transform = T.Compose(
    [
        T.ToTensor()
    ]
)

train_data, test_data = flame.flamevision.datasets.MNIST.splits(transform=transform, target_transform=target_transform)
distributed_sampler = DistributedSampler(dataset=train_data, num_replicas=world_size, rank=rank)
train_loader = flame.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, sampler=distributed_sampler)

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.fc1 = nn.Linear(784, 30)
        self.sigmoid1 = nn.Sigmoid()
        self.fc2 = nn.Linear(30, 10)
        self.sigmoid2 = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.sigmoid1(out)
        out = self.fc2(out)
        out = self.sigmoid2(out)

        return out

model = MyModel().to(device)
model = DistributedDataParallel(model)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)
loss_list = []

print(f"Starting training on Rank {rank}/{world_size}\n\n")

for epoch in range(epochs):
    for idx, batch in enumerate(train_loader):

        inputs, target = batch

        inputs = inputs.to(device)
        target = target.to(device)

        outputs = model(inputs)

        loss = criterion(outputs, target)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    if rank == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss[0]:.4f}')
        loss_list.append(loss[0])
```
