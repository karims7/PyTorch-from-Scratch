# Mini PyTorch From Scratch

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
