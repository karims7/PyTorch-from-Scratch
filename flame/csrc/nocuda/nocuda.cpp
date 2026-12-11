#include <stdio.h>
#include <stdlib.h>
#include "cuda_runtime_api.h"
#include "../tensor.h"
#include "../cuda.h"

static void no_cuda() {
    fprintf(stderr, "flame was built without CUDA\n");
    exit(1);
}

int cudaMalloc(void** ptr, size_t size) { no_cuda(); return 1; }
int cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) { no_cuda(); return 1; }

void cpu_to_cuda(Tensor* tensor, int device_id) { no_cuda(); }
void cuda_to_cpu(Tensor* tensor) { no_cuda(); }
void free_cuda(float* data) { no_cuda(); }
void add_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data) { no_cuda(); }
void add_broadcasted_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data, int* broadcasted_shape, int broadcasted_size) { no_cuda(); }
void sub_broadcasted_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data, int* broadcasted_shape, int broadcasted_size) { no_cuda(); }
void sum_tensor_cuda(Tensor* tensor, float* result_data, int axis) { no_cuda(); }
void max_tensor_cuda(Tensor* tensor, float* result_data, int axis) { no_cuda(); }
void min_tensor_cuda(Tensor* tensor, float* result_data, int axis) { no_cuda(); }
void sub_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data) { no_cuda(); }
void elementwise_mul_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data) { no_cuda(); }
void scalar_mul_tensor_cuda(Tensor* tensor, float scalar, float* result_data) { no_cuda(); }
void scalar_div_tensor_cuda(float scalar, Tensor* tensor, float* result_data) { no_cuda(); }
void tensor_div_scalar_cuda(Tensor* tensor, float scalar, float* result_data) { no_cuda(); }
void tensor_div_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data) { no_cuda(); }
void matmul_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data) { no_cuda(); }
void batched_matmul_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data) { no_cuda(); }
void broadcasted_batched_matmul_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data) { no_cuda(); }
void tensor_pow_scalar_cuda(Tensor* tensor, float exponent, float* result_data) { no_cuda(); }
void scalar_pow_tensor_cuda(float base, Tensor* tensor, float* result_data) { no_cuda(); }
void log_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
void equal_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data) { no_cuda(); }
void equal_broadcasted_tensor_cuda(Tensor* tensor1, Tensor* tensor2, float* result_data, int* broadcasted_shape, int broadcasted_size) { no_cuda(); }
void ones_like_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
void zeros_like_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
void transpose_1D_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
void transpose_2D_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
void transpose_3D_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
void assign_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
void make_contiguous_tensor_cuda(Tensor* tensor, float* result_data, int* new_strides) { no_cuda(); }
void sin_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
void cos_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
void sigmoid_tensor_cuda(Tensor* tensor, float* result_data) { no_cuda(); }
