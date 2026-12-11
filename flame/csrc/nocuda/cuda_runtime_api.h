#ifndef NOCUDA_RUNTIME_API_H
#define NOCUDA_RUNTIME_API_H

#include <stddef.h>

#define __host__
#define __global__

enum cudaMemcpyKind { cudaMemcpyDeviceToHost };

int cudaMalloc(void** ptr, size_t size);
int cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);

#endif
