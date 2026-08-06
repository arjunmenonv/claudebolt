#include <hip/hip_runtime.h>
__global__ void tiny_add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float x = a[i];
    float y = b[i];
    c[i] = x + y;
  }
}
