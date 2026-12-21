// Select CUDA 12.8 in Compiler Explorer and compile with -std=c++20 -arch=sm_80 -ptx.
// A successful build should show two atom.cas.b32 instructions in the device PTX.
#include <cuda/atomic>
#include <cuda_runtime.h>

#ifndef __CUDACC__
#error Compile this file as CUDA code with nvcc.
#endif

#if __CUDACC_VER_MAJOR__ != 12 || __CUDACC_VER_MINOR__ != 8
#error This probe requires the CUDA 12.8 nvcc compiler.
#endif

#if CUDART_VERSION != 12080
#error This probe requires CUDA 12.8 headers.
#endif

#define STRINGIFY_IMPL(x) #x
#define STRINGIFY(x) STRINGIFY_IMPL(x)
#pragma message("NVCC=" STRINGIFY(__CUDACC_VER_MAJOR__) "." STRINGIFY(__CUDACC_VER_MINOR__))
#pragma message("CUDART_VERSION=" STRINGIFY(CUDART_VERSION))

__global__ void test(unsigned char* p8,
                     unsigned short* p16,
                     unsigned char* old8,
                     unsigned short* old16)
{
  *old8 = cuda::atomic_ref<unsigned char, cuda::thread_scope_device>(*p8)
              .exchange(42, cuda::memory_order_relaxed);
  *old16 = cuda::atomic_ref<unsigned short, cuda::thread_scope_device>(*p16)
               .exchange(1234, cuda::memory_order_relaxed);
}
