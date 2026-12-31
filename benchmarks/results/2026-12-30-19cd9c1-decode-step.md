# Time of one decode step

- Commit: `19cd9c1`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

CUDA Graphs: on. Recording 11 graphs took 1.9 s and 143 MB.

512 prompt tokens, 127 steps per run that only decode. The parts are measured with a synchronization after each one, so their sum differs a little from the real step.

| Time per step (ms) | 1 requests | 8 requests | 32 requests | 64 requests |
| --- | ---: | ---: | ---: | ---: |
| **whole step** | 4.10 (4.11) | 4.86 (4.86) | 6.51 (6.52) | 8.50 (8.54) |
| scheduling | 0.02 (1%) | 0.03 (1%) | 0.04 (1%) | 0.04 (0%) |
| building and copying inputs | 0.13 (3%) | 0.14 (3%) | 0.16 (2%) | 0.16 (2%) |
| launching the model | 0.01 (0%) | 0.06 (1%) | 0.06 (1%) | 0.02 (0%) |
| waiting for the GPU | 3.88 (93%) | 4.42 (88%) | 5.48 (80%) | 6.77 (74%) |
| sampling | 0.07 (2%) | 0.07 (1%) | 0.09 (1%) | 0.13 (1%) |
| detokenizing and stop checks | 0.05 (1%) | 0.26 (5%) | 0.96 (14%) | 1.88 (21%) |
| update | 0.01 (0%) | 0.01 (0%) | 0.02 (0%) | 0.02 (0%) |
| rest | 0.02 (0%) | 0.03 (1%) | 0.05 (1%) | 0.07 (1%) |
| sum of the parts | 4.19 | 5.03 | 6.84 | 9.09 |
| GPU busy (profiler) | 3.92 | 4.42 | 5.55 | 6.76 |
| CPU and launch overhead | 4% | 8% | 14% | 20% |
| GPU kernels per step | 567 | 544 | 592 | 640 |

The brackets after a part give its share of the sum of the parts.

Parts with at least 10% at 8 or 32 requests: waiting for the GPU, detokenizing and stop checks.

Asks for CUDA Graphs (overhead above 30% at 8 requests): no.

## CPU operations, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaMemcpyAsync` | 3.900 | 6 |
| `cudaGraphLaunch` | 0.557 | 1 |
| `aten::copy_` | 0.038 | 7 |
| `aten::argmax` | 0.027 | 1 |
| `cudaStreamSynchronize` | 0.022 | 6 |
| `aten::slice` | 0.021 | 7 |
| `cudaLaunchKernel` | 0.012 | 1 |
| `Activity Buffer Request` | 0.010 | 0 |
| `cudaMemsetAsync` | 0.008 | 1 |
| `aten::_to_copy` | 0.007 | 2 |
| `aten::as_strided` | 0.005 | 8 |
| `aten::empty_strided` | 0.005 | 2 |
| `cudaStreamIsCapturing` | 0.003 | 6 |
| `aten::to` | 0.003 | 5 |
| `aten::lift_fresh` | 0.002 | 5 |

## GPU kernels, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1` | 0.979 | 48 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bflo` | 0.876 | 72 |
| `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, fl` | 0.569 | 1 |
| `_paged_attention_decode_kernel` | 0.425 | 24 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.171 | 24 |
| `void dot_kernel<float, 128, 0, cublasDotParams<cublasGemvTensorStridedBatched<__` | 0.144 | 48 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.134 | 49 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.107 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.100 | 24 |
| `void reduce_1Block_kernel<float, 128, 7, cublasGemvTensorStridedBatched<float>, ` | 0.094 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.075 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.055 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespa` | 0.051 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.042 | 24 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::nativ` | 0.035 | 24 |

## CPU operations, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaMemcpyAsync` | 3.948 | 6 |
| `cudaGraphLaunch` | 0.611 | 1 |
| `aten::copy_` | 0.039 | 7 |
| `aten::argmax` | 0.026 | 1 |
| `cudaStreamSynchronize` | 0.023 | 6 |
| `aten::slice` | 0.022 | 7 |
| `cudaLaunchKernel` | 0.010 | 1 |
| `Activity Buffer Request` | 0.009 | 0 |
| `aten::_to_copy` | 0.006 | 2 |
| `cudaMemsetAsync` | 0.006 | 1 |
| `aten::empty_strided` | 0.005 | 2 |
| `aten::as_strided` | 0.005 | 8 |
| `cudaStreamIsCapturing` | 0.004 | 6 |
| `aten::to` | 0.003 | 5 |
| `aten::lift_fresh` | 0.002 | 5 |

## GPU kernels, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 1.029 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.751 | 25 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.641 | 72 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x6_tn` | 0.608 | 24 |
| `_paged_attention_decode_kernel` | 0.472 | 24 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.175 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.142 | 24 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.131 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.103 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.075 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.065 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespa` | 0.048 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.042 | 24 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.040 | 24 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::nativ` | 0.036 | 24 |

## CPU operations, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaMemcpyAsync` | 5.016 | 6 |
| `cudaGraphLaunch` | 0.656 | 1 |
| `aten::copy_` | 0.040 | 7 |
| `aten::argmax` | 0.026 | 1 |
| `cudaStreamSynchronize` | 0.025 | 6 |
| `aten::slice` | 0.023 | 7 |
| `Activity Buffer Request` | 0.019 | 0 |
| `cudaMemsetAsync` | 0.014 | 1 |
| `cudaLaunchKernel` | 0.011 | 1 |
| `Buffer Flush` | 0.010 | 0 |
| `aten::_to_copy` | 0.007 | 2 |
| `aten::as_strided` | 0.006 | 8 |
| `aten::empty_strided` | 0.005 | 2 |
| `cudaStreamIsCapturing` | 0.004 | 6 |
| `aten::to` | 0.003 | 5 |

## GPU kernels, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 2.116 | 72 |
| `_paged_attention_decode_kernel` | 1.029 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.611 | 1 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.243 | 24 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.191 | 72 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.188 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.172 | 24 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.169 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.151 | 24 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.146 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.116 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.083 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.070 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.059 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespa` | 0.057 | 24 |

## CPU operations, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaMemcpyAsync` | 6.749 | 6 |
| `cudaGraphLaunch` | 0.635 | 1 |
| `aten::copy_` | 0.041 | 7 |
| `cudaStreamSynchronize` | 0.028 | 6 |
| `aten::argmax` | 0.025 | 1 |
| `aten::slice` | 0.023 | 7 |
| `Activity Buffer Request` | 0.018 | 0 |
| `cudaMemsetAsync` | 0.013 | 1 |
| `cudaLaunchKernel` | 0.011 | 1 |
| `aten::_to_copy` | 0.007 | 2 |
| `Buffer Flush` | 0.006 | 0 |
| `aten::as_strided` | 0.006 | 8 |
| `aten::empty_strided` | 0.005 | 2 |
| `cudaStreamIsCapturing` | 0.004 | 6 |
| `aten::to` | 0.003 | 5 |

## GPU kernels, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `_paged_attention_decode_kernel` | 2.133 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn` | 1.214 | 48 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.636 | 1 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn` | 0.601 | 24 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_32x6_` | 0.306 | 24 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.196 | 48 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 0.191 | 48 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.184 | 72 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.180 | 24 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.172 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.164 | 24 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.126 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.123 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.085 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.078 | 24 |

The profiler slows the CPU down, so its CPU times are for comparing operations.
