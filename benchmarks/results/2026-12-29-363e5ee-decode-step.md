# Time of one decode step

- Commit: `363e5ee`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

512 prompt tokens, 127 steps per run that only decode. The parts are measured with a synchronization after each one, so their sum differs a little from the real step.

| Time per step (ms) | 1 requests | 8 requests | 32 requests | 64 requests |
| --- | ---: | ---: | ---: | ---: |
| **whole step** | 16.21 (16.41) | 16.66 (16.89) | 17.34 (17.76) | 18.26 (18.33) |
| scheduling | 0.03 (0%) | 0.04 (0%) | 0.04 (0%) | 0.06 (0%) |
| building and copying inputs | 0.18 (1%) | 0.18 (1%) | 0.19 (1%) | 0.20 (1%) |
| launching the model | 15.32 (94%) | 15.55 (93%) | 15.62 (89%) | 16.03 (84%) |
| waiting for the GPU | 0.57 (3%) | 0.59 (3%) | 0.61 (3%) | 0.63 (3%) |
| sampling | 0.09 (1%) | 0.09 (1%) | 0.11 (1%) | 0.14 (1%) |
| detokenizing and stop checks | 0.05 (0%) | 0.25 (1%) | 0.89 (5%) | 1.79 (9%) |
| update | 0.01 (0%) | 0.01 (0%) | 0.02 (0%) | 0.02 (0%) |
| rest | 0.04 (0%) | 0.06 (0%) | 0.11 (1%) | 0.18 (1%) |
| sum of the parts | 16.28 | 16.75 | 17.58 | 19.05 |
| GPU busy (profiler) | 4.13 | 4.64 | 5.55 | 6.48 |
| CPU and launch overhead | 75% | 72% | 68% | 65% |
| GPU kernels per step | 566 | 542 | 590 | 638 |

The brackets after a part give its share of the sum of the parts.

Parts with at least 10% at 8 or 32 requests: launching the model.

Asks for CUDA Graphs (overhead above 30% at 8 requests): yes.

## CPU operations, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 2.949 | 494 |
| `aten::mm` | 2.088 | 97 |
| `aten::addmm` | 1.246 | 72 |
| `cudaMemcpyAsync` | 0.534 | 7 |
| `aten::cat` | 0.533 | 50 |
| `aten::mul` | 0.528 | 49 |
| `aten::_fused_rms_norm` | 0.518 | 49 |
| `aten::add` | 0.469 | 48 |
| `aten::slice` | 0.467 | 217 |
| `aten::_index_put_impl_` | 0.410 | 48 |
| `aten::empty` | 0.408 | 99 |
| `aten::linear` | 0.349 | 169 |
| `aten::rms_norm` | 0.331 | 49 |
| `aten::empty_strided` | 0.327 | 59 |
| `aten::view` | 0.322 | 291 |

## GPU kernels, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1` | 0.998 | 48 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bflo` | 0.900 | 72 |
| `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, fl` | 0.569 | 1 |
| `_paged_attention_decode_kernel` | 0.426 | 24 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.193 | 24 |
| `void dot_kernel<float, 128, 0, cublasDotParams<cublasGemvTensorStridedBatched<__` | 0.154 | 48 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.139 | 49 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.133 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.122 | 24 |
| `void reduce_1Block_kernel<float, 128, 7, cublasGemvTensorStridedBatched<float>, ` | 0.102 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.082 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.076 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespa` | 0.058 | 24 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::nativ` | 0.057 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.049 | 24 |

## CPU operations, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `aten::mm` | 2.236 | 97 |
| `cudaLaunchKernel` | 2.072 | 349 |
| `aten::addmm` | 1.352 | 72 |
| `cuLaunchKernel` | 0.859 | 145 |
| `cudaMemcpyAsync` | 0.568 | 7 |
| `aten::_fused_rms_norm` | 0.546 | 49 |
| `aten::cat` | 0.541 | 50 |
| `aten::mul` | 0.528 | 49 |
| `aten::slice` | 0.508 | 217 |
| `aten::add` | 0.493 | 48 |
| `aten::_index_put_impl_` | 0.419 | 48 |
| `aten::empty` | 0.417 | 99 |
| `aten::linear` | 0.382 | 169 |
| `aten::rms_norm` | 0.350 | 49 |
| `aten::t` | 0.314 | 169 |

## GPU kernels, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 1.048 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.764 | 25 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.665 | 72 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x6_tn` | 0.609 | 24 |
| `_paged_attention_decode_kernel` | 0.472 | 24 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.202 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.166 | 24 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.144 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.127 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.085 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.085 | 24 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::nativ` | 0.057 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespa` | 0.054 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.049 | 24 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.043 | 24 |

## CPU operations, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 2.316 | 398 |
| `aten::mm` | 2.053 | 97 |
| `aten::addmm` | 1.428 | 72 |
| `cudaMemcpyAsync` | 0.620 | 7 |
| `cuLaunchKernel` | 0.564 | 96 |
| `aten::cat` | 0.529 | 50 |
| `aten::mul` | 0.525 | 49 |
| `aten::_fused_rms_norm` | 0.509 | 49 |
| `aten::add` | 0.473 | 48 |
| `aten::slice` | 0.473 | 217 |
| `aten::empty` | 0.416 | 99 |
| `aten::_index_put_impl_` | 0.401 | 48 |
| `cudaLaunchKernelExC` | 0.379 | 72 |
| `aten::linear` | 0.334 | 169 |
| `aten::rms_norm` | 0.326 | 49 |

## GPU kernels, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 2.074 | 72 |
| `_paged_attention_decode_kernel` | 0.962 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.610 | 1 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.239 | 24 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.200 | 48 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.190 | 72 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.179 | 24 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.177 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.168 | 24 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.155 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.127 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.098 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.087 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.066 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespa` | 0.062 | 24 |

## CPU operations, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 2.336 | 398 |
| `aten::mm` | 2.091 | 97 |
| `aten::addmm` | 1.468 | 72 |
| `cudaMemcpyAsync` | 0.677 | 7 |
| `cuLaunchKernel` | 0.582 | 96 |
| `cudaLaunchKernelExC` | 0.567 | 120 |
| `aten::cat` | 0.536 | 50 |
| `aten::mul` | 0.524 | 49 |
| `aten::_fused_rms_norm` | 0.509 | 49 |
| `aten::add` | 0.480 | 48 |
| `aten::slice` | 0.467 | 217 |
| `aten::empty` | 0.422 | 99 |
| `aten::_index_put_impl_` | 0.402 | 48 |
| `aten::linear` | 0.336 | 169 |
| `aten::rms_norm` | 0.323 | 49 |

## GPU kernels, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `_paged_attention_decode_kernel` | 1.917 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn` | 1.196 | 48 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.635 | 1 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn` | 0.601 | 24 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_32x6_` | 0.292 | 24 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.197 | 48 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 0.193 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.181 | 24 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.175 | 72 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.171 | 24 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.164 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.128 | 24 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.126 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.096 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.087 | 24 |

The profiler slows the CPU down, so its CPU times are for comparing operations.
