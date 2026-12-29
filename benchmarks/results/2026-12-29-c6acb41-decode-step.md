# Time of one decode step

- Commit: `c6acb41`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: GenuineIntel family 6 model 106
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

512 prompt tokens, 127 steps per run that only decode. The parts are measured with a synchronization after each one, so their sum differs a little from the real step.

| Time per step (ms) | 1 requests | 8 requests | 32 requests | 64 requests |
| --- | ---: | ---: | ---: | ---: |
| **whole step** | 15.84 (16.06) | 16.98 (17.23) | 19.38 (19.51) | 21.54 (22.08) |
| scheduling | 0.04 (0%) | 0.04 (0%) | 0.05 (0%) | 0.06 (0%) |
| building and copying inputs | 0.19 (1%) | 0.19 (1%) | 0.19 (1%) | 0.19 (1%) |
| launching the model | 14.89 (94%) | 15.51 (89%) | 15.62 (77%) | 15.13 (64%) |
| waiting for the GPU | 0.57 (4%) | 0.59 (3%) | 0.61 (3%) | 0.63 (3%) |
| sampling | 0.10 (1%) | 0.63 (4%) | 2.38 (12%) | 4.65 (20%) |
| detokenizing and stop checks | 0.06 (0%) | 0.29 (2%) | 1.08 (5%) | 2.21 (9%) |
| update | 0.01 (0%) | 0.01 (0%) | 0.02 (0%) | 0.02 (0%) |
| rest | 0.05 (0%) | 0.13 (1%) | 0.38 (2%) | 0.72 (3%) |
| sum of the parts | 15.90 | 17.39 | 20.32 | 23.61 |
| GPU busy (profiler) | 4.13 | 4.70 | 5.83 | 7.07 |
| CPU and launch overhead | 74% | 72% | 70% | 67% |
| GPU kernels per step | 567 | 557 | 653 | 765 |

The brackets after a part give its share of the sum of the parts.

Parts with at least 10% at 8 or 32 requests: launching the model, sampling.

Asks for CUDA Graphs (overhead above 30% at 8 requests): yes.

## CPU operations, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 2.839 | 495 |
| `aten::mm` | 1.976 | 97 |
| `aten::addmm` | 1.175 | 72 |
| `aten::cat` | 0.501 | 50 |
| `cudaStreamSynchronize` | 0.500 | 7 |
| `aten::_fused_rms_norm` | 0.499 | 49 |
| `aten::mul` | 0.492 | 49 |
| `aten::slice` | 0.454 | 218 |
| `aten::add` | 0.444 | 48 |
| `aten::_index_put_impl_` | 0.382 | 48 |
| `aten::empty` | 0.381 | 99 |
| `aten::linear` | 0.314 | 169 |
| `aten::rms_norm` | 0.312 | 49 |
| `aten::view` | 0.301 | 292 |
| `aten::empty_strided` | 0.281 | 59 |

## GPU kernels, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1` | 0.998 | 48 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bflo` | 0.901 | 72 |
| `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, fl` | 0.569 | 1 |
| `_paged_attention_decode_kernel` | 0.425 | 24 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.193 | 24 |
| `void dot_kernel<float, 128, 0, cublasDotParams<cublasGemvTensorStridedBatched<__` | 0.153 | 48 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.139 | 49 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.133 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.123 | 24 |
| `void reduce_1Block_kernel<float, 128, 7, cublasGemvTensorStridedBatched<float>, ` | 0.102 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.082 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.076 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespa` | 0.059 | 24 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::nativ` | 0.056 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.050 | 24 |

## CPU operations, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `aten::mm` | 2.153 | 97 |
| `cudaLaunchKernel` | 2.132 | 364 |
| `aten::addmm` | 1.291 | 72 |
| `cuLaunchKernel` | 0.838 | 145 |
| `cudaStreamSynchronize` | 0.547 | 14 |
| `aten::_fused_rms_norm` | 0.532 | 49 |
| `aten::slice` | 0.531 | 225 |
| `aten::cat` | 0.516 | 50 |
| `aten::mul` | 0.502 | 49 |
| `aten::add` | 0.468 | 48 |
| `aten::_index_put_impl_` | 0.398 | 48 |
| `aten::empty` | 0.391 | 99 |
| `aten::linear` | 0.368 | 169 |
| `aten::rms_norm` | 0.342 | 49 |
| `aten::empty_strided` | 0.326 | 66 |

## GPU kernels, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 1.048 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.764 | 25 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.666 | 72 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x6_tn` | 0.607 | 24 |
| `_paged_attention_decode_kernel` | 0.471 | 24 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.201 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.167 | 24 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.144 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.126 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.085 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.085 | 24 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::A` | 0.059 | 8 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::nativ` | 0.056 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespa` | 0.053 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.049 | 24 |

## CPU operations, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 2.739 | 461 |
| `aten::mm` | 1.993 | 97 |
| `aten::addmm` | 1.404 | 72 |
| `cudaStreamSynchronize` | 0.679 | 38 |
| `aten::slice` | 0.553 | 249 |
| `cuLaunchKernel` | 0.548 | 96 |
| `aten::cat` | 0.509 | 50 |
| `aten::mul` | 0.506 | 49 |
| `aten::_fused_rms_norm` | 0.491 | 49 |
| `aten::argmax` | 0.489 | 32 |
| `aten::add` | 0.457 | 48 |
| `aten::empty_strided` | 0.430 | 90 |
| `aten::copy_` | 0.397 | 68 |
| `aten::empty` | 0.391 | 99 |
| `aten::_index_put_impl_` | 0.384 | 48 |

## GPU kernels, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 2.072 | 72 |
| `_paged_attention_decode_kernel` | 0.983 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.610 | 1 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.239 | 24 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::A` | 0.234 | 32 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.200 | 48 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.190 | 72 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.179 | 24 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.178 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.168 | 24 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.155 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.128 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.098 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.086 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.070 | 32 |

## CPU operations, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 3.056 | 525 |
| `aten::mm` | 2.082 | 97 |
| `aten::addmm` | 1.458 | 72 |
| `aten::argmax` | 0.988 | 64 |
| `cudaStreamSynchronize` | 0.821 | 70 |
| `aten::slice` | 0.669 | 281 |
| `aten::copy_` | 0.590 | 100 |
| `aten::empty_strided` | 0.587 | 122 |
| `cuLaunchKernel` | 0.546 | 96 |
| `cudaLaunchKernelExC` | 0.539 | 120 |
| `aten::cat` | 0.526 | 50 |
| `aten::mul` | 0.516 | 49 |
| `aten::_fused_rms_norm` | 0.504 | 49 |
| `aten::add` | 0.465 | 48 |
| `cudaMemcpyAsync` | 0.464 | 70 |

## GPU kernels, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `_paged_attention_decode_kernel` | 1.953 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn` | 1.195 | 48 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.635 | 1 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn` | 0.601 | 24 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::A` | 0.466 | 64 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_32x6_` | 0.292 | 24 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.197 | 48 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 0.193 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.181 | 24 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.175 | 72 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.171 | 24 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.163 | 49 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.141 | 64 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.130 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.129 | 24 |

The profiler slows the CPU down, so its CPU times are for comparing operations.
