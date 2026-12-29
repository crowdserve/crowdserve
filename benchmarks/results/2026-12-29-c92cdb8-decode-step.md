# Time of one decode step

- Commit: `c92cdb8`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- CPU: unknown
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

512 prompt tokens, 127 steps per run that only decode. The parts are measured with a synchronization after each one, so their sum differs a little from the real step.

| Time per step (ms) | 1 requests | 8 requests | 32 requests | 64 requests |
| --- | ---: | ---: | ---: | ---: |
| **whole step** | 20.05 (20.10) | 20.99 (21.22) | 22.62 (23.14) | 25.93 (26.43) |
| scheduling | 0.03 (0%) | 0.04 (0%) | 0.05 (0%) | 0.07 (0%) |
| building and copying inputs | 0.18 (1%) | 0.18 (1%) | 0.19 (1%) | 0.20 (1%) |
| launching the model | 19.16 (95%) | 19.53 (91%) | 19.00 (81%) | 19.54 (70%) |
| waiting for the GPU | 0.57 (3%) | 0.59 (3%) | 0.61 (3%) | 0.63 (2%) |
| sampling | 0.10 (0%) | 0.61 (3%) | 2.24 (9%) | 4.46 (16%) |
| detokenizing and stop checks | 0.05 (0%) | 0.28 (1%) | 1.11 (5%) | 2.22 (8%) |
| update | 0.01 (0%) | 0.01 (0%) | 0.02 (0%) | 0.03 (0%) |
| rest | 0.04 (0%) | 0.12 (1%) | 0.38 (2%) | 0.72 (3%) |
| sum of the parts | 20.15 | 21.36 | 23.59 | 27.87 |
| GPU busy (profiler) | 4.62 | 5.41 | 6.55 | 7.79 |
| CPU and launch overhead | 77% | 74% | 71% | 70% |
| GPU kernels per step | 848 | 838 | 934 | 1046 |

The brackets after a part give its share of the sum of the parts.

Parts with at least 10% at 8 or 32 requests: launching the model.

Asks for CUDA Graphs (overhead above 30% at 8 requests): yes.

## CPU operations, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 4.417 | 776 |
| `aten::mm` | 2.001 | 97 |
| `aten::mul` | 1.224 | 144 |
| `aten::addmm` | 1.186 | 72 |
| `aten::add` | 0.799 | 96 |
| `aten::cat` | 0.686 | 72 |
| `aten::empty_strided` | 0.522 | 106 |
| `cudaStreamSynchronize` | 0.504 | 7 |
| `aten::_fused_rms_norm` | 0.494 | 49 |
| `aten::slice` | 0.482 | 218 |
| `aten::copy_` | 0.479 | 84 |
| `aten::_index_put_impl_` | 0.405 | 48 |
| `aten::neg` | 0.398 | 48 |
| `aten::empty` | 0.394 | 99 |
| `aten::as_strided` | 0.343 | 728 |

## GPU kernels, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1` | 0.998 | 48 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bflo` | 0.901 | 72 |
| `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, fl` | 0.569 | 1 |
| `_paged_attention_decode_kernel` | 0.420 | 24 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.315 | 96 |
| `void dot_kernel<float, 128, 0, cublasDotParams<cublasGemvTensorStridedBatched<__` | 0.155 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.147 | 48 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.140 | 49 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.133 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a` | 0.108 | 48 |
| `void reduce_1Block_kernel<float, 128, 7, cublasGemvTensorStridedBatched<float>, ` | 0.103 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.082 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<fl` | 0.072 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.071 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespa` | 0.059 | 24 |

## CPU operations, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 3.662 | 645 |
| `aten::mm` | 2.135 | 97 |
| `aten::addmm` | 1.294 | 72 |
| `aten::mul` | 1.235 | 144 |
| `aten::add` | 0.858 | 96 |
| `cuLaunchKernel` | 0.844 | 145 |
| `aten::cat` | 0.690 | 72 |
| `cudaStreamSynchronize` | 0.561 | 14 |
| `aten::empty_strided` | 0.527 | 113 |
| `aten::copy_` | 0.519 | 91 |
| `aten::slice` | 0.516 | 225 |
| `aten::_fused_rms_norm` | 0.503 | 49 |
| `aten::neg` | 0.398 | 48 |
| `aten::empty` | 0.393 | 99 |
| `aten::_index_put_impl_` | 0.382 | 48 |

## GPU kernels, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 1.049 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.763 | 25 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.669 | 72 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x6_tn` | 0.609 | 24 |
| `_paged_attention_decode_kernel` | 0.463 | 24 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.418 | 96 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.200 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.181 | 48 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.146 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a` | 0.125 | 48 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | 0.097 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.085 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::sin_kernel_cuda(at` | 0.068 | 24 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.068 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::cos_kernel_cuda(at` | 0.063 | 24 |

## CPU operations, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 4.247 | 742 |
| `aten::mm` | 1.947 | 97 |
| `aten::addmm` | 1.397 | 72 |
| `aten::mul` | 1.224 | 144 |
| `aten::add` | 0.836 | 96 |
| `aten::cat` | 0.687 | 72 |
| `cudaStreamSynchronize` | 0.684 | 38 |
| `aten::copy_` | 0.670 | 115 |
| `aten::empty_strided` | 0.625 | 137 |
| `aten::slice` | 0.607 | 249 |
| `cuLaunchKernel` | 0.569 | 96 |
| `aten::_fused_rms_norm` | 0.488 | 49 |
| `aten::argmax` | 0.480 | 32 |
| `aten::as_strided` | 0.400 | 824 |
| `aten::neg` | 0.395 | 48 |

## GPU kernels, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 2.075 | 72 |
| `_paged_attention_decode_kernel` | 0.982 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.611 | 1 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.420 | 96 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.240 | 24 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::A` | 0.236 | 32 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.200 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.194 | 48 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.191 | 72 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.180 | 24 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.177 | 48 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.152 | 49 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a` | 0.125 | 48 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | 0.100 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.098 | 48 |

## CPU operations, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 4.426 | 806 |
| `aten::mm` | 2.034 | 97 |
| `aten::addmm` | 1.412 | 72 |
| `aten::mul` | 1.229 | 144 |
| `aten::argmax` | 0.947 | 64 |
| `cudaStreamSynchronize` | 0.863 | 70 |
| `aten::add` | 0.846 | 96 |
| `aten::copy_` | 0.824 | 147 |
| `aten::empty_strided` | 0.774 | 169 |
| `aten::cat` | 0.683 | 72 |
| `aten::slice` | 0.675 | 281 |
| `cuLaunchKernel` | 0.565 | 96 |
| `cudaLaunchKernelExC` | 0.554 | 120 |
| `aten::_fused_rms_norm` | 0.489 | 49 |
| `cudaMemcpyAsync` | 0.443 | 70 |

## GPU kernels, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `_paged_attention_decode_kernel` | 1.959 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn` | 1.198 | 48 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.635 | 1 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn` | 0.602 | 24 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::A` | 0.468 | 64 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.422 | 96 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_32x6_` | 0.294 | 24 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.198 | 48 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 0.194 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.194 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.181 | 24 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.176 | 72 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat` | 0.158 | 49 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.140 | 64 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.133 | 48 |

The profiler slows the CPU down, so its CPU times are for comparing operations.
