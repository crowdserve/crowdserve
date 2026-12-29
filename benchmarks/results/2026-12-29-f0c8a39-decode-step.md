# Time of one decode step

- Commit: `f0c8a39`
- GPU: NVIDIA A10, driver 620.70.10, CUDA 13.2 (device `cuda`)
- PyTorch 2.16.0+cu132, Triton 3.9.0, dtype `bfloat16`
- Runs: 3 warm-ups, 5 measured, seed 0

Values are the median over runs, with the p90 over runs in brackets.

512 prompt tokens, 127 steps per run that only decode. The parts are measured with a synchronization after each one, so their sum differs a little from the real step.

| Time per step (ms) | 1 requests | 8 requests | 32 requests | 64 requests |
| --- | ---: | ---: | ---: | ---: |
| **whole step** | 24.96 (25.02) | 25.37 (25.48) | 28.69 (29.15) | 31.50 (31.69) |
| scheduling | 0.03 (0%) | 0.04 (0%) | 0.05 (0%) | 0.07 (0%) |
| building and copying inputs | 0.17 (1%) | 0.18 (1%) | 0.19 (1%) | 0.20 (1%) |
| launching the model | 24.08 (96%) | 23.96 (93%) | 24.73 (84%) | 24.98 (74%) |
| waiting for the GPU | 0.57 (2%) | 0.59 (2%) | 0.61 (2%) | 0.63 (2%) |
| sampling | 0.09 (0%) | 0.60 (2%) | 2.37 (8%) | 4.71 (14%) |
| detokenizing and stop checks | 0.05 (0%) | 0.30 (1%) | 1.13 (4%) | 2.28 (7%) |
| update | 0.01 (0%) | 0.01 (0%) | 0.02 (0%) | 0.03 (0%) |
| rest | 0.04 (0%) | 0.13 (0%) | 0.39 (1%) | 0.74 (2%) |
| sum of the parts | 25.05 | 25.82 | 29.49 | 33.64 |
| GPU busy (profiler) | 5.17 | 6.05 | 7.20 | 8.45 |
| CPU and launch overhead | 79% | 76% | 75% | 73% |
| GPU kernels per step | 1191 | 1181 | 1277 | 1389 |

The brackets after a part give its share of the sum of the parts.

Parts with at least 10% at 8 or 32 requests: launching the model.

Asks for CUDA Graphs (overhead above 30% at 8 requests): yes.

## CPU operations, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 5.640 | 1119 |
| `aten::mm` | 2.175 | 97 |
| `aten::mul` | 1.954 | 242 |
| `aten::addmm` | 1.279 | 72 |
| `aten::add` | 1.220 | 145 |
| `aten::copy_` | 0.965 | 182 |
| `aten::empty_strided` | 0.915 | 204 |
| `aten::cat` | 0.686 | 72 |
| `aten::mean` | 0.588 | 49 |
| `aten::_to_copy` | 0.567 | 180 |
| `aten::pow` | 0.526 | 49 |
| `aten::slice` | 0.501 | 218 |
| `cudaStreamSynchronize` | 0.487 | 7 |
| `aten::_index_put_impl_` | 0.419 | 48 |
| `aten::neg` | 0.409 | 48 |

## GPU kernels, 1 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1` | 0.999 | 48 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bflo` | 0.898 | 72 |
| `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, fl` | 0.569 | 1 |
| `_paged_attention_decode_kernel` | 0.419 | 24 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.314 | 96 |
| `void dot_kernel<float, 128, 0, cublasDotParams<cublasGemvTensorStridedBatched<__` | 0.155 | 48 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::M` | 0.150 | 49 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.146 | 97 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.145 | 48 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | 0.142 | 73 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10:` | 0.140 | 73 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.135 | 48 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a` | 0.107 | 48 |
| `void reduce_1Block_kernel<float, 128, 7, cublasGemvTensorStridedBatched<float>, ` | 0.103 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c1` | 0.082 | 48 |

## CPU operations, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 5.208 | 988 |
| `aten::mm` | 2.265 | 97 |
| `aten::mul` | 1.975 | 242 |
| `aten::addmm` | 1.397 | 72 |
| `aten::add` | 1.275 | 145 |
| `aten::copy_` | 1.011 | 189 |
| `aten::empty_strided` | 0.947 | 211 |
| `cuLaunchKernel` | 0.860 | 145 |
| `aten::cat` | 0.702 | 72 |
| `aten::_to_copy` | 0.596 | 187 |
| `aten::mean` | 0.587 | 49 |
| `aten::slice` | 0.584 | 225 |
| `cudaStreamSynchronize` | 0.558 | 14 |
| `aten::pow` | 0.534 | 49 |
| `aten::neg` | 0.410 | 48 |

## GPU kernels, 8 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 1.047 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.763 | 25 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.660 | 72 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x6_tn` | 0.611 | 24 |
| `_paged_attention_decode_kernel` | 0.461 | 24 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.420 | 96 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.203 | 48 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::M` | 0.200 | 49 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.181 | 48 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | 0.148 | 73 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a` | 0.141 | 49 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.138 | 97 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a` | 0.125 | 48 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | 0.097 | 48 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.095 | 57 |

## CPU operations, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 5.140 | 1085 |
| `aten::mm` | 2.171 | 97 |
| `aten::mul` | 1.987 | 242 |
| `aten::addmm` | 1.533 | 72 |
| `aten::add` | 1.289 | 145 |
| `aten::copy_` | 1.174 | 213 |
| `aten::empty_strided` | 1.060 | 235 |
| `aten::cat` | 0.705 | 72 |
| `cudaStreamSynchronize` | 0.681 | 38 |
| `aten::_to_copy` | 0.658 | 211 |
| `aten::slice` | 0.618 | 249 |
| `aten::mean` | 0.591 | 49 |
| `aten::pow` | 0.527 | 49 |
| `cuLaunchKernel` | 0.508 | 96 |
| `aten::argmax` | 0.487 | 32 |

## GPU kernels, 32 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 2.075 | 72 |
| `_paged_attention_decode_kernel` | 0.966 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.610 | 1 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.422 | 96 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.241 | 24 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::A` | 0.236 | 32 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::M` | 0.221 | 49 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.202 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.194 | 48 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.190 | 72 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.179 | 24 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2` | 0.177 | 48 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | 0.159 | 73 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.146 | 81 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<a` | 0.140 | 49 |

## CPU operations, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `cudaLaunchKernel` | 6.418 | 1149 |
| `aten::mm` | 2.153 | 97 |
| `aten::mul` | 1.973 | 242 |
| `aten::addmm` | 1.493 | 72 |
| `aten::copy_` | 1.318 | 245 |
| `aten::add` | 1.265 | 145 |
| `aten::empty_strided` | 1.208 | 267 |
| `aten::argmax` | 0.956 | 64 |
| `cudaStreamSynchronize` | 0.853 | 70 |
| `aten::_to_copy` | 0.727 | 243 |
| `aten::slice` | 0.712 | 281 |
| `aten::cat` | 0.681 | 72 |
| `cuLaunchKernel` | 0.598 | 96 |
| `cudaLaunchKernelExC` | 0.591 | 120 |
| `aten::mean` | 0.578 | 49 |

## GPU kernels, 64 requests

| Name | ms per step | Calls per step |
| --- | ---: | ---: |
| `_paged_attention_decode_kernel` | 1.925 | 24 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn` | 1.206 | 48 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.635 | 1 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn` | 0.600 | 24 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::A` | 0.469 | 64 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::nati` | 0.424 | 96 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_32x6_` | 0.290 | 24 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::M` | 0.231 | 49 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::converting_copy_ke` | 0.211 | 113 |
| `void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<a` | 0.200 | 48 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymo` | 0.195 | 48 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2` | 0.193 | 48 |
| `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_t` | 0.180 | 24 |
| `void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, fl` | 0.176 | 72 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<a` | 0.165 | 73 |

The profiler slows the CPU down, so its CPU times are for comparing operations.
