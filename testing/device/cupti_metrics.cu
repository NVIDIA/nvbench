/*
 *  Copyright 2026 NVIDIA Corporation
 *
 *  Licensed under the Apache License, Version 2.0 with the LLVM exception
 *  (the "License"); you may not use this file except in compliance with
 *  the License.
 *
 *  You may obtain a copy of the License at
 *
 *      http://llvm.org/foundation/relicensing/LICENSE.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

#include <nvbench/cupti_profiler.cuh>
#include <nvbench/device_info.cuh>
#include <nvbench/nvbench.cuh>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_asserts.cuh"

namespace
{

__global__ void copy_kernel(std::size_t n, const int *in, int *out)
{
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
  {
    out[idx] = in[idx];
  }
}

void test_cupti_collects_full_metrics()
{
#ifdef NVBENCH_HAS_CUPTI
  constexpr std::size_t n = 1024 * 1024;
  int *in                 = nullptr;
  int *out                = nullptr;
  ASSERT(cudaMalloc(&in, n * sizeof(int)) == cudaSuccess);
  ASSERT(cudaMalloc(&out, n * sizeof(int)) == cudaSuccess);
  ASSERT(cudaMemset(in, 1, n * sizeof(int)) == cudaSuccess);

  std::vector<std::string> metrics{
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
  };

  nvbench::detail::cupti_profiler profiler(nvbench::device_info{0},
                                           std::vector<std::string>(metrics));
  ASSERT(profiler.is_initialized());

  profiler.prepare_user_loop();
  do
  {
    profiler.start_user_loop();
    copy_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(n, in, out);
    profiler.stop_user_loop();
  } while (profiler.is_replay_required());

  ASSERT(cudaDeviceSynchronize() == cudaSuccess);
  profiler.process_user_loop();
  const auto values = profiler.get_counter_values();
  profiler.finalize_profiler();

  ASSERT(values.size() == metrics.size());
  for (double val : values)
  {
    ASSERT(std::isfinite(val));
  }

  ASSERT(cudaFree(out) == cudaSuccess);
  ASSERT(cudaFree(in) == cudaSuccess);
#endif
}

} // namespace

int main()
{
  try
  {
    test_cupti_collects_full_metrics();
  }
  catch (const std::exception &e)
  {
    return 1;
  }
  return 0;
}
