/*
 *  Copyright 2023 NVIDIA Corporation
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

#pragma once

#include <nvbench/config.cuh>

#if defined(NVBENCH_IMPLICIT_SYSTEM_HEADER_GCC)
#pragma GCC system_header
#elif defined(NVBENCH_IMPLICIT_SYSTEM_HEADER_CLANG)
#pragma clang system_header
#elif defined(NVBENCH_IMPLICIT_SYSTEM_HEADER_MSVC)
#pragma system_header
#endif

#include <nvbench/detail/online_linear_regression.cuh>
#include <nvbench/detail/ring_buffer.cuh>
#include <nvbench/stopping_criterion.cuh>
#include <nvbench/types.cuh>

#include <cstddef>
#include <vector>

namespace nvbench::detail
{

class entropy_criterion final : public stopping_criterion_base
{
  struct frequency_entry
  {
    nvbench::uint64_t key_bits{};
    nvbench::int64_t count{}; // 0 denotes an empty slot; occupied slots have count >= 1
  };

  // state
  nvbench::int64_t m_total_samples{};
  nvbench::float64_t m_total_cuda_time{};
  std::vector<frequency_entry> m_freq_tracker;
  std::size_t m_freq_size{};
  nvbench::float64_t m_sum_count_log_counter{};

  // TODO The window size should be user-configurable
  nvbench::detail::ring_buffer<nvbench::float64_t> m_entropy_tracker{299};

  online_linear_regression m_regression;

  nvbench::float64_t compute_entropy();
  void update_entropy_sum(nvbench::float64_t old_count, nvbench::float64_t new_count);

public:
  entropy_criterion();

protected:
  virtual void do_initialize() override;
  virtual void do_add_measurement(nvbench::float64_t measurement) override;
  virtual bool do_is_finished() override;
};

} // namespace nvbench::detail
