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

#include <nvbench/detail/entropy_criterion.cuh>
#include <nvbench/detail/online_linear_regression.cuh>
#include <nvbench/detail/ring_buffer.cuh>
#include <nvbench/detail/statistics.cuh>
#include <nvbench/stopping_criterion.cuh>
#include <nvbench/types.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "test_asserts.cuh"

namespace
{

// Reference sorted-vector model mirroring the original entropy_criterion algorithm.
class reference_entropy_criterion
{
  nvbench::int64_t m_total_samples{};
  std::vector<std::pair<nvbench::float64_t, nvbench::int64_t>> m_freq_tracker;
  nvbench::float64_t m_sum_count_log_counter{};
  nvbench::detail::ring_buffer<nvbench::float64_t> m_entropy_tracker{299};
  nvbench::detail::online_linear_regression m_regression;
  nvbench::float64_t m_max_angle{0.048};
  nvbench::float64_t m_min_r2{0.36};

public:
  void initialize(const nvbench::criterion_params &params)
  {
    m_total_samples         = 0;
    m_sum_count_log_counter = 0.0;
    m_freq_tracker.clear();
    m_entropy_tracker.clear();
    m_regression.clear();
    m_max_angle = params.has_value("max-angle") ? params.get_float64("max-angle") : 0.048;
    m_min_r2    = params.has_value("min-r2") ? params.get_float64("min-r2") : 0.36;
  }

  void add_measurement(nvbench::float64_t measurement)
  {
    m_total_samples++;
    nvbench::int64_t old_count = 0;
    if (!std::isnan(measurement))
    {
      auto it = std::lower_bound(m_freq_tracker.begin(),
                                 m_freq_tracker.end(),
                                 std::make_pair(measurement, nvbench::int64_t{}));
      if (it != m_freq_tracker.end() && it->first == measurement)
      {
        old_count = it->second;
        it->second += 1;
      }
      else
      {
        old_count = 0;
        m_freq_tracker.insert(it, std::make_pair(measurement, nvbench::int64_t{1}));
      }
    }

    const auto oc = static_cast<nvbench::float64_t>(old_count);
    const auto nc = static_cast<nvbench::float64_t>(old_count + 1);
    if (oc > 0.0)
    {
      const auto diff = nc - oc;
      m_sum_count_log_counter += nc * std::log2(1.0 + diff / oc) + diff * std::log2(oc);
    }
    else
    {
      m_sum_count_log_counter += nc * std::log2(nc);
    }

    const auto total = static_cast<nvbench::float64_t>(m_total_samples);
    const nvbench::float64_t entropy =
      std::copysign(std::max(0.0, std::log2(total) - m_sum_count_log_counter / total), 1.0);
    const auto n = static_cast<nvbench::float64_t>(m_entropy_tracker.size());
    if (m_entropy_tracker.size() == m_entropy_tracker.capacity())
    {
      m_regression.slide_window(*m_entropy_tracker.cbegin(), entropy);
    }
    else
    {
      m_regression.update({n, entropy});
    }
    m_entropy_tracker.push_back(entropy);
  }

  bool is_finished() const
  {
    if (m_entropy_tracker.size() < 2 || m_total_samples % 2 != 0)
    {
      return false;
    }
    const nvbench::float64_t slope = m_regression.slope();
    if (!std::isfinite(slope) || nvbench::detail::statistics::slope2deg(slope) > m_max_angle)
    {
      return false;
    }
    const nvbench::float64_t r2 = m_regression.r_squared();
    if (!std::isfinite(r2) || r2 < m_min_r2)
    {
      return false;
    }
    return true;
  }
};

} // namespace

void test_const()
{
  nvbench::criterion_params params;
  nvbench::detail::entropy_criterion criterion;

  criterion.initialize(params);
  for (int i = 0; i < 6; i++)
  { // nvbench wants at least 5 to compute the standard deviation
    criterion.add_measurement(42.0);
  }
  ASSERT(criterion.is_finished());
}

void produce_entropy_arch(nvbench::detail::entropy_criterion &criterion)
{
  /*
   * This pattern is designed to simulate the entropy:
   *
   *   0.0, 1.0, 1.5, 2.0, 2.3, 2.5 <---- no unexpected measurement after this point
   *   2.5, 2.4, 2.2, 2.1, 2.0, 1.9 <-+
   *   1.8, 1.7, 1.6, 1.6, 1.5, 1.4   |
   *   1.4, 1.3, 1.3, 1.3, 1.2, 1.2   |
   *   1.1, 1.1, 1.1, 1.0, 1.0, 1.0   +-- entropy only decreases after 5-th sample,
   *   1.0, 0.9, 0.9, 0.9, 0.9, 0.9   |   so the slope should be negative
   *   0.8, 0.8, 0.8, 0.8, 0.8, 0.8   |
   *   0.7, 0.7, 0.7, 0.7, 0.7, 0.7 <-+
   */
  for (nvbench::float64_t x = 0.0; x < 50.0; x += 1.0)
  {
    criterion.add_measurement(x > 5.0 ? 5.0 : x);
  }
}

void test_entropy_arch()
{
  nvbench::detail::entropy_criterion criterion;

  // The R2 should be around 0.5
  // The angle should be around -1.83
  nvbench::criterion_params params;
  params.set_float64("min-r2", 0.3);
  params.set_float64("max-angle", -1.0);
  criterion.initialize(params);
  produce_entropy_arch(criterion);
  ASSERT(criterion.is_finished());

  params.set_float64("min-r2", 0.7);
  criterion.initialize(params);
  produce_entropy_arch(criterion);
  ASSERT(!criterion.is_finished());

  params.set_float64("min-r2", 0.3);
  params.set_float64("max-angle", -2.0);
  criterion.initialize(params);
  produce_entropy_arch(criterion);
  ASSERT(!criterion.is_finished());
}

void test_signed_zero_equivalence()
{
  // Alternating +0.0 and -0.0 must map to the same frequency bucket (zero entropy, constant
  // stream).
  nvbench::criterion_params params;
  nvbench::detail::entropy_criterion criterion;

  criterion.initialize(params);
  for (int i = 0; i < 10; ++i)
  {
    criterion.add_measurement((i % 2 == 0) ? 0.0 : -0.0);
  }
  ASSERT(criterion.is_finished());
}

void test_rehash_and_reference_parity()
{
  // Exercise multiple table growth/rehash cycles (> 4096 unique keys), mixed collisions,
  // signed zeros, subnormals, infinities, and re-initialization shrink-and-reuse.
  nvbench::detail::entropy_criterion criterion;
  reference_entropy_criterion ref;

  nvbench::criterion_params params;
  params.set_float64("max-angle", 0.048);
  params.set_float64("min-r2", 0.36);

  criterion.initialize(params);
  ref.initialize(params);

  // Phase 1: > 4500 unique keys forcing multiple rehashes, followed by repeated plateau values.
  std::mt19937_64 rng{0x9e3779b97f4a7c15ULL};
  for (int i = 0; i < 4500; ++i)
  {
    const nvbench::float64_t val =
      (i % 100 == 0) ? ((i % 200 == 0) ? 0.0 : -0.0)
                     : (50.0e-6 + static_cast<nvbench::float64_t>(rng() & 0xFFFFFFFFULL) * 1.0e-15);
    criterion.add_measurement(val);
    ref.add_measurement(val);
    ASSERT(criterion.is_finished() == ref.is_finished());
  }

  // Phase 2: Special IEEE-754 non-NaN and NaN values.
  const nvbench::float64_t specials[] = {
    0.0,
    -0.0,
    std::numeric_limits<nvbench::float64_t>::denorm_min(),
    -std::numeric_limits<nvbench::float64_t>::denorm_min(),
    std::numeric_limits<nvbench::float64_t>::infinity(),
    -std::numeric_limits<nvbench::float64_t>::infinity(),
    std::numeric_limits<nvbench::float64_t>::quiet_NaN(),
    std::numeric_limits<nvbench::float64_t>::infinity(),
  };
  for (nvbench::float64_t val : specials)
  {
    criterion.add_measurement(val);
    ref.add_measurement(val);
    ASSERT(criterion.is_finished() == ref.is_finished());
  }

  // Phase 3: Re-initialize after overgrowth and verify clean reset on a short stream.
  criterion.initialize(params);
  ref.initialize(params);
  for (int i = 0; i < 400; ++i)
  {
    const nvbench::float64_t val = static_cast<nvbench::float64_t>(i % 8);
    criterion.add_measurement(val);
    ref.add_measurement(val);
    ASSERT(criterion.is_finished() == ref.is_finished());
  }
}

void test_large_unique_stream()
{
  // Stress test 25k unique high-resolution samples across multiple rehashes.
  // For unique samples H(n) = log2(n), whose slope 1/(n * ln 2) is strictly positive
  // (fails max-angle = 0.0) yet drops below default max-angle = 0.048 deg by n = 25000.
  nvbench::detail::entropy_criterion criterion;
  nvbench::criterion_params default_params;
  criterion.initialize(default_params);
  for (int i = 0; i < 25000; ++i)
  {
    criterion.add_measurement(1.0e-4 + static_cast<nvbench::float64_t>(i) * 1.0e-9);
  }
  ASSERT(criterion.is_finished());

  nvbench::criterion_params strict_params;
  strict_params.set_float64("max-angle", 0.0);
  criterion.initialize(strict_params);
  for (int i = 0; i < 25000; ++i)
  {
    criterion.add_measurement(1.0e-4 + static_cast<nvbench::float64_t>(i) * 1.0e-9);
  }
  ASSERT(!criterion.is_finished());
}

int main()
{
  test_const();
  test_entropy_arch();
  test_signed_zero_equivalence();
  test_rehash_and_reference_parity();
  test_large_unique_stream();
}
