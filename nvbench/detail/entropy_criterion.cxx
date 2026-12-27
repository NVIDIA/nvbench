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
#include <nvbench/types.cuh>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nvbench::detail
{

namespace
{

constexpr std::size_t initial_freq_capacity = 1024;

nvbench::uint64_t canonical_key_bits(nvbench::float64_t key) noexcept
{
  // Normalize -0.0 to +0.0 so bitwise equality matches IEEE-754 equality for all non-NaN keys.
  if (key == 0.0)
  {
    key = 0.0;
  }
  nvbench::uint64_t bits{};
  std::memcpy(&bits, &key, sizeof(bits));
  return bits;
}

std::size_t hash_key(nvbench::uint64_t bits) noexcept
{
  // SplitMix64 finalizer spreads exponent/mantissa differences across all low mask bits.
  bits ^= bits >> 30;
  bits *= 0xbf58476d1ce4e5b9ULL;
  bits ^= bits >> 27;
  bits *= 0x94d049bb133111ebULL;
  bits ^= bits >> 31;
  return static_cast<std::size_t>(bits);
}

template <typename Entry>
void rehash_freq_table(std::vector<Entry> &slots, std::size_t new_capacity)
{
  std::vector<Entry> new_slots(new_capacity);
  const std::size_t mask = new_capacity - 1;
  for (const auto &entry : slots)
  {
    if (entry.count == 0)
    {
      continue;
    }
    std::size_t idx = hash_key(entry.key_bits) & mask;
    while (new_slots[idx].count != 0)
    {
      idx = (idx + 1) & mask;
    }
    new_slots[idx] = entry;
  }
  slots.swap(new_slots);
}

template <typename Entry>
nvbench::int64_t increment_freq_table(std::vector<Entry> &slots,
                                      std::size_t &size,
                                      nvbench::uint64_t key_bits)
{
  // Maintain <= 50% load factor so linear probing always encounters an empty slot quickly.
  if (slots.empty() || (size + 1) * 2 > slots.size())
  {
    const std::size_t next_capacity = slots.empty() ? initial_freq_capacity : slots.size() * 2;
    rehash_freq_table(slots, next_capacity);
  }

  const std::size_t mask = slots.size() - 1;
  std::size_t idx        = hash_key(key_bits) & mask;
  while (true)
  {
    auto &slot = slots[idx];
    if (slot.count == 0)
    {
      slot.key_bits = key_bits;
      slot.count    = 1;
      ++size;
      return 0;
    }
    if (slot.key_bits == key_bits)
    {
      const nvbench::int64_t old_count = slot.count;
      slot.count                       = old_count + 1;
      return old_count;
    }
    idx = (idx + 1) & mask;
  }
}

} // namespace

entropy_criterion::entropy_criterion()
    : stopping_criterion_base{"entropy", {{"max-angle", 0.048}, {"min-r2", 0.36}}}
    , m_freq_tracker(initial_freq_capacity)
{}

void entropy_criterion::do_initialize()
{
  m_total_samples   = 0;
  m_total_cuda_time = 0.0;
  m_entropy_tracker.clear();
  if (m_freq_size > 0)
  {
    if (m_freq_tracker.size() > initial_freq_capacity)
    {
      m_freq_tracker.assign(initial_freq_capacity, frequency_entry{});
    }
    else
    {
      std::fill(m_freq_tracker.begin(), m_freq_tracker.end(), frequency_entry{});
    }
    m_freq_size = 0;
  }

  m_sum_count_log_counter = 0.0;
  m_regression.clear();
}

void entropy_criterion::update_entropy_sum(nvbench::float64_t old_count,
                                           nvbench::float64_t new_count)
{
  if (old_count > 0)
  {
    auto diff = new_count - old_count;
    m_sum_count_log_counter += new_count * std::log2(1 + diff / old_count) +
                               diff * std::log2(old_count);
  }
  else
  {
    m_sum_count_log_counter += new_count * std::log2(new_count);
  }
}

nvbench::float64_t entropy_criterion::compute_entropy()
{
  if (m_total_samples == 0)
  {
    return 0.0;
  }

  const auto n                     = static_cast<nvbench::float64_t>(m_total_samples);
  const nvbench::float64_t entropy = std::log2(n) - m_sum_count_log_counter / n;

  return std::copysign(std::max(0.0, entropy), 1.0);
}

void entropy_criterion::do_add_measurement(nvbench::float64_t measurement)
{
  m_total_samples++;
  m_total_cuda_time += measurement;
  nvbench::int64_t old_count = 0;
  {
    auto key                = measurement;
    constexpr bool bin_keys = false;

    if (bin_keys)
    {
      const auto resolution_us = 0.5;
      const auto resulution_s  = resolution_us / 1000000;
      const auto epsilon       = resulution_s * 2;
      key                      = std::round(key / epsilon) * epsilon;
    }

    if (!std::isnan(key))
    {
      old_count = increment_freq_table(m_freq_tracker, m_freq_size, canonical_key_bits(key));
    }
  }

  // When old_count == 0, new_count == 1 and 1 * log2(1) == +0.0, leaving
  // the non-negative m_sum_count_log_counter unchanged.
  if (old_count > 0)
  {
    update_entropy_sum(static_cast<nvbench::float64_t>(old_count),
                       static_cast<nvbench::float64_t>(old_count + 1));
  }
  const nvbench::float64_t entropy = compute_entropy();
  const nvbench::float64_t n       = static_cast<nvbench::float64_t>(m_entropy_tracker.size());

  if (m_entropy_tracker.size() == m_entropy_tracker.capacity())
  {
    const nvbench::float64_t old_entropy = *m_entropy_tracker.cbegin();

    m_regression.slide_window(old_entropy, entropy);
  }
  else
  {
    const nvbench::float64_t new_x = n;
    m_regression.update({new_x, entropy});
  }

  m_entropy_tracker.push_back(entropy);
}

bool entropy_criterion::do_is_finished()
{
  if (m_entropy_tracker.size() < 2)
  {
    return false;
  }

  if (m_total_samples % 2 != 0)
  {
    return false;
  }

  const nvbench::float64_t slope = m_regression.slope();

  if (!std::isfinite(slope))
  {
    return false;
  }

  if (statistics::slope2deg(slope) > m_params.get_float64("max-angle"))
  {
    return false;
  }

  const nvbench::float64_t r2 = m_regression.r_squared();

  if (!std::isfinite(r2))
  {
    return false;
  }

  if (r2 < m_params.get_float64("min-r2"))
  {
    return false;
  }

  return true;
}

} // namespace nvbench::detail
