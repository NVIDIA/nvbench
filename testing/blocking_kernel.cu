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

#include <nvbench/blocking_kernel.cuh>
#include <nvbench/cuda_call.cuh>
#include <nvbench/cuda_stream.cuh>

#include <chrono>
#include <exception>
#include <thread>

#include "test_asserts.cuh"

namespace
{

// `blocking_kernel::unblock()` throws if the kernel flagged a timeout, which makes it the only
// public way to observe that flag. It reads the flag right away, so callers have to synchronize
// the stream first to let the kernel finish.
bool unblock_reports_timeout(nvbench::blocking_kernel &blocker)
{
  try
  {
    blocker.unblock();
  }
  catch (const std::exception &)
  {
    return true;
  }
  return false;
}

void release_after_a_short_delay(nvbench::blocking_kernel &blocker,
                                 const nvbench::cuda_stream &stream)
{
  std::this_thread::sleep_for(std::chrono::milliseconds{100});
  blocker.unblock_noexcept();
  NVBENCH_CUDA_CALL(cudaStreamSynchronize(stream));
}

// Nobody releases the kernel, so it unblocks itself after 10 ms and reports the timeout.
void test_expired_timeout_is_reported()
{
  nvbench::cuda_stream stream;
  nvbench::blocking_kernel blocker;

  blocker.block(stream, 0.01);
  NVBENCH_CUDA_CALL(cudaStreamSynchronize(stream));

  ASSERT(unblock_reports_timeout(blocker));
}

// Released long before the timeout: there is nothing to report.
void test_release_before_timeout_is_not_reported()
{
  nvbench::cuda_stream stream;
  nvbench::blocking_kernel blocker;

  blocker.block(stream, 30.0);
  release_after_a_short_delay(blocker, stream);

  ASSERT(!unblock_reports_timeout(blocker));
}

// A negative timeout disables the deadlock check: the kernel waits for the host and does not
// report a timeout when it is released.
void test_negative_timeout_disables_the_check()
{
  nvbench::cuda_stream stream;
  nvbench::blocking_kernel blocker;

  blocker.block(stream, -1.0);
  release_after_a_short_delay(blocker, stream);

  ASSERT(!unblock_reports_timeout(blocker));
}

} // namespace

int main()
{
  test_expired_timeout_is_reported();
  test_release_before_timeout_is_not_reported();
  test_negative_timeout_disables_the_check();
}
