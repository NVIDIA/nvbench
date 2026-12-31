# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Measure a fixed benchmark with a configurable amount of device traffic."""

import sys

from cuda import bench
from cuda.bindings import runtime


def check(result):
    status, *values = result
    if status != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(status)
    return values


def memset(state):
    size = int(sys.argv[1]) * 1024 * 1024
    (ptr,) = check(runtime.cudaMalloc(size))

    def launch(ctx):
        stream = ctx.get_stream().addressof()
        check(runtime.cudaMemsetAsync(ptr, 0, size, stream))

    try:
        state.exec(launch)
    finally:
        check(runtime.cudaFree(ptr))


if __name__ == "__main__":
    bench.register(memset)
    bench.run_all_benchmarks([sys.argv[0], *sys.argv[2:]])
