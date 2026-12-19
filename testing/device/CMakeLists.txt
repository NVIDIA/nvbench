# Test that we're converging to an accurate mean + stdev without timing out:
set(test_name nvbench.test.device.noisy_bench)
add_executable(${test_name} noisy_bench.cu)
target_link_libraries(${test_name} PRIVATE nvbench::main fmt::fmt)
nvbench_config_target(${test_name})
add_dependencies(nvbench.test.all ${test_name})

if (NVBench_ENABLE_DEVICE_TESTING)
  add_test(NAME ${test_name} COMMAND "$<TARGET_FILE:${test_name}>")
  nvbench_config_test_runtime_environment(${test_name})
  set_tests_properties(${test_name} PROPERTIES
    # Any timeouts/warnings are hard failures for this test.
    FAIL_REGULAR_EXPRESSION "Warn;timed out"
  )
endif()

if (NVBench_ENABLE_CUPTI)
  set(cupti_test_name nvbench.test.device.cupti_metrics)
  add_executable(${cupti_test_name} cupti_metrics.cu)
  target_include_directories(${cupti_test_name} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/..")
  target_link_libraries(${cupti_test_name} PRIVATE nvbench::nvbench fmt::fmt)
  set_target_properties(${cupti_test_name} PROPERTIES COMPILE_FEATURES cuda_std_17)
  nvbench_config_target(${cupti_test_name})
  add_dependencies(nvbench.test.all ${cupti_test_name})

  if (NVBench_ENABLE_DEVICE_TESTING)
    add_test(NAME ${cupti_test_name} COMMAND "$<TARGET_FILE:${cupti_test_name}>")
    nvbench_config_test_runtime_environment(${cupti_test_name})
  endif()
endif()
