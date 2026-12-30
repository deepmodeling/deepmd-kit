add_library(coverage_config INTERFACE)
target_compile_options(
  coverage_config INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:-O0;-g;--coverage>")
target_link_options(coverage_config INTERFACE
                    "$<$<LINK_LANGUAGE:C,CXX>:--coverage>")
