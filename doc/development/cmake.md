# Link a C or C++ application with CMake

Install the [native SDK](../install/install-from-source.md#install-deepmd-kits-c-interface).
When configuring your application, add the SDK prefix to `CMAKE_PREFIX_PATH`.

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$deepmd_root"
```

In the application's `CMakeLists.txt`, link a C client or a client using
the header-only C++ wrapper to the C library.

```cmake
find_package(DeePMD REQUIRED)
target_link_libraries(my_app PRIVATE DeePMD::deepmd_c)
```

For the C++ interface provided by the full SDK, link the C++ library.

```cmake
find_package(DeePMD REQUIRED)
target_link_libraries(my_app PRIVATE DeePMD::deepmd_cc)
```

Clients link to the chosen DeePMD-kit library without depending on
PyTorch headers. At execution time, make the
[model runtime and operator libraries](../inference/cxx.md#backend-plugins)
available on the target system.
