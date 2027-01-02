# Evaluate a frozen model in C or C++

Follow the [SDK guide](/skills/deepmd-simulation/references/sdk.md) for
entry selection, neighbor layouts and the lifetime of borrowed results.

## Example sources

The [water example](../examples/quickstart/README.md) includes
the [build instructions](../examples/deployment/native/README.md),
{download}`numerical check <../../examples/deployment/native/check_water.py>`,
{download}`CMake project <../../examples/deployment/native/CMakeLists.txt>`,
{download}`shared input <../../examples/deployment/native/water.h>`,
{download}`C client <../../examples/deployment/native/infer_water.c>`,
{download}`C++ client <../../examples/deployment/native/infer_water_hpp.cpp>`
and {download}`candidate list client <../../examples/deployment/native/infer_water_nlist.cpp>`.
See the [native API reference](../native.rst) for the public declarations.
