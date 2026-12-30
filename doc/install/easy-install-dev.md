# Try a development build

To test a particular revision, use a fresh checkout and the
[source installation guide](install-from-source.md) from that revision.
An editable installation picks up Python changes from the checkout.
Rebuild after changing the native code or libraries.

To test a wheel from a build job, download the file for your platform
and device. In an empty directory containing only that wheel, activate
a clean environment matching the wheel's Python version and run the following commands.

```bash
python -m pip install ./deepmd_kit-*.whl
dp --version
python -c 'import deepmd; print(deepmd.__file__)'
```

Check the version against the build job and confirm that the package
loads from the intended environment. Then run the
[water quick start](../getting-started/quick_start.rst).

For native clients, open the [validation run](https://github.com/deepmodeling/deepmd-kit/actions/workflows/ci.yml)
for the same revision and download its C library artifact.
Extract `libdeepmd_c.tar.gz` from the artifact.
Follow [Use an installed C library](install-from-c-library.md) to supply
its runtime and build a client.
