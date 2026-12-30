# Try a development build

To test a particular revision, use a fresh checkout and the
[source installation guide](install-from-source.md) from that revision.
An editable installation picks up Python changes from the checkout.
Rebuild after changing the native code or libraries.

To test a wheel from a build job, download the file for your Python,
platform and device. In an empty directory containing only that wheel,
activate a clean Python environment and run the following commands.

```bash
python -m pip install ./deepmd_kit-*.whl
dp --version
python -c 'import deepmd; print(deepmd.__file__)'
```

Check the version against the build job and confirm that the package
loads from the intended environment. Then run the
[water quick start](../getting-started/quick_start.rst).

For native clients, select the `libdeepmd_c` artifact from the same
revision of the [C library workflow](https://github.com/deepmodeling/deepmd-kit/actions/workflows/package_c.yml).
Follow [Use an installed C library](install-from-c-library.md) to supply
its runtime and build a client.
