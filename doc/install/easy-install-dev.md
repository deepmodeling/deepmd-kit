# Install a development build

For a specific revision, follow [Install from source](install-from-source.md)
in a checkout of that revision. Use the documentation shipped with the
checkout for its supported dependencies and build options.

To try a published development wheel in a separate environment, include
pre-releases and the project package index.

```bash
python -m pip install --upgrade --pre 'deepmd-kit[torch]' \
    --extra-index-url https://deepmodeling.github.io/deepmd-kit/simple
dp --version
```

Verify that the installed version matches the code and instructions you
intend to use. For a prebuilt C package, download the `libdeepmd_c` artifact
from a matching [Build C library workflow](https://github.com/deepmodeling/deepmd-kit/actions/workflows/package_c.yml)
and follow [Install from a C library](install-from-c-library.md).
