#!/bin/bash
# Stage a relocatable C package with the selected runtime plugins.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
build=${BUILD_TMP_DIR:-"$root/build/release"}
package=$build/libdeepmd_c
python=${PYTHON_BIN:-python}
export BUILD_TMP_DIR="$build" DP_VARIANT=${DP_VARIANT:-cuda}
"$root/tools/build/build_cc.sh" --package-c \
	-DPython_EXECUTABLE="$(command -v "$python")" \
	-DPACKAGE_C_RUNTIME_DEPENDENCY_PRE_EXCLUDE_REGEXES="${PACKAGE_C_RUNTIME_DEPENDENCY_PRE_EXCLUDE_REGEXES:-}" \
	-DPACKAGE_C_RUNTIME_DEPENDENCY_POST_EXCLUDE_REGEXES="${PACKAGE_C_RUNTIME_DEPENDENCY_POST_EXCLUDE_REGEXES:-}" \
	"$@"

# Staged dependencies must resolve beside the client library after extraction.
for library in "$package"/lib/*.so*; do
	patchelf --set-rpath '$ORIGIN' "$library"
done

if [[ -f $package/lib/libdeepmd_runtime.so ]]; then
	url=${PYTORCH_RUNTIME_DOWNLOAD_URL:-}
	if [[ -z $url ]]; then
		libtorch_root=$(<"$build/generated/libtorch-root")
		url=$(
			"$python" - "$libtorch_root" <<'PY'
import re
import runpy
import sys
from pathlib import Path
from urllib.parse import quote

root = Path(sys.argv[1]).resolve()
if (root / "version.py").is_file():
    metadata = runpy.run_path(str(root / "version.py"), run_name="torch.version")
    version = metadata["__version__"]
    if "+" not in version and metadata.get("cuda"):
        version += "+cu" + metadata["cuda"].replace(".", "")
elif (root / "build-version").is_file():
    version = (root / "build-version").read_text().strip()
else:
    version = ""

variant = version.partition("+")[2]
if not re.fullmatch(r"cpu|cu[0-9]+", variant):
    raise SystemExit(
        f"Cannot identify a CPU or CUDA LibTorch release in {root}. "
        "Set PYTORCH_RUNTIME_DOWNLOAD_URL for this build."
    )
print(
    f"https://download.pytorch.org/libtorch/{variant}/"
    f"libtorch-shared-with-deps-{quote(version, safe='')}.zip"
)
PY
		)
	fi
	printf '%s\n' "$url" >"$package/libtorch.url"
	install -m 755 "$root/tools/release/download_libtorch.sh" "$package/"
	cat >"$package/README.md" <<EOF_README
# Run a model

Install the matching LibTorch runtime from <$url>.
From this directory, run the following commands.

\`\`\`sh
./download_libtorch.sh
. ./libtorch_env.sh
\`\`\`

Source \`libtorch_env.sh\` in each shell that runs the client.
EOF_README
fi

tar -czf "$build/libdeepmd_c.tar.gz" --exclude=.deepmd-package -C "$build" libdeepmd_c
