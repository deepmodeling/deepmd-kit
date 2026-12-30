# Use the SDK plugin with the same Torch installation as the Python tests.
root=$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")
export PATH="${root}/.venv/bin:${PATH}"
site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
export LAMMPS_PLUGIN_PATH="${root}/dp/lib/deepmd_lmp"
export LD_LIBRARY_PATH="${root}/dp/lib:${site_packages}/torch/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
