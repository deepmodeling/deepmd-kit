# Build a local DeePMD-kit image

Start with a verified Linux x86-64 offline installation for CPython 3.13.
Use a separate directory for each target. The build context must contain
`requirements.txt` with exact versions and hashes, and `wheels/` with
one DeePMD-kit wheel, its matching PyTorch wheel and all dependencies.
Use the CUDA build that matches the host driver and GPU.

From the repository root, set `OFFLINE` to this directory. With the base
image available locally, build and check the installation without a network.

```bash
docker build --network=none -f tools/release/docker/Dockerfile -t deepmd-local "$OFFLINE"
docker run --rm --network=none deepmd-local dp skills list
```

To check GPU access, install the NVIDIA container runtime on the host
and run the following command with the matching image.

```bash
docker run --rm --network=none --gpus all deepmd-local \
    python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
```

Run calculations in a writable volume mounted at `/work`. Freezing and
compiled training may require a compiler and development libraries.
