# Connect a third-party application

Record the exact host, adapter and DeePMD-kit versions, the compiler
and the device. Check which model format and interface the adapter
calls. The external projects below maintain their own integrations.
Verify a specific combination before using it for production.

## Applications that call the native library

For an external dynamics engine such as Generative MD, check the
[neighbor list](/skills/deepmd-simulation/references/sdk.md#supply-an-external-neighbor-list),
[spatial domain protocol](/skills/deepmd-simulation/references/sdk.md#evaluate-a-spatial-domain)
and [buffer lifetimes](/skills/deepmd-simulation/references/sdk.md#reuse-buffers).
The adapter coordinates frame inputs across ranks before submission.
Test this by changing a valid frame condition on one rank only. The
adapter should reject the step everywhere before any rank enters the
model. Repeat a valid step after swapping owners with equal row counts
and compare forces by atom identity. Include an empty rank in the group.

For [GROMACS](https://github.com/HuXioAn/gromacs/tree/deepmd-oneModel),
[OpenMM](https://github.com/JingHuangLab/openmm_deepmd_plugin),
[Amber](https://ambermd.org/Manuals.php),
[CP2K](https://manual.cp2k.org/trunk/methods/machine_learning/deepmd.html)
or [ABACUS](https://abacus.deepmodeling.com/en/latest/advanced/install.html#build-with-deepmd-kit),
check that the adapter supports the installed public C ABI and the
requested deployment entry. A host linked to a different interface
may need source changes before recompilation.

1. Build the adapter against the [installed SDK](/skills/deepmd-install/references/native.md)
   using `DeePMD::c` and the public C header or C++ wrapper. Reconfigure
   and rebuild when changing SDKs or the host ABI. Confirm the loaded
   SDK build ID and LibTorch build in the actual job.
1. Use a `.pt2` program prepared for that runtime, device, precision,
   neighbor layout and set of outputs. Check the ordered element names
   and any per-frame or per-atom conditions. Convert positions and
   cell vectors to Å. Preserve the atom IDs through packing, local
   reordering and ghost exchange.
1. Request the needed quantities by name. Keep input storage valid until
   completion, check output validity and copy borrowed results before
   release. Return forces to the original atom order. Convert energy in
   eV, force in eV/Å and virial in eV into the host units. A host
   expecting gradients needs the negative force. For tensile-positive
   stress, use the negative symmetric virial divided by cell volume.
1. Compare a fixed configuration to a Python prediction with the same
   model and conditions. Check each component, repeat after permuting
   atoms and compare one rank with multiple ranks if the adapter
   partitions the system. Count each global contribution once.

The [native water clients](../inference/cxx.md) give a C and C++ check
with a three-atom H–O–H input. In hybrid calculations, verify which
interactions the host retains and which the model supplies. For
example, check the atom groups in a [GROMACS hybrid simulation](https://arxiv.org/abs/2602.02234)
or the correction region in the [Amber DPRc examples](https://gitlab.com/RutgersLBSR/AmberDPRc/)
{cite:p}`Zeng_JChemTheoryComput_2021_v17_p6993`.

## Applications that run commands

For [DP-GEN](https://github.com/deepmodeling/dpgen)
{cite:p}`Zhang_ComputPhysCommun_2020_v253_p107206`,
[MLatom](https://aitomistic.com/mlatom/_modules/mlatom/interfaces/dpmd_interface.html)
or a local workflow manager, check the exact executable, version,
arguments, working directory, output names and parser together.
Repeat on each execution host. Use JSON for training inputs, a `.pt`
checkpoint for source prediction or further training, and `dp freeze`
to prepare a deployment program when required.

For a parser check, start in a [water example](../examples/quickstart/README.md)
that has both checkpoints. Use unused output prefixes.

```sh
dp --version &&
dp show model.ckpt-2.pt --json &&
dp test -m model.ckpt-2.pt -s datasets/water/tiny -d client &&
dp model-devi -m model.ckpt-1.pt model.ckpt-2.pt -s datasets/water/tiny -o client_devi.out
```

Reject nonzero exit statuses before reading results. Read the named
columns and units in the [test detail files](/skills/deepmd-predict/references/held-out-evaluation.md).
`client.e.out` has two frame rows and `client.f.out` has 384 atom rows
for this example. Join by source, frame and atom slot. Distinguish
missing observations from invalid predictions and from rows excluded
from comparison. Avoid parsing rounded log messages.

Model deviation measures disagreement between models. Read the file
header and verify step numbering, output units and row counts before
selecting frames. A relative virial deviation uses the root mean square
Frobenius distance of the per-atom virials from their mean, divided by
the Frobenius norm of that mean plus a positive level in eV/atom. The
result is dimensionless. Recalibrate selection thresholds on representative
trajectories when changing from a component-wise statistic. Check the
corresponding online output separately if the workflow uses LAMMPS.
