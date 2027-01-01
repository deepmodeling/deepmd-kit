# Find licenses, citations and acknowledgments

Use the Python environment that ran the calculation. From outside the
source tree, run this code to locate the bibliography and licenses
in that installation. It reads the installation record without
starting a calculation or contacting a server.

```python
from importlib.metadata import distribution

dist = distribution("deepmd-kit")
print(dist.version)
print(dist.locate_file("deepmd/CITATIONS.bib"))
for item in dist.files or ():
    if ".dist-info/licenses/" in str(item):
        print(dist.locate_file(item))
```

DeePMD-kit is distributed under the GNU Lesser General Public License,
version 3 or later. Read `LICENSE` and the third-party notices, including
`json.LICENSE` for nlohmann/json. An SDK installation places these files
in `share/deepmd/`.

## Cite the calculation

Report the software version separately from the publications. Use the
BibTeX entries for the methods, models and approximations used by your
task. The software papers have keys `Wang_ComputPhysCommun_2018_v228_p178`,
`Zeng_JChemPhys_2023_v159_p054801` and `Zeng_JChemTheoryComput_2025_v21_p4375`.
For the water example, check `Li_2026_DPA4C` or `Li_2026_DPA4` according
to the model. Cite the sources of your data and pretrained weights too.

The NLH screening table contains modified material. DeePMD-kit refits
the [reference data](https://doi.org/10.5281/zenodo.14172633) of
K. Nordlund, G. Hobler and S. Lehtola (v1.0, 2024,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
See `Nordlund_PhysRevA_2025_v111_p32818` and its erratum
`Nordlund_PhysRevA_2025_v112_p59901` in the bibliography.

## Examples and guides

The water quick start uses the first two frames of
`examples/datasets/water/train/0/set.000` with coordinates wrapped
into the periodic cell. The methane teaching materials credit the authors
of the [Bohrium Getting Started Guide](https://nb.bohrium.dp.tech/detail/52879961357)
(© 2024, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)).
The distillation exercise adapts course material from the University of
Science and Technology of China.

The workflows originated in
[Computational Chemistry Agent Skills](https://github.com/jinzhezenggroup/computational-chemistry-agent-skills),
described by Mingwei Ding and colleagues in
[Automating Computational Chemistry Workflows via OpenClaw and Domain-Specific Skills](https://doi.org/10.1021/acs.jctc.6c00622).
Zhang ZiXuan designed the DeepModeling logo. Members of the DeepModeling
mailing list contributed to discussions and project decisions.
