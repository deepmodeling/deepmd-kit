# DeepPot-SE training

Use `se_e2_a` for a local model with a separate neighbor capacity for each element. The example in the [training guide](../SKILL.md) is a complete short run. The source checkout also contains `examples/water/se_e2_a/input_torch.json`.

## Choose the neighborhood

Set the cutoff `rcut` in Å for the interactions of interest. Use a smaller `rcut_smth` for the onset of smoothing. Start with `"sel": "auto"` or inspect representative data first.

```bash
dp neighbor-stat -s train -r 6.0 -t O H
```

For a fixed `sel`, use one entry per element in `type_map` order. Choose capacities above the observed maxima and check the denser structures expected at deployment. Small capacities can omit neighbors. Excessive capacities increase memory use.

## Choose the network

The descriptor's `neuron` list controls embedding widths. Keep `axis_neuron` within the final embedding width. With `type_one_side` enabled, center species share the embedding for a given neighbor type. The fitting network maps the atomic features to energies. Evaluate validation errors before increasing either network.

## Optional compression

For this bounded descriptor, the exported program evaluates the original network and stores the tables for conversion. Check the frozen and compressed models on identical inputs. Tabulation needs the minimum neighbor distance. When that statistic is missing, provide the original training input and access to its data.

```bash
dp freeze -c model.ckpt.pt -o model.pte
dp compress -i model.pte -o compressed.pte -t input.json
dp test -m compressed.pte -s test_system -n 30
```

Use a compiled `.pt2` archive for native deployment and validate that archive on the target device.
