# SPDX-License-Identifier: LGPL-3.0-or-later
"""This module ensures input in the examples directory
could pass the argument checking.
"""

import unittest
from pathlib import (
    Path,
)

from deepmd.common import (
    j_loader,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.model_preset import (
    expand_model_preset,
)

from ..pt.test_multitask import (
    preprocess_shared_params,
)

p_examples = Path(__file__).parent.parent.parent.parent / "examples"

input_files = (
    p_examples / "water" / "se_e2_a" / "input.json",
    p_examples / "water" / "se_e2_r" / "input.json",
    p_examples / "water" / "se_e3" / "input.json",
    p_examples / "water" / "se_e2_a_tebd" / "input.json",
    p_examples / "water" / "se_e2_a_mixed_prec" / "input.json",
    p_examples / "water" / "se_atten" / "input.json",
    p_examples / "water" / "se_atten_compressible" / "input.json",
    p_examples / "water" / "se_atten_dpa1_compat" / "input.json",
    p_examples / "water" / "zbl" / "input.json",
    p_examples / "water" / "hybrid" / "input.json",
    p_examples / "water" / "dplr" / "train" / "dw.json",
    p_examples / "water" / "dplr" / "train" / "ener.json",
    p_examples / "water" / "d3" / "input_pt.json",
    p_examples / "water" / "linear" / "input.json",
    p_examples / "water" / "linear" / "input_pt.json",
    p_examples / "nopbc" / "train" / "input.json",
    p_examples / "water_tensor" / "dipole" / "dipole_input.json",
    p_examples / "water_tensor" / "polar" / "polar_input.json",
    p_examples / "water_tensor" / "dipole" / "dipole_input_torch.json",
    p_examples / "water_tensor" / "polar" / "polar_input_torch.json",
    p_examples / "fparam" / "train" / "input.json",
    p_examples / "fparam" / "train" / "input_aparam.json",
    p_examples / "zinc_protein" / "zinc_se_a_mask.json",
    p_examples / "dos" / "train" / "input.json",
    p_examples / "dos" / "train" / "input_torch.json",
    p_examples / "spin" / "se_e2_a" / "input_tf.json",
    p_examples / "spin" / "se_e2_a" / "input_torch.json",
    p_examples / "spin" / "dpa4" / "input.json",
    p_examples / "spin" / "dpa4c" / "input.json",
    p_examples / "dprc" / "normal" / "input.json",
    p_examples / "dprc" / "pairwise" / "input.json",
    p_examples / "dprc" / "generalized_force" / "input.json",
    p_examples / "water" / "se_e2_a" / "input_torch.json",
    p_examples / "water" / "se_atten" / "input_torch.json",
    p_examples / "water" / "dpa2" / "input_torch_small.json",
    p_examples / "water" / "dpa2" / "input_torch_medium.json",
    p_examples / "water" / "dpa2" / "input_torch_large.json",
    p_examples / "water" / "dpa2" / "input_torch_compressible.json",
    p_examples / "water" / "dpa3" / "input_torch.json",
    p_examples / "water" / "dpa3" / "input_torch_dynamic.json",
    p_examples / "water" / "dpa4" / "input.json",
    p_examples / "water" / "dpa4" / "input_preset.json",
    p_examples / "water" / "dpa4" / "input_dpa45.json",
    p_examples / "water" / "dpa4" / "input_dpa45_physmuon.json",
    p_examples / "water" / "dpa4" / "input_e0.json",
    p_examples / "water" / "dpa4" / "input-zbl.json",
    p_examples / "water" / "dpa4" / "lmp" / "input.json",
    p_examples / "water" / "dpa4c" / "input.json",
    p_examples / "water" / "dpa4c" / "input-zbl.json",
    p_examples / "property" / "train" / "input_torch.json",
    p_examples / "water" / "se_e3_tebd" / "input_torch.json",
    p_examples / "hessian" / "single_task" / "input.json",
    p_examples / "water" / "se_e2_a" / "input_torch_num_epoch.json",
    p_examples / "lmdb_downsample_data" / "input_lmdb.json",
    p_examples / "density" / "dpa2" / "input.json",
    p_examples / "density" / "dpa3" / "input.json",
)

input_files_multi = (
    p_examples / "water_multi_task" / "pytorch_example" / "input_torch.json",
    p_examples / "water_multi_task" / "pytorch_example" / "input_torch_sharefit.json",
    p_examples / "water_multi_task" / "pytorch_example" / "input_torch_with_alias.json",
    p_examples / "hessian" / "multi_task" / "input.json",
    p_examples / "water" / "dpa4" / "input_multitask.json",
    p_examples / "water" / "dpa4" / "input_multitask_preset.json",
    p_examples / "water" / "dpa4" / "input_multitask_e0.json",
    p_examples / "water" / "dpa4" / "input_dpa45_moe_multitask.json",
    p_examples
    / "water_multi_task"
    / "pytorch_example"
    / "input_torch_num_epoch_dict.json",
)


class TestExamples(unittest.TestCase):
    def test_arguments(self) -> None:
        for fn in input_files + input_files_multi:
            multi_task = fn in input_files_multi
            fn = str(fn)
            with self.subTest(fn=fn):
                jdata = j_loader(fn)
                jdata["model"] = expand_model_preset(jdata["model"])
                if multi_task:
                    jdata["model"], _ = preprocess_shared_params(jdata["model"])
                normalize(jdata, multi_task=multi_task)

    def test_arguments_pt_expt(self) -> None:
        """The same configurations, through the PyTorch-Exportable path.

        That backend does not cascade top-level ``model`` options into the
        branches, which the pt one does, so a multi-task example can be valid
        for pt and rejected here. ``test_arguments`` uses pt's preprocessing and
        cannot see it.
        """
        from deepmd.pt_expt.utils.multi_task import (
            preprocess_shared_params as preprocess_shared_params_pt_expt,
        )

        for fn in input_files + input_files_multi:
            multi_task = fn in input_files_multi
            fn = str(fn)
            with self.subTest(fn=fn):
                jdata = j_loader(fn)
                jdata["model"] = expand_model_preset(jdata["model"])
                if multi_task:
                    jdata["model"], _ = preprocess_shared_params_pt_expt(jdata["model"])
                normalize(jdata, multi_task=multi_task)

    def test_tf32_says_what_pt_expt_will_do(self) -> None:
        """Schema acceptance is not the same as taking effect.

        The PyTorch-Exportable backend reads ``training.enable_tf32`` and
        ignores the model-level key, which belongs to pt. An example that sets
        the branch-level one alone passes every schema check and then trains
        with TF32 off while saying it is on.
        """
        from deepmd.pt_expt.utils.multi_task import (
            preprocess_shared_params as preprocess_shared_params_pt_expt,
        )

        for fn in input_files_multi:
            jdata = j_loader(str(fn))
            jdata["model"] = expand_model_preset(jdata["model"])
            jdata["model"], _ = preprocess_shared_params_pt_expt(jdata["model"])
            jdata = normalize(jdata, multi_task=True)
            advertised = {
                branch["enable_tf32"]
                for branch in jdata["model"]["model_dict"].values()
                if "enable_tf32" in branch
            }
            if not advertised:
                continue
            with self.subTest(fn=str(fn)):
                self.assertEqual(
                    len(advertised), 1, "branches disagree about enable_tf32"
                )
                self.assertEqual(
                    bool(jdata["training"].get("enable_tf32", False)),
                    advertised.pop(),
                )

    def test_data_paths_exist(self) -> None:
        """Each example's data ``systems`` must resolve relative to the example's
        own directory, so the example is runnable from that directory.
        """
        for fn in input_files:
            training = j_loader(str(fn)).get("training", {})
            for key in ("training_data", "validation_data"):
                data = training.get(key)
                if not isinstance(data, dict):
                    continue
                systems = data.get("systems")
                if systems is None:
                    continue
                if isinstance(systems, str):
                    systems = [systems]
                for system in systems:
                    with self.subTest(fn=str(fn), key=key, system=system):
                        self.assertTrue(
                            (fn.parent / system).exists(),
                            f"{system!r} in {fn} does not resolve relative to "
                            f"the example directory {fn.parent}",
                        )
