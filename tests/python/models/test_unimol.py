# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol predictions, pretraining objectives and molecular batches."""

import os
import tempfile
import unittest
from copy import (
    deepcopy,
)

import numpy as np
import torch

from deepmd.config.factory import get_model as reference_model
from deepmd.config.input import (
    normalize,
)
from deepmd.dpmodel.descriptor.unimol import DescrptUniMol as DescrptUniMolDP
from deepmd.dpmodel.model import BaseModel as ReferenceModel
from deepmd.execution.bindings.atomic_model import (
    BaseAtomicModel,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
    UniMolPretrainModel,
)
from deepmd.execution.bindings.unimol import (
    apply_unimol_backbone,
    descriptor_from_unimol_checkpoint,
    split_unimol_state_dict,
)
from deepmd.execution.programs.archive import (
    load_pte,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.serialization import (
    export_model_record,
)
from deepmd.train.loss.unimol import (
    UniMolLoss,
)

from ...cases.models.unimol import (
    LOSS_TERMS,
    SMALL,
    TYPE_MAP,
    atom_counts,
    load_heads,
    load_reference,
    molecular_inputs,
    reference_weights,
)
from ..export.export_helpers import (
    check_graph_program,
)


class TestUniMolTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = load_reference(
            "input/src_coord",
            "target/tokens_target",
            "target/coord_target",
            "small_fp64/loss/",
            "small_weights/",
        )
        cls.weights = reference_weights(cls.golden)
        cls.backbone, cls.heads = split_unimol_state_dict(cls.weights)
        cls.n_real = atom_counts(cls.golden)
        cls.default_size = int(cls.n_real.max())
        cls.default_record = cls.reference(cls.default_size, True).serialize()

    def inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        coord, atype = molecular_inputs(self.golden)
        return torch.from_numpy(coord), torch.from_numpy(atype)

    @classmethod
    def config(cls, nloc: int, single_precision_basis: bool = True) -> dict:
        return {
            "model": {
                "type_map": list(TYPE_MAP),
                "descriptor": {
                    "type": "unimol",
                    "encoder_layers": SMALL["layers"],
                    "encoder_embed_dim": SMALL["dim"],
                    "encoder_ffn_embed_dim": SMALL["ffn"],
                    "encoder_attention_heads": SMALL["heads"],
                    "max_atoms": nloc,
                    "virtual_token_position": "origin",
                    "single_precision_basis": single_precision_basis,
                    "precision": "float64",
                },
                "fitting_net": {
                    "type": "unimol_pretrain",
                    "n_token": SMALL["vocab"],
                    "attention_heads": SMALL["heads"],
                    "max_atoms": nloc,
                    "precision": "float64",
                },
            },
            "learning_rate": {"type": "exp", "start_lr": 1e-4, "stop_lr": 1e-6},
            "loss": {"type": "unimol"},
            "training": {
                "training_data": {"systems": ["x"]},
                "numb_steps": 1,
                "seed": 1,
            },
        }

    @classmethod
    def reference(cls, nloc: int, single_precision_basis: bool) -> ReferenceModel:
        """Load the upstream backbone and attach all three pretraining heads."""
        config = normalize(cls.config(nloc, single_precision_basis))["model"]
        model = reference_model(config)
        apply_unimol_backbone(model.get_descriptor(), cls.backbone)
        fitting = model.get_fitting_net()
        load_heads(
            fitting.lm_head, fitting.dist_head, fitting.pair2coord_proj, cls.heads
        )
        return model

    def build_torch_model(
        self, nloc: int, single_precision_basis: bool = True
    ) -> UniMolPretrainModel:
        # Deserialization isolates parameters and training flags across cases.
        record = (
            self.default_record
            if nloc == self.default_size and single_precision_basis
            else (self.reference(nloc, single_precision_basis).serialize())
        )
        return BaseModel.deserialize(record).cpu().eval()

    def test_enabled_head_dimensions(self) -> None:
        config = self.config(8)
        config["model"]["type_map"] = ["H", "O", "[MASK]"]
        head = config["model"]["fitting_net"]
        head.update(attention_heads=SMALL["heads"] + 1, coord_head=False)
        with self.assertRaisesRegex(ValueError, "attention_heads"):
            get_model(normalize(config)["model"])
        # Token logits are indexed by vocabulary position. Hydrogen occupies
        # column eight, irrespective of its position in the model type map.
        head.update(dist_head=False, n_token=8)
        options = {"masked_coord_loss": 0, "masked_dist_loss": 0}
        model = get_model(normalize(config)["model"])
        with self.assertRaisesRegex(ValueError, "n_token"):
            UniMolLoss.from_config(model, 1e-3, **options)
        head["n_token"] = 9
        model = get_model(normalize(config)["model"])
        UniMolLoss.from_config(model, 1e-3, **options)

    def test_optional_distance_head(self) -> None:
        config = self.config(8)
        config["model"]["fitting_net"]["dist_head"] = False
        model = get_model(normalize(config)["model"])
        with self.assertRaisesRegex(ValueError, "pair_dist.*dist_head"):
            UniMolLoss.from_config(model, 1e-3)
        objective = UniMolLoss.from_config(model, 1e-3, masked_dist_loss=0)
        self.assertNotIn("pair_dist", objective.required_outputs)
        self.assertNotIn("dist_loss", objective.training_metrics)

    def test_a_non_default_precision_runs(self) -> None:
        """A single-precision head must accept activations cast by the backbone."""
        coord, atype = self.inputs()
        config = self.config(coord.shape[1])
        for part in ("descriptor", "fitting_net"):
            config["model"][part]["precision"] = "float32"
        model = get_model(normalize(config)["model"])
        model.eval()
        self.assertIsInstance(model, UniMolPretrainModel)
        self.assertEqual(
            set(model.translated_output_def()),
            {
                "coord_update",
                "delta_pair_norm",
                "mask",
                "pair_dist",
                "token_logits",
                "x_norm",
            },
        )
        device = next(model.parameters()).device
        out = forward_graph(model, coord.to(device), atype.to(device))
        for name in ("token_logits", "coord_update", "pair_dist"):
            with self.subTest(output=name):
                self.assertTrue(torch.isfinite(out[name]).all())

    def test_virtual_token_position(self) -> None:
        """The pretraining targets place virtual tokens at the origin."""
        for explicit in (False, True):
            config = self.config(8)
            descriptor = config["model"]["descriptor"]
            if explicit:
                descriptor["virtual_token_position"] = "centroid"
            else:
                del descriptor["virtual_token_position"]
            with self.assertRaisesRegex(ValueError, "virtual_token_position='origin'"):
                get_model(normalize(config)["model"])

    def test_the_norm_regularisers_ignore_the_padding(self) -> None:
        """Only real rows contribute to the two norm penalties."""
        coord, atype = self.inputs()
        nloc = coord.shape[1]
        model = self.build_torch_model(nloc)
        out = forward_graph(model, coord, atype)
        mask = out["mask"]
        torch.testing.assert_close(mask.bool(), atype >= 0)
        assert torch.any(mask == 0)
        for name in ("x_norm", "delta_pair_norm"):
            rows = out[name].detach().reshape_as(mask)
            assert not torch.count_nonzero(rows[mask == 0])
            # Inference reports the same batch mean on every real row.
            values = rows[mask.bool()]
            torch.testing.assert_close(
                values, values[0].expand_as(values), rtol=0, atol=0
            )

        objective = UniMolLoss(
            masked_token_loss=0, masked_coord_loss=0, masked_dist_loss=0
        )
        mask = torch.tensor([[1, 0, 1], [1, 1, 0]])
        x = torch.tensor([1.25, 3.0])
        for values in (x, x[:, None, None] * mask[..., None]):
            prediction = {"mask": mask, "x_norm": values, "delta_pair_norm": 2 * values}
            labels = {"frame_mask": torch.tensor([True, False])}
            _, terms = objective(1.0, 0, prediction, labels)
            self.assertAlmostEqual(float(terms["x_norm_loss"]), 1.25)
            self.assertAlmostEqual(float(terms["delta_pair_norm_loss"]), 2.5)

    def test_matches_the_array_api_implementation(self) -> None:
        """With a double-precision basis the two readers agree on each output."""
        coord, atype = self.inputs()
        # The distance head predicts the padding columns within a sequence.
        # Only columns beyond the input width plus BOS and EOS are zero-filled.
        coord = torch.nn.functional.pad(coord, (0, 0, 0, 1), value=torch.nan)
        atype = torch.nn.functional.pad(atype, (0, 1), value=-1)
        nloc = coord.shape[1]
        source = self.reference(nloc, single_precision_basis=False)
        model = BaseModel.deserialize(source.serialize()).cpu().eval()
        ret = model(coord, atype)
        atomic = (
            BaseAtomicModel.deserialize(source.atomic_model.serialize()).cpu().eval()
        )
        self.assertEqual(atomic.max_frame_size(), nloc)
        prediction = atomic.forward_common_atomic(
            coord, atype, atype.new_empty((*atype.shape, 0))
        )
        for key, value in prediction.items():
            torch.testing.assert_close(value, ret[key])
        descriptor, fitting = source.get_descriptor(), source.get_fitting_net()
        reference = fitting(descriptor.forward_tokens(coord.numpy(), atype.numpy()))
        real = (atype >= 0).numpy()

        for key in ("token_logits", "coord_update", "pair_dist"):
            with self.subTest(output=key):
                np.testing.assert_allclose(
                    ret[key].detach().cpu().numpy(),
                    np.where(real[..., None], reference[key], 0.0),
                    rtol=1e-12,
                    atol=1e-12,
                )
        # The two regularisers are evaluated in fp32, because upstream
        # evaluates them there, so the two backends round the last place
        # differently.
        for key in ("x_norm", "delta_pair_norm"):
            with self.subTest(output=key):
                np.testing.assert_allclose(
                    ret[key].detach().cpu().numpy(),
                    np.where(real[..., None], reference[key], 0.0),
                    rtol=1e-6,
                    atol=1e-8,
                )

    def test_basis_precision_affects_token_logits(self) -> None:
        """Switching Gaussian basis precision changes logits within tolerance."""
        coord, atype = self.inputs()
        nloc = coord.shape[1]
        exact = self.build_torch_model(nloc, single_precision_basis=False)
        upstream_like = self.build_torch_model(nloc, single_precision_basis=True)
        a = forward_graph(exact, coord, atype)["token_logits"].detach()
        b = forward_graph(upstream_like, coord, atype)["token_logits"].detach()
        gap = (a - b).abs().max() / a.abs().max()
        self.assertLess(gap, 1e-5)
        self.assertGreater(gap, 1e-12)

    def test_objective_matches_upstream(self) -> None:
        coord, atype = self.inputs()
        nloc = coord.shape[1]
        model = self.build_torch_model(nloc)
        atoms = slice(1, nloc + 1)
        labels = {
            "unimol_token_target": torch.tensor(
                self.golden["target/tokens_target"][:, atoms], dtype=torch.int64
            ),
            "unimol_coord_target": torch.tensor(
                self.golden["target/coord_target"][:, atoms], dtype=torch.float64
            ),
        }
        coord[atype < 0] = torch.nan
        # Atom rows follow the input order. Distance columns index the compact
        # sequence even when padding separates two atoms in the same molecule.
        frame = int(self.n_real.argmin())
        gap = nloc - int(self.n_real[frame])
        self.assertGreater(gap, 0)
        for rows in (coord, atype, *labels.values()):
            rows[frame, 1:] = rows[frame, 1:].roll(gap, dims=0)
        ret = model(coord, atype)
        labels = {k: v.to(ret["token_logits"].device) for k, v in labels.items()}

        total, more = UniMolLoss()(1.0, 0, ret, labels)
        for mine, ref in LOSS_TERMS.items():
            with self.subTest(term=mine):
                np.testing.assert_allclose(
                    float(more[mine].detach()),
                    float(self.golden[f"small_fp64/loss/{ref}"]),
                    rtol=1e-5,
                    atol=1e-8,
                )
        np.testing.assert_allclose(
            float(total.detach()),
            float(self.golden["small_fp64/loss/loss_total"]),
            rtol=1e-5,
            atol=1e-8,
        )

    def test_masked_frame_matches_single_molecule(self) -> None:
        """An excluded molecule contributes neither penalties nor gradients."""
        coord, atype = self.inputs()
        nloc = coord.shape[1]
        model = self.build_torch_model(nloc)
        coord.requires_grad_()
        labels = {
            "unimol_token_target": torch.tensor(
                self.golden["target/tokens_target"][:, 1 : nloc + 1], dtype=torch.int64
            ),
            "unimol_coord_target": torch.tensor(
                self.golden["target/coord_target"][:, 1 : nloc + 1], dtype=torch.float64
            ),
        }
        objective = UniMolLoss.from_config(model, 1e-3)
        single = model(coord[:1], atype[:1])
        loss, expected = objective(
            1.0, nloc, single, {key: value[:1] for key, value in labels.items()}
        )
        expected_grad = torch.autograd.grad(loss, coord)[0]
        self.assertGreater(expected_grad[0].abs().max(), 0)
        prediction = model(coord, atype)
        for include in (True, False):
            labels["frame_mask"] = (torch.arange(len(coord)) == 0) & include
            total, observed = objective(1.0, nloc, prediction, labels)
            grad = torch.autograd.grad(total, coord, retain_graph=include)[0]
            torch.testing.assert_close(grad, expected_grad * include)
            for name, value in expected.items():
                torch.testing.assert_close(observed[name], value * include)

    def test_half_precision_geometry_losses(self) -> None:
        """Compute coordinate and distance errors before casting gradients to FP16."""
        objective = UniMolLoss(
            masked_token_loss=0,
            masked_coord_loss=1,
            masked_dist_loss=1,
            x_norm_loss=0,
            delta_pair_repr_norm_loss=0,
        )
        target = torch.tensor(
            [[[-40000.0, 0.0, 0.0], [40000.0, 0.0, 0.0]]], dtype=torch.float16
        )
        for explicit in (True, False):
            values = []
            for dtype in (torch.float32, torch.float16):
                coord = (-target).to(dtype).requires_grad_()
                pair = torch.zeros(1, 2, 258, dtype=dtype, requires_grad=True)
                mask = torch.ones(1, 2, dtype=torch.int64)
                pred = {"coord_update": coord, "mask": mask, "pair_dist": pair}
                labels = {
                    "unimol_token_target": mask,
                    "unimol_coord_target": target.to(dtype),
                }
                if explicit:
                    labels["unimol_dist_target"] = torch.full_like(pair, 40000.0)
                total, terms = objective(1.0, 2, pred, labels)
                gradients = torch.autograd.grad(total, (coord, pair))
                values.append((terms, [g.half() for g in gradients]))
            torch.testing.assert_close(*values)

    def test_dropout_is_active_only_in_training(self) -> None:
        """Shared weights retain each task's dropout rates and training mode."""
        coord, atype = self.inputs()
        config = self.config(coord.shape[1])
        config["model"]["descriptor"]["activation_dropout"] = 0.1
        other = deepcopy(config)
        other["model"]["descriptor"].update(
            dropout=0.0, emb_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0
        )
        model = get_model(normalize(config)["model"]).cpu()
        quiet = get_model(normalize(other)["model"]).cpu()
        model.load_state_dict(self.build_torch_model(coord.shape[1]).state_dict())
        quiet.load_state_dict(model.state_dict())
        owner = model.get_descriptor()
        replica = quiet.get_descriptor()
        replica.share_params(owner, shared_level=0)
        for name, parameter in owner.named_parameters():
            assert replica.get_parameter(name) is parameter

        def predict(task: UniMolPretrainModel) -> torch.Tensor:
            return forward_graph(task, coord, atype)["token_logits"].detach().clone()

        with torch.random.fork_rng():
            model.eval()
            first = predict(model)
            torch.testing.assert_close(predict(model), first, rtol=0, atol=0)
            model.train()
            torch.manual_seed(0)
            a = predict(model)
            torch.manual_seed(1)
            b = predict(model)
            assert not torch.allclose(a, b)
            model.eval()
            quiet.train()
            assert replica.encoder.training and not owner.encoder.training
            torch.manual_seed(0)
            c = predict(quiet)
            torch.manual_seed(1)
            d = predict(quiet)
            torch.testing.assert_close(c, d, rtol=0, atol=0)
            torch.testing.assert_close(c, first, rtol=0, atol=0)

    def test_molecular_batches(self) -> None:
        """Physical rows keep their order and their own molecule's token columns."""
        coord, atype = self.inputs()
        model = self.build_torch_model(coord.shape[1])
        valid = atype >= 0
        counts = valid.sum(dim=1)
        padded = model(coord.flatten(1), atype)
        flat = forward_graph(model, coord[valid], atype[valid], n_node=counts)
        torch.testing.assert_close(flat["n_node"], counts)
        for name, value in padded.items():
            with self.subTest(output=name):
                torch.testing.assert_close(flat[name], value[valid])

    def test_molecular_export(self) -> None:
        """One program accepts padded batches and both sequence length limits."""
        model = self.build_torch_model(5).to(DEVICE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.pte")
            export_model_record(path, {"model": model.serialize()})
            program, records = load_pte(path)
        loaded = program.module()
        coord, atype = self.inputs()
        coord, atype = coord[:, :5].to(DEVICE), atype[:, :5].to(DEVICE)
        atype[1, 1] = -1
        for frames, width in ((2, 5), (1, 2)):
            with self.subTest(frames=frames, width=width):
                check_graph_program(
                    model,
                    loaded,
                    records.metadata,
                    coord[:frames, :width],
                    atype[:frames, :width],
                )

    def test_molecular_input_limits(self) -> None:
        """Periodic systems and frames with fewer than two atoms are unsupported."""
        coord, atype = self.inputs()
        model = self.build_torch_model(coord.shape[1])
        box = torch.eye(3, dtype=coord.dtype).reshape(1, 9) * 20.0
        with self.assertRaisesRegex(ValueError, "periodic"):
            model(coord[:1], atype[:1], box)
        with self.assertRaisesRegex(ValueError, "periodic"):
            forward_graph(model, coord[:1], atype[:1], box)
        for size in (0, 1):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, "2 real atoms"),
            ):
                forward_graph(model, coord[:1, :size], atype[:1, :size])

    def test_coordinate_derivatives(self) -> None:
        """Self pairs and coincident virtual tokens have zero distance derivatives."""
        config = self.config(4, single_precision_basis=False)
        config["model"]["descriptor"]["seed"] = 1
        config["model"]["fitting_net"] = {
            "type": "ener",
            "neuron": [8],
            "precision": "float64",
            "seed": 2,
        }
        model = get_model(normalize(config)["model"]).eval()
        device = next(model.parameters()).device
        coord = torch.tensor(
            [[[0.4, 0.0, 0.2], [1.1, 1.0, 0.5], [0.0, 0.0, -0.8]]],
            dtype=torch.float64,
            device=device,
        )
        atype = torch.tensor([[0, 1, 2]], device=device)
        pred = model(coord, atype, do_atomic_virial=True)
        torch.testing.assert_close(pred["atom_virial"].sum(1), pred["virial"])
        torch.testing.assert_close(model(coord, atype)["virial"], pred["virial"])
        padded = model(
            torch.nn.functional.pad(coord, (0, 0, 0, 1), value=torch.nan),
            torch.nn.functional.pad(atype, (0, 1), value=-1),
            do_atomic_virial=True,
        )
        torch.testing.assert_close(padded["virial"], pred["virial"])
        for name in ("force", "atom_virial"):
            torch.testing.assert_close(
                padded[name], torch.nn.functional.pad(pred[name], (0, 0, 0, 1))
            )
        eps = 1e-5
        # Only atom 1 has nonzero y, so a zy shear moves it along z by eps.
        delta = torch.zeros_like(coord)
        delta[..., 2] = eps * coord[..., 1]
        plus = model(coord + delta, atype)
        minus = model(coord - delta, atype)
        derivative = ((minus["energy"] - plus["energy"]) / (2 * eps)).squeeze()
        assert derivative.abs() > 1e-6
        for value in (pred["force"][0, 1, 2], pred["virial"][0, 7]):
            torch.testing.assert_close(value, derivative, atol=1e-8, rtol=1e-6)

    def test_gradients_flow(self) -> None:
        coord, atype = self.inputs()
        model = self.build_torch_model(coord.shape[1])
        ret = forward_graph(model, coord, atype)
        ret["token_logits"].sum().backward()
        named = dict(model.named_parameters())
        for group in ("embed_tokens", "gbf", "encoder.layers.0"):
            prefix = f"atomic_model.descriptor.{group}."
            registered = {
                name: param
                for name, param in named.items()
                if name.startswith(prefix) and param.requires_grad
            }
            assert registered, group
            for name, param in registered.items():
                with self.subTest(parameter=name):
                    assert param.grad is not None, name
                    assert torch.count_nonzero(param.grad), name

    def test_upstream_checkpoint(self) -> None:
        """Lookups retain row order and linear projections transpose on import."""
        with self.assertRaisesRegex(ValueError, "unexpected"):
            split_unimol_state_dict(
                {**self.weights, "something.unexpected": np.zeros(1)}
            )
        options = {
            "type_map": list(TYPE_MAP),
            "encoder_layers": SMALL["layers"],
            "encoder_embed_dim": SMALL["dim"],
            "encoder_ffn_embed_dim": SMALL["ffn"],
            "encoder_attention_heads": SMALL["heads"],
            "max_atoms": 16,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "weights.pt")
            torch.save(
                {"model": {k: torch.from_numpy(v) for k, v in self.weights.items()}},
                path,
            )
            descriptor = descriptor_from_unimol_checkpoint(path, **options)
        np.testing.assert_array_equal(
            descriptor.embed_tokens.w, self.weights["embed_tokens.weight"]
        )
        np.testing.assert_array_equal(
            descriptor.gbf.mul.w, self.weights["gbf.mul.weight"]
        )
        fc = descriptor.encoder.layers[0].fc1
        np.testing.assert_array_equal(
            fc.w, self.weights["encoder.layers.0.fc1.weight"].T
        )
        np.testing.assert_array_equal(fc.b, self.weights["encoder.layers.0.fc1.bias"])
        incomplete = dict(self.backbone)
        del incomplete["gbf_proj.linear2.bias"]
        with self.assertRaisesRegex(ValueError, "gbf_proj.linear2.bias"):
            apply_unimol_backbone(descriptor, incomplete)
        for key, value in (
            ("encoder.extra.weight", np.ones(1)),
            ("embed_tokens_typo", np.ones(1)),
            (
                "encoder.final_layer_norm.bias",
                descriptor.encoder.final_layer_norm.b.astype(np.complex128),
            ),
        ):
            malformed = {**self.backbone, key: value}
            malformed["embed_tokens.weight"] = descriptor.embed_tokens.w + 1
            with self.assertRaisesRegex(ValueError, key):
                apply_unimol_backbone(descriptor, malformed)
            np.testing.assert_array_equal(
                descriptor.embed_tokens.w, self.weights["embed_tokens.weight"]
            )
        tokens = descriptor.vocabulary.copy()
        tokens[4], tokens[5] = tokens[5], tokens[4]
        for override, message in (
            ({"type_map_tokens": tokens}, "token order"),
            ({"encoder_attention_heads": SMALL["heads"] * 2}, "gbf_proj.linear2"),
            ({"encoder_layers": SMALL["layers"] + 1}, "encoder layers"),
            ({"encoder_embed_dim": SMALL["dim"] * 2}, "expects"),
        ):
            wrong = DescrptUniMolDP(**{**options, **override})
            with self.assertRaisesRegex(ValueError, message):
                apply_unimol_backbone(wrong, self.backbone)
