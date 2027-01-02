# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol predictions, pretraining objectives and molecular batches."""

import io
import os
import tempfile
import unittest
from copy import (
    deepcopy,
)

import numpy as np
import torch
from torch.fx.experimental import _config as symbolic_config

from deepmd import (
    deploy,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.checkpoint.unimol import (
    apply_unimol_backbone,
    descriptor_from_unimol_checkpoint,
    split_unimol_state_dict,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
    UniMolPretrainModel,
)
from deepmd.dpmodel.composition.terms.site import (
    BaseAtomicModel,
)
from deepmd.dpmodel.descriptor.unimol.descriptor import (
    DescrptUniMol,
)
from deepmd.execution import (
    Request,
    Target,
    bind,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.unimol.pretraining import (
    DIST_MEAN,
    DIST_STD,
    UniMolLoss,
)
from deepmd.train.session.input import (
    normalize,
)
from tests.cases.model_inputs.unimol import (
    TYPE_MAP,
)
from tests.python.models.unimol.inputs import (
    LOSS_TERMS,
    SMALL,
    atom_counts,
    load_heads,
    load_reference,
    molecular_inputs,
    reference_weights,
)
from tests.support.execution.tracing import (
    graph_shapes,
    trace_graph,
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
    def reference(cls, nloc: int, single_precision_basis: bool) -> UniMolPretrainModel:
        """Load the upstream backbone and attach all three pretraining heads."""
        config = normalize(cls.config(nloc, single_precision_basis))["model"]
        model = build(config).cpu().eval()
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
            build(normalize(config)["model"])
        # Token logits are indexed by vocabulary position. Hydrogen occupies
        # column eight, irrespective of its position in the model type map.
        head.update(dist_head=False, n_token=8)
        options = {"masked_coord_loss": 0, "masked_dist_loss": 0}
        model = build(normalize(config)["model"])
        with self.assertRaisesRegex(ValueError, "n_token"):
            UniMolLoss.from_config(model, 1e-3, **options)
        head["n_token"] = 9
        model = build(normalize(config)["model"])
        UniMolLoss.from_config(model, 1e-3, **options)

    def test_optional_distance_head(self) -> None:
        config = self.config(8)
        config["model"]["fitting_net"]["dist_head"] = False
        model = build(normalize(config)["model"])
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
        model = build(normalize(config)["model"])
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
                build(normalize(config)["model"])

    def test_the_norm_regularisers_ignore_the_padding(self) -> None:
        """Only real rows contribute to the two norm penalties."""
        coord, atype = self.inputs()
        model = self.build_torch_model(coord.shape[1])
        names = ("x_norm", "delta_pair_norm")
        evaluate = bind(model, Request(names), Target(coord.device))
        padded = evaluate(AtomicFrames(coord, atype))
        for i, types in enumerate(atype):
            real = types >= 0
            single = evaluate(AtomicFrames(coord[i, real], types[real]))
            for name in names:
                self.assertEqual(padded[name].shape, (len(coord), 1))
                torch.testing.assert_close(padded[name][i], single[name][0])

        objective = UniMolLoss(
            masked_token_loss=0, masked_coord_loss=0, masked_dist_loss=0
        )
        self.assertEqual(objective.required_outputs, set(names))
        x = torch.tensor([[1.25], [torch.nan]])
        prediction = {"x_norm": x, "delta_pair_norm": 2 * x}
        labels = {"frame_mask": torch.tensor([True, False])}
        _, terms = objective(1.0, 0, prediction, labels)
        self.assertAlmostEqual(float(terms["x_norm_loss"]), 1.25)
        self.assertAlmostEqual(float(terms["delta_pair_norm_loss"]), 2.5)

    def test_atomic_outputs_with_padding(self) -> None:
        """The molecular graph and complete token sequence retain the same rows."""
        coord, atype = self.inputs()
        # The distance head predicts the padding columns within a sequence.
        # Only columns beyond the input width plus BOS and EOS are zero-filled.
        coord = torch.nn.functional.pad(coord, (0, 0, 0, 1), value=torch.nan)
        atype = torch.nn.functional.pad(atype, (0, 1), value=-1)
        nloc = coord.shape[1]
        source = self.reference(nloc, single_precision_basis=False)
        model = BaseModel.deserialize(source.serialize()).cpu().eval()
        names = tuple(model.output_specs)
        evaluate = bind(
            model, Request(names, features=("descriptor",)), Target(coord.device)
        )
        result = evaluate(AtomicFrames(coord, atype))
        ret = result.outputs
        atomic = (
            BaseAtomicModel.deserialize(source.atomic_model.serialize()).cpu().eval()
        )
        self.assertEqual(atomic.max_frame_size(), nloc)
        prediction = atomic.forward_common_atomic(
            coord, atype, atype.new_empty((*atype.shape, 0))
        )
        real = atype >= 0
        torch.testing.assert_close(prediction.pop("mask").bool(), real)
        descriptor, fitting = source.get_descriptor(), source.get_fitting_net()
        backbone = descriptor.forward_tokens(coord, atype)
        reference = fitting(backbone)
        torch.testing.assert_close(
            result.features["descriptor"][real], backbone["node_ebd"][:, 1:-1][real]
        )
        for key, values in reference.items():
            with self.subTest(output=key):
                torch.testing.assert_close(ret[key], prediction[key])
                if key in ("x_norm", "delta_pair_norm"):
                    torch.testing.assert_close(ret[key], values)
                else:
                    torch.testing.assert_close(ret.valid(key), real)
                    torch.testing.assert_close(
                        ret[key], torch.where(real[..., None], values, 0.0)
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
        ret = forward_graph(model, coord, atype)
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

    def test_kept_oxygen_has_a_complete_distance_target(self) -> None:
        """The O row includes both markers, C and the diagonal despite a vacant slot."""
        config = self.config(3)
        config["model"]["type_map"] = ["C", "O", "[MASK]"]
        config["model"]["descriptor"]["max_seq_len"] = 4
        config["model"]["fitting_net"]["max_atoms"] = 2
        model = build(normalize(config)["model"]).cpu().eval()
        objective = UniMolLoss.from_config(
            model, 1e-3, mask_prob=0.5, leave_unmasked_prob=1.0, random_token_prob=0.0
        )
        transform = objective.frame_transform(model.get_type_map())
        clean = np.array([[0.0, 0.0, 0.0], [np.nan] * 3, [2.0, 0.0, 0.0]])
        frame = transform({"coord": clean, "atype": [0, -1, 1]}, 0, draw=(0,))
        np.testing.assert_array_equal(frame["atype"], [0, -1, 1])
        np.testing.assert_array_equal(frame["unimol_token_target"], [0, 0, 6])
        labels = {
            key: torch.from_numpy(frame[key])[None]
            for key in ("unimol_token_target", "unimol_coord_target")
        }
        names = tuple(model.output_specs)
        evaluate = bind(
            model,
            Request(names, parameter_gradients=names),
            Target(torch.device("cpu")),
        )
        outputs = evaluate(
            AtomicFrames(
                torch.from_numpy(frame["coord"]), torch.from_numpy(frame["atype"])
            )
        )
        prediction = {**outputs, "mask": outputs.valid("pair_dist")}
        total, metrics = objective(1e-3, 3, prediction, labels)
        pair = outputs["pair_dist"]
        distances = pair.new_tensor([1.0, 2.0, 0.0, 1.0])
        expected = torch.nn.functional.smooth_l1_loss(
            pair[0, 2], (distances - DIST_MEAN) / DIST_STD
        )
        torch.testing.assert_close(metrics["dist_loss"], expected)
        grad = torch.autograd.grad(total, outputs["token_logits"])[0]
        assert grad[0, 2, 6] < 0 and not torch.count_nonzero(grad[0, :2])

        # The attention sequence must fit even without a distance target.
        no_distance = UniMolLoss.from_config(model, 1e-3, masked_dist_loss=0)
        transform = no_distance.frame_transform(model.get_type_map())
        with self.assertRaisesRegex(ValueError, "max_seq_len"):
            transform({"coord": np.zeros((3, 3)), "atype": [0, 1, 0]}, 1)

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
        single = forward_graph(model, coord[:1], atype[:1])
        loss, expected = objective(
            1.0, nloc, single, {key: value[:1] for key, value in labels.items()}
        )
        expected_grad = torch.autograd.grad(loss, coord)[0]
        self.assertGreater(expected_grad[0].abs().max(), 0)
        prediction = forward_graph(model, coord, atype)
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
        model = build(normalize(config)["model"]).cpu()
        quiet = build(normalize(other)["model"]).cpu()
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
        padded = forward_graph(model, coord.flatten(1), atype)
        flat = forward_graph(model, coord[valid], atype[valid], n_node=counts)
        torch.testing.assert_close(flat["n_node"], counts)
        for name, value in padded.items():
            with self.subTest(output=name):
                reference = (
                    value if name in ("x_norm", "delta_pair_norm") else value[valid]
                )
                torch.testing.assert_close(flat[name], reference)

    def test_molecular_graph_trace(self) -> None:
        """A single graph accepts both limits of the padded token axis."""
        model = self.build_torch_model(5).to(default_device())
        coord, atype = self.inputs()
        coord, atype = (
            coord[:, :5].to(default_device()),
            atype[:, :5].to(default_device()),
        )
        atype[1, 1] = -1
        # Trace between the two limits so that the distance head pads
        # the token columns by a symbolic amount, including zero.
        batch = build_batch_graph(
            model, "dense", coord[:, :4], atype[:, :4], None, None
        )
        sample = GraphInputs.from_graph(
            batch.graph, batch.atype, n_local=batch.graph.n_node
        )
        with symbolic_config.patch(backed_size_oblivious=True), io.BytesIO() as stream:
            program = torch.export.export(
                trace_graph(model, sample),
                sample.tensor_args(magnetic=False),
                dynamic_shapes=graph_shapes(sample, max_seq_len=5),
                strict=False,
                prefer_deferred_runtime_asserts_over_guards=True,
            )
            torch.export.save(program, stream)
            stream.seek(0)
            loaded = torch.export.load(stream).module()
        for frames, width in ((2, 5), (1, 2)):
            with self.subTest(frames=frames, width=width):
                xyz, types = coord[:frames, :width], atype[:frames, :width]
                batch = build_batch_graph(model, "dense", xyz, types, None, None)
                inputs = GraphInputs.from_graph(
                    batch.graph, batch.atype, n_local=batch.graph.n_node
                )
                actual = batch.restore(
                    loaded(*inputs.tensor_args(magnetic=False)),
                    model.translated_output_def(),
                    width,
                )
                torch.testing.assert_close(
                    actual, forward_graph(model, xyz, types), rtol=1e-10, atol=1e-10
                )

    def test_molecular_export(self) -> None:
        """Limit the real atom count while preserving padding and frame outputs."""
        model = self.build_torch_model(5).to(default_device())
        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = os.path.join(directory, "model.pt2")
        deploy.freeze(model, path)
        coord, atype = self.inputs()
        coord = torch.nn.functional.pad(coord[:, :5].to(default_device()), (0, 0, 0, 1))
        atype = torch.nn.functional.pad(
            atype[:, :5].to(default_device()), (0, 1), value=-1
        )
        atype[1, 1] = -1
        with infer.open_session(path) as session:
            assert session.type_map == tuple(model.get_type_map())
            evaluate = session.prepare(outputs=tuple(model.output_specs))
            for count, width in ((2, 5), (1, 2), (2, 6)):
                with self.subTest(frames=count, width=width):
                    xyz, types = coord[:count, :width], atype[:count, :width]
                    actual = evaluate(AtomicFrames(xyz, types))
                    expected = forward_graph(model, xyz, types)
                    real = expected.pop("mask").bool()
                    for name in ("token_logits", "coord_update", "pair_dist"):
                        torch.testing.assert_close(actual.valid(name), real)
                    # Gaussian basis values and norm reductions use float32.
                    eps = torch.finfo(torch.float32).eps
                    torch.testing.assert_close(
                        dict(actual), expected, rtol=eps, atol=eps
                    )
            with self.assertRaisesRegex(ValueError, "5 real atoms"):
                evaluate(AtomicFrames(coord[:1], torch.zeros_like(atype[:1])))

    def test_molecular_input_limits(self) -> None:
        """Periodic systems and frames with fewer than two atoms are unsupported."""
        coord, atype = self.inputs()
        model = self.build_torch_model(coord.shape[1])
        box = torch.eye(3, dtype=coord.dtype).reshape(1, 9) * 20.0
        with self.assertRaisesRegex(ValueError, "periodic"):
            forward_graph(model, coord[:1], atype[:1], box)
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
        model = build(normalize(config)["model"]).eval()
        device = next(model.parameters()).device
        coord = torch.tensor(
            [[[0.4, 0.0, 0.2], [1.1, 1.0, 0.5], [0.0, 0.0, -0.8]]],
            dtype=torch.float64,
            device=device,
        )
        atype = torch.tensor([[0, 1, 2]], device=device)
        pred = forward_graph(model, coord, atype, do_atomic_virial=True)
        torch.testing.assert_close(pred["atom_virial"].sum(1), pred["virial"])
        torch.testing.assert_close(
            forward_graph(model, coord, atype)["virial"], pred["virial"]
        )
        padded = forward_graph(
            model,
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
        plus = forward_graph(model, coord + delta, atype)
        minus = forward_graph(model, coord - delta, atype)
        derivative = ((minus["energy"] - plus["energy"]) / (2 * eps)).squeeze()
        assert derivative.abs() > 1e-6
        for value in (pred["force"][0, 1, 2], pred["virial"][0, 7]):
            torch.testing.assert_close(value, derivative, atol=1e-8, rtol=1e-6)

    def test_gradients_flow(self) -> None:
        coord, atype = self.inputs()
        model = self.build_torch_model(coord.shape[1])
        request = Request(
            ("token_logits", "pair_dist"), parameter_gradients=("token_logits",)
        )
        evaluate = bind(model, request, Target(coord.device))
        ret = evaluate(AtomicFrames(coord, atype))
        assert not ret["pair_dist"].requires_grad
        ret["token_logits"].sum().backward()
        assert model.get_fitting_net().dist_head.dense.w.grad is None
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
                {**self.weights, "something.unexpected": torch.zeros(1)}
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
            torch.save({"model": self.weights}, path)
            descriptor = descriptor_from_unimol_checkpoint(path, **options).cpu()
        self.assertFalse(descriptor.training)
        fc = descriptor.encoder.layers[0].fc1
        for actual, expected in (
            (descriptor.embed_tokens.w, self.weights["embed_tokens.weight"]),
            (descriptor.gbf.mul.w, self.weights["gbf.mul.weight"]),
            (fc.w, self.weights["encoder.layers.0.fc1.weight"].T),
            (fc.b, self.weights["encoder.layers.0.fc1.bias"]),
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        incomplete = dict(self.backbone)
        del incomplete["gbf_proj.linear2.bias"]
        with self.assertRaisesRegex(ValueError, "gbf_proj.linear2.bias"):
            apply_unimol_backbone(descriptor, incomplete)
        for key, value in (
            ("encoder.extra.weight", torch.ones(1)),
            ("embed_tokens_typo", torch.ones(1)),
            (
                "encoder.final_layer_norm.bias",
                descriptor.encoder.final_layer_norm.b.to_sparse(),
            ),
            (
                "encoder.final_layer_norm.bias",
                descriptor.encoder.final_layer_norm.b.to(torch.complex128),
            ),
        ):
            malformed = {**self.backbone, key: value}
            malformed["embed_tokens.weight"] = descriptor.embed_tokens.w + 1
            with self.assertRaisesRegex(ValueError, key):
                apply_unimol_backbone(descriptor, malformed)
            torch.testing.assert_close(
                descriptor.embed_tokens.w,
                self.weights["embed_tokens.weight"],
                rtol=0,
                atol=0,
            )
        tokens = descriptor.vocabulary.copy()
        tokens[4], tokens[5] = tokens[5], tokens[4]
        for override, message in (
            ({"type_map_tokens": tokens}, "token order"),
            ({"encoder_attention_heads": SMALL["heads"] * 2}, "gbf_proj.linear2"),
            ({"encoder_layers": SMALL["layers"] + 1}, "encoder layers"),
            ({"encoder_embed_dim": SMALL["dim"] * 2}, "expects"),
        ):
            wrong = DescrptUniMol(**{**options, **override})
            with self.assertRaisesRegex(ValueError, message):
                apply_unimol_backbone(wrong, self.backbone)
