# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol predictions, molecular batches and reproducible training."""

import os
import shutil
import tempfile
import unittest

import numpy as np
import torch

from deepmd.config.factory import get_model as reference_model
from deepmd.config.input import (
    normalize,
)
from deepmd.dpmodel.descriptor.unimol import (
    UNIMOL_ELEMENTS,
)
from deepmd.dpmodel.descriptor.unimol import DescrptUniMol as DescrptUniMolDP
from deepmd.dpmodel.descriptor.unimol import (
    unimol_vocabulary,
)
from deepmd.dpmodel.model import BaseModel as ReferenceModel
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
    UniMolPretrainModel,
)
from deepmd.execution.bindings.unimol import (
    apply_unimol_backbone,
    split_unimol_state_dict,
)
from deepmd.execution.graph import (
    forward_graph,
)
from deepmd.execution.programs.archive import (
    load_pte,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.serialization import (
    deserialize_to_file,
)
from deepmd.train.loss.unimol import (
    UniMolLoss,
)

from ...cases.paths import (
    REFERENCE,
)
from ..export.export_helpers import (
    check_graph_program,
)

GOLDEN = REFERENCE / "unimol_v1_golden.npz"
SMALL = {"layers": 2, "dim": 32, "ffn": 64, "heads": 4, "vocab": 31}


class TestUniMolTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with np.load(GOLDEN) as archive:
            cls.golden = {
                key: archive[key]
                for key in archive
                if key.startswith(
                    ("input/", "target/", "small_fp64/loss/", "small_weights/")
                )
            }
        cls.weights = {
            key.removeprefix("small_weights/"): value
            for key, value in cls.golden.items()
            if key.startswith("small_weights/")
        }
        cls.backbone, cls.heads = split_unimol_state_dict(cls.weights)
        cls.n_real = (cls.golden["input/src_tokens"] != 0).sum(axis=1) - 2
        cls.type_map = [*UNIMOL_ELEMENTS, "[MASK]"]
        cls.default_size = int(cls.n_real.max())
        cls.default_record = cls.reference(cls.default_size, True).serialize()

    def inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        vocab = unimol_vocabulary()
        type_of = {sym: i for i, sym in enumerate(self.type_map)}
        src_tokens = self.golden["input/src_tokens"]
        src_coord = self.golden["input/src_coord"].astype(np.float64)
        nf, nloc = len(self.n_real), int(self.n_real.max())
        coord = np.zeros((nf, nloc, 3))
        atype = np.full((nf, nloc), -1, dtype=np.int64)
        for f in range(nf):
            n = int(self.n_real[f])
            coord[f, :n] = src_coord[f, 1 : n + 1]
            atype[f, :n] = [type_of[vocab[t]] for t in src_tokens[f, 1 : n + 1]]
        return torch.as_tensor(coord), torch.as_tensor(atype)

    @classmethod
    def config(cls, nloc: int, single_precision_basis: bool = True) -> dict:
        return {
            "model": {
                "type_map": cls.type_map,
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
        for head in ("lm_head", "dist_head", "pair2coord_proj"):
            group = getattr(fitting, head)
            layers = (
                ("linear1", "linear2")
                if head == "pair2coord_proj"
                else ("dense", "layer_norm", "out_proj")
            )
            for name in layers:
                layer = getattr(group, name)
                key = (
                    "lm_head"
                    if (head, name) == ("lm_head", "out_proj")
                    else f"{head}.{name}"
                )
                weight = cls.heads[f"{key}.weight"]
                layer.w = np.ascontiguousarray(weight.T)
                if layer.b is not None:
                    layer.b = cls.heads[f"{key}.bias"].copy()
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
        """Padding must not dilute the nonzero pair-norm penalty."""
        coord, atype = self.inputs()
        nloc = coord.shape[1]
        model = self.build_torch_model(nloc)
        out = forward_graph(model, coord, atype)
        mask = out["mask"]
        torch.testing.assert_close(mask.bool(), atype >= 0)
        value = out["delta_pair_norm"].detach()

        short = [f for f in range(mask.shape[0]) if int(mask[f].sum()) < nloc]
        # the batch has to actually contain a padded frame, or this proves nothing
        self.assertTrue(short, "fixture carries no padded frame")

        for frame in short:
            with self.subTest(frame=frame):
                n_real = int(mask[frame].sum())
                rows = value[frame].reshape(nloc)
                self.assertTrue(bool((rows[mask[frame] == 0] == 0).all()))
                masked_mean = float(rows[mask[frame] == 1].mean())
                unmasked_mean = float(rows.mean())
                # every real row carries the same scalar, so the masked mean is
                # that scalar
                self.assertAlmostEqual(
                    float(rows[mask[frame] == 1][0]), masked_mean, places=10
                )
                # and the unmasked one is it diluted by exactly the padding
                self.assertAlmostEqual(
                    unmasked_mean, masked_mean * n_real / nloc, places=6
                )
                self.assertLess(unmasked_mean, masked_mean)

    def test_matches_the_array_api_implementation(self) -> None:
        """Same weights, same numbers, once the fp32 basis is out of the way.

        Upstream evaluates the Gaussian basis in fp32, and NumPy and Torch round
        that last place differently, which is worth about 2e-8 relative on the
        node representation. Turning that off isolates the two implementations
        from each other, and then they agree to fp64 rounding.
        """
        coord, atype = self.inputs()
        # The distance head predicts the padding columns within a sequence.
        # Only columns beyond the input width plus BOS and EOS are zero-filled.
        coord = torch.nn.functional.pad(coord, (0, 0, 0, 1), value=torch.nan)
        atype = torch.nn.functional.pad(atype, (0, 1), value=-1)
        nloc = coord.shape[1]
        source = self.reference(nloc, single_precision_basis=False)
        model = BaseModel.deserialize(source.serialize()).cpu().eval()
        ret = model(coord, atype)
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

    def test_single_precision_basis_costs_one_fp32_place(self) -> None:
        """With upstream's fp32 basis the two backends part company measurably.

        The gap is one fp32 unit in the last place in the basis, amplified by
        the stack. It is recorded here so that the looser tolerance elsewhere
        has a stated cause rather than being tuned until tests pass.
        """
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
        expected = {
            "token_loss": "loss_token",
            "coord_loss": "loss_coord",
            "dist_loss": "loss_dist",
            "x_norm_loss": "loss_x_norm",
            "delta_pair_norm_loss": "loss_delta_pair_norm",
        }
        for mine, ref in expected.items():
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

    def test_dropout_is_active_only_in_training(self) -> None:
        """Shared weights retain each task's dropout rates and training mode."""
        coord, atype = self.inputs()
        model = self.build_torch_model(coord.shape[1])
        model.eval()
        first = forward_graph(model, coord, atype)["token_logits"].detach().clone()
        second = forward_graph(model, coord, atype)["token_logits"].detach()
        torch.testing.assert_close(first, second, rtol=0, atol=0)

        model.train()
        torch.manual_seed(0)
        a = forward_graph(model, coord, atype)["token_logits"].detach()
        torch.manual_seed(1)
        b = forward_graph(model, coord, atype)["token_logits"].detach()
        self.assertFalse(bool(torch.allclose(a, b)))
        model.eval()

        # The rates are what drive it: with every rate at zero, training mode
        # is deterministic again. Without this, a single hard-coded dropout
        # call would satisfy the test above.
        quiet = self.build_torch_model(coord.shape[1])
        for module in (
            quiet.atomic_model.descriptor,
            quiet.atomic_model.descriptor.encoder,
        ):
            for attr in (
                "dropout",
                "emb_dropout",
                "attention_dropout",
                "activation_dropout",
            ):
                if hasattr(module, attr):
                    setattr(module, attr, 0.0)
        for layer in quiet.atomic_model.descriptor.encoder.layers:
            layer.dropout = 0.0
            layer.attention_dropout = 0.0
            layer.activation_dropout = 0.0
            layer.self_attn.dropout = 0.0
        owner = model.get_descriptor()
        replica = quiet.get_descriptor()
        replica.share_params(owner, shared_level=0)
        for name, parameter in owner.named_parameters():
            assert replica.get_parameter(name) is parameter
        quiet.train()
        assert not owner.encoder.training
        torch.manual_seed(0)
        c = forward_graph(quiet, coord, atype)["token_logits"].detach()
        torch.manual_seed(1)
        d = forward_graph(quiet, coord, atype)["token_logits"].detach()
        torch.testing.assert_close(c, d, rtol=0, atol=0)
        quiet.eval()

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
            deserialize_to_file(path, {"model": model.serialize()})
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
        for value in (pred["force"][0, 1, 2], pred["virial"][0, 7]):
            torch.testing.assert_close(value, derivative, atol=1e-8, rtol=1e-6)

    def test_gradients_flow(self) -> None:
        coord, atype = self.inputs()
        model = self.build_torch_model(coord.shape[1])
        ret = forward_graph(model, coord, atype)
        ret["token_logits"].sum().backward()
        named = dict(model.named_parameters())
        # The heads alone would satisfy "some parameter has a gradient", so the
        # backbone is named explicitly: the embedding, the distance basis and
        # the first block all have to be reached.
        backbone = [
            name
            for name in named
            if "embed_tokens" in name or ".gbf." in name or "layers.0." in name
        ]
        self.assertGreater(len(backbone), 5)
        for name in backbone:
            with self.subTest(parameter=name):
                grad = named[name].grad
                self.assertIsNotNone(grad, f"{name} received no gradient")
                self.assertTrue(
                    bool(torch.any(grad != 0)), f"{name} got a zero gradient"
                )

    def test_upstream_checkpoint(self) -> None:
        """Lookups retain row order and linear projections transpose on import."""
        with self.assertRaisesRegex(ValueError, "unexpected"):
            split_unimol_state_dict(
                {**self.weights, "something.unexpected": np.zeros(1)}
            )
        options = {
            "type_map": self.type_map,
            "encoder_layers": SMALL["layers"],
            "encoder_embed_dim": SMALL["dim"],
            "encoder_ffn_embed_dim": SMALL["ffn"],
            "encoder_attention_heads": SMALL["heads"],
            "max_atoms": 16,
        }
        descriptor = DescrptUniMolDP(**options)
        apply_unimol_backbone(descriptor, self.backbone)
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
        for override, message in (
            ({"encoder_layers": SMALL["layers"] + 1}, "encoder layers"),
            ({"encoder_embed_dim": SMALL["dim"] * 2}, "expects"),
        ):
            wrong = DescrptUniMolDP(**{**options, **override})
            with self.assertRaisesRegex(ValueError, message):
                apply_unimol_backbone(wrong, self.backbone)


class TestUniMolTraining(unittest.TestCase):
    """Training on converted molecular data with random masking and dropout."""

    @classmethod
    def setUpClass(cls) -> None:
        import pickle

        import lmdb

        from deepmd.data.lmdb.unimol import (
            convert_unimol_lmdb,
        )

        cls.tmp = tempfile.mkdtemp()
        cls.type_map = [*UNIMOL_ELEMENTS, "[MASK]"]
        rng = np.random.default_rng(0)
        molecules = [
            {
                "atoms": ["C", "N", "O", "H", "C", "H"],
                "coordinates": [rng.normal(size=(6, 3)).astype(np.float32) * 2.0],
                "smi": "CNOC",
            }
            for _ in range(8)
        ]
        src = os.path.join(cls.tmp, "mol.lmdb")
        env = lmdb.open(src, subdir=False, map_size=1 << 24)
        with env.begin(write=True) as txn:
            for i, mol in enumerate(molecules):
                txn.put(f"{i}".encode(), pickle.dumps(mol))
        env.close()
        cls.data = os.path.join(cls.tmp, "converted")
        convert_unimol_lmdb(src, cls.data, type_map=cls.type_map, map_size=1 << 24)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_restart_reproduces_masking_and_dropout(self) -> None:
        """The same visits and dropout draws produce the same optimizer updates."""
        from deepmd.train.workflow import (
            get_trainer,
        )

        config = {
            "model": {
                "type_map": self.type_map,
                "descriptor": {
                    "type": "unimol",
                    "encoder_layers": 1,
                    "encoder_embed_dim": 16,
                    "encoder_ffn_embed_dim": 32,
                    "encoder_attention_heads": 2,
                    "max_atoms": 16,
                    "virtual_token_position": "origin",
                    "seed": 1,
                },
                "fitting_net": {
                    "type": "unimol_pretrain",
                    "attention_heads": 2,
                    "max_atoms": 16,
                    "seed": 1,
                },
            },
            "learning_rate": {"type": "exp", "start_lr": 1e-3, "stop_lr": 1e-4},
            "loss": {"type": "unimol", "mask_prob": 0.5},
            "training": {
                "training_data": {"systems": self.data, "batch_size": 2},
                "validation_data": {"systems": self.data, "batch_size": 2},
                "numb_steps": 4,
                "seed": 1,
                "disp_freq": 10,
                "save_freq": 2,
                "enable_ema": True,
                "disp_file": os.path.join(self.tmp, "lcurve.out"),
                "save_ckpt": os.path.join(self.tmp, "model.ckpt"),
            },
        }
        from deepmd.config.compat import (
            update_deepmd_input,
        )

        config = normalize(update_deepmd_input(config, warning=False))
        trainer = get_trainer(config)
        task = trainer.tasks["Default"]
        self.assertEqual(type(task.model).__name__, "UniMolPretrainModel")
        # Both readers visit the same molecules with independent masks.
        train = task.training_data.get_batch()
        valid = task.validation_data.get_batch()
        np.testing.assert_array_equal(
            train["unimol_coord_target"], valid["unimol_coord_target"]
        )
        self.assertFalse(
            np.array_equal(train["unimol_token_target"], valid["unimol_token_target"])
        )
        trainer.run()

        config["training"]["disp_freq"] = 1
        resumed = get_trainer(
            config, restart_model=os.path.join(self.tmp, "model.ckpt-2.pt")
        )
        resumed.run()
        for expected, actual in zip(
            task.model.parameters(),
            resumed.tasks["Default"].model.parameters(),
            strict=True,
        ):
            torch.testing.assert_close(expected.grad, actual.grad)
            torch.testing.assert_close(expected, actual)
        torch.testing.assert_close(
            trainer.model_ema.state_dict(), resumed.model_ema.state_dict()
        )


if __name__ == "__main__":
    unittest.main()
