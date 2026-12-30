# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol v1 reference outputs from commit 90f52c4 on CPU.

The reference stores examples from the upstream dataset at seed 1 and
epoch 1. Pair distances, Gaussian bases, log-softmax and norm penalties
use single precision. The isolated encoder uses double precision.
"""

import unittest

import numpy as np

from deepmd.dpmodel.descriptor.unimol import (
    DescrptUniMol,
    unimol_vocabulary,
)
from deepmd.dpmodel.fitting.unimol_pretrain import (
    UniMolPretrainFitting,
)
from deepmd.dpmodel.nn.unimol import (
    DistanceHead,
    GaussianLayer,
    MaskLMHead,
    NonLinearHead,
    SelfMultiheadAttention,
    TransformerEncoderWithPair,
    coord_update,
)
from deepmd.execution.bindings.unimol import (
    apply_unimol_backbone,
)
from deepmd.train.loss.unimol import (
    UniMolLoss,
)
from deepmd.train.loss.unimol_transform import (
    center_coordinates,
    mask_points,
)

from ...cases.models.unimol import (
    LOSS_TERMS,
    SMALL,
    TYPE_MAP,
    atom_counts,
    corruption_sample,
    load_heads,
    load_reference,
    molecular_inputs,
    reference_weights,
    set_layer_norm,
    set_linear,
)


class UniMolGoldenMixin:
    groups: tuple[str, ...]

    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = load_reference(*cls.groups)
        cls.weights = reference_weights(cls.golden)
        cls.n_real = atom_counts(cls.golden)

    def build_encoder(self) -> TransformerEncoderWithPair:
        enc = TransformerEncoderWithPair(
            encoder_layers=SMALL["layers"],
            embed_dim=SMALL["dim"],
            ffn_embed_dim=SMALL["ffn"],
            attention_heads=SMALL["heads"],
            activation_function="gelu_erf",
        )
        w = self.weights
        set_layer_norm(enc.emb_layer_norm, w, "encoder.emb_layer_norm")
        set_layer_norm(enc.final_layer_norm, w, "encoder.final_layer_norm")
        set_layer_norm(enc.final_head_layer_norm, w, "encoder.final_head_layer_norm")
        for i, layer in enumerate(enc.layers):
            p = f"encoder.layers.{i}."
            set_linear(layer.self_attn.in_proj, w, p + "self_attn.in_proj")
            set_linear(layer.self_attn.out_proj, w, p + "self_attn.out_proj")
            set_layer_norm(layer.self_attn_layer_norm, w, p + "self_attn_layer_norm")
            set_linear(layer.fc1, w, p + "fc1")
            set_linear(layer.fc2, w, p + "fc2")
            set_layer_norm(layer.final_layer_norm, w, p + "final_layer_norm")
        return enc

    def build_descriptor(self) -> DescrptUniMol:
        kwargs = {
            "type_map": list(TYPE_MAP),
            "encoder_layers": SMALL["layers"],
            "encoder_embed_dim": SMALL["dim"],
            "encoder_ffn_embed_dim": SMALL["ffn"],
            "encoder_attention_heads": SMALL["heads"],
            "max_atoms": int(self.n_real.max()) + 1,
            "activation_function": "gelu_erf",
            "virtual_token_position": "origin",
        }
        desc = DescrptUniMol(**kwargs)
        apply_unimol_backbone(desc, self.weights)
        return desc

    def deepmd_inputs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        coord, atype = molecular_inputs(self.golden)
        # Molecular attention only reads the frame and local axes of the list.
        nlist = np.full((*atype.shape, atype.shape[1] - 1), -1, dtype=np.int64)
        return coord, atype, nlist


class TestUniMolTransform(unittest.TestCase):
    """The data-side corruption must reproduce the upstream random stream."""

    def test_frame_transform_matches_upstream(self) -> None:
        vocab = {sym: i for i, sym in enumerate(unimol_vocabulary())}
        specials = [vocab[s] for s in ("[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]")]
        seed, epoch, indices, golden = corruption_sample()
        counts = atom_counts(golden)
        for row, index in enumerate(indices):
            atoms = golden[f"raw/{index}/atoms"]
            conformers = golden[f"raw/{index}/conformers"]
            # The reference pool is already filtered and below the size cap.
            rng = np.random.RandomState(int(hash((seed, epoch, index)) % 1e6))
            clean = center_coordinates(conformers[rng.randint(len(conformers))])
            tokens = np.asarray([vocab[atom] for atom in atoms])
            got = mask_points(
                tokens,
                clean,
                num_types=len(vocab),
                special_indices=specials,
                pad_idx=vocab["[PAD]"],
                mask_idx=vocab["[MASK]"],
                seed=seed,
                epoch=epoch,
                index=index,
            )
            # Labels refer to real atoms, between the BOS and EOS columns.
            sites = slice(1, int(counts[row]) + 1)
            with self.subTest(molecule=index):
                np.testing.assert_array_equal(
                    got["tokens"], golden["input/src_tokens"][row, sites]
                )
                np.testing.assert_array_equal(
                    got["targets"], golden["target/tokens_target"][row, sites]
                )
                np.testing.assert_array_equal(
                    got["coordinates"], golden["input/src_coord"][row, sites]
                )
                np.testing.assert_array_equal(
                    clean, golden["target/coord_target"][row, sites]
                )

    def test_absent_atoms_do_not_change_a_sampled_visit(self) -> None:
        """Padding preserves the centroid, random stream and token order."""
        transform = UniMolLoss(mask_prob=0.5).frame_transform(["C", "H", "[MASK]"])
        atype = np.array([0, 1, 0, 1, 0, 1])
        coord = np.arange(18, dtype=float).reshape(-1, 3)
        compact = transform({"atype": atype, "coord": coord}, 0, draw=(14, 2))
        padded = transform(
            {
                "atype": np.insert(atype, 2, -1),
                "coord": np.insert(coord, 2, np.nan, axis=0),
            },
            0,
            draw=(14, 2),
        )
        self.assertEqual(padded["atype"][2], -1)
        self.assertEqual(padded["unimol_token_target"][2], 0)
        for key in ("atype", "coord", "unimol_coord_target", "unimol_token_target"):
            np.testing.assert_array_equal(
                compact[key], np.delete(padded[key], 2, axis=0)
            )

    def test_mask_count_and_replacements(self) -> None:
        """Each corruption policy predicts exactly six of forty atoms."""
        vocab = {sym: i for i, sym in enumerate(unimol_vocabulary())}
        special = [vocab[s] for s in ("[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]")]
        allowed = sorted(set(vocab.values()) - set(special))
        tokens = np.resize(allowed, 40)
        coords = np.random.default_rng(0).normal(size=(40, 3)).astype(np.float32)
        for leave, random in ((1.0, 0.0), (0.0, 0.0), (0.0, 1.0)):
            result = mask_points(
                tokens,
                coords,
                num_types=len(vocab),
                special_indices=special,
                pad_idx=vocab["[PAD]"],
                mask_idx=vocab["[MASK]"],
                seed=1,
                epoch=1,
                index=0,
                leave_unmasked_prob=leave,
                random_token_prob=random,
            )
            picked = result["targets"] != vocab["[PAD]"]
            assert picked.sum() == 6
            np.testing.assert_array_equal(result["targets"][picked], tokens[picked])
            np.testing.assert_array_equal(result["tokens"][~picked], tokens[~picked])
            moved = np.any(result["coordinates"] != coords, axis=1)
            np.testing.assert_array_equal(moved, picked & (leave == 0))
            replaced = result["tokens"][picked]
            if leave:
                np.testing.assert_array_equal(replaced, tokens[picked])
            elif random:
                assert np.isin(replaced, allowed).all()
                assert np.any(replaced != tokens[picked])
            else:
                np.testing.assert_array_equal(replaced, vocab["[MASK]"])


class TestUniMolEncoder(UniMolGoldenMixin, unittest.TestCase):
    """The backbone, isolated from upstream's fp32 choices."""

    groups = (
        "input/",
        "small_fp64/enc_",
        "small_weights/encoder.",
        "small_weights/gbf",
    )

    def test_scaled_queries_round_trip(self) -> None:
        layer = SelfMultiheadAttention(4, 2, scaling_factor=4, seed=17)
        query = np.arange(12.0).reshape(1, 3, 4) / 12
        bias = np.zeros((2, 3, 3))
        restored = SelfMultiheadAttention.deserialize(layer.serialize())
        for expected, actual in zip(
            layer(query, bias), restored(query, bias), strict=True
        ):
            np.testing.assert_array_equal(actual, expected)

    def test_encoder_matches_upstream_in_fp64(self) -> None:
        enc = self.build_encoder()
        emb = self.golden["small_fp64/enc_in/emb"].astype(np.float64)
        bias = self.golden["small_fp64/enc_in/attn_bias"].astype(np.float64)
        pad = self.golden["small_fp64/enc_in/padding_mask"].astype(np.float64)
        x, pair, delta, x_norm, delta_norm = enc(emb, bias.copy(), pad)
        # Fed upstream's own bias, everything is fp64 end to end.
        np.testing.assert_allclose(
            x, self.golden["small_fp64/enc_out/x"], rtol=1e-11, atol=1e-11
        )
        finite = np.isfinite(self.golden["small_fp64/enc_out/pair_rep"])
        np.testing.assert_allclose(
            np.asarray(pair)[finite],
            self.golden["small_fp64/enc_out/pair_rep"][finite],
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            delta,
            self.golden["small_fp64/enc_out/delta_pair_rep"],
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            float(x_norm),
            float(self.golden["small_fp64/enc_out/x_norm"]),
            rtol=1e-6,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            float(delta_norm),
            float(self.golden["small_fp64/enc_out/delta_pair_norm"]),
            rtol=1e-6,
            atol=1e-8,
        )

    def test_gaussian_basis_and_projection(self) -> None:
        gbf = GaussianLayer(SMALL["k"], SMALL["vocab"] ** 2)
        for key in ("means", "stds", "mul", "bias"):
            getattr(gbf, key).w = self.weights[f"gbf.{key}.weight"].copy()
        proj = NonLinearHead(SMALL["k"], SMALL["heads"], "gelu_erf", hidden=SMALL["k"])
        set_linear(proj.linear1, self.weights, "gbf_proj.linear1")
        set_linear(proj.linear2, self.weights, "gbf_proj.linear2")
        dist = self.golden["input/src_distance"].astype(np.float64)
        bias = proj(gbf(dist, self.golden["input/src_edge_type"]))
        nt = dist.shape[1]
        bias = np.ascontiguousarray(np.transpose(bias, (0, 3, 1, 2))).reshape(
            -1, nt, nt
        )
        # The basis is evaluated in fp32 upstream, so this is one fp32 ulp.
        np.testing.assert_allclose(
            bias, self.golden["small_fp64/enc_in/attn_bias"], rtol=1e-6, atol=1e-6
        )


class TestUniMolNormRegularisers(unittest.TestCase):
    """Check both sides of the norm tolerance and reduction over valid and empty rows."""

    def test_hinge_is_zero_inside_the_tolerance_and_grows_outside(self) -> None:
        from deepmd.dpmodel.nn.unimol.encoder import (
            norm_loss,
        )

        dim = 16
        root = dim**0.5
        unit = np.ones((1, 1, dim)) / root  # norm 1
        # Upstream's tolerance is 1: a norm within 1 of sqrt(dim) costs nothing.
        inside = unit * root
        np.testing.assert_allclose(norm_loss(inside), 0.0, atol=1e-6)
        np.testing.assert_allclose(norm_loss(unit * (root + 0.5)), 0.0, atol=1e-6)
        # Beyond it the cost is the excess, either side.
        np.testing.assert_allclose(norm_loss(unit * (root + 3.0)), 2.0, atol=1e-5)
        np.testing.assert_allclose(norm_loss(unit * (root - 3.0)), 2.0, atol=1e-5)

    def test_masked_mean_ignores_padding_and_survives_an_empty_row(self) -> None:
        from deepmd.dpmodel.nn.unimol.encoder import (
            masked_mean,
        )

        value = np.array([[1.0, 2.0, 99.0], [4.0, 99.0, 99.0]])
        mask = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        # Per row: 1.5 and 4.0, then the mean over rows.
        np.testing.assert_allclose(float(masked_mean(mask, value)), 2.75, atol=1e-12)
        # An all-padding row returns zero rather than dividing by zero, which
        # is what upstream's epsilon in the denominator is for.
        empty = masked_mean(np.zeros((1, 3)), np.ones((1, 3)))
        self.assertTrue(np.isfinite(float(empty)))
        np.testing.assert_allclose(float(empty), 0.0, atol=1e-6)


class TestUniMolHeads(UniMolGoldenMixin, unittest.TestCase):
    """The three pretraining heads."""

    groups = (
        "input/",
        "small_fp64/enc_",
        "small_fp64/model/",
        "small_weights/lm_head.",
        "small_weights/dist_head.",
        "small_weights/pair2coord_proj.",
    )

    def test_heads_match_upstream(self) -> None:
        w = self.golden
        lm = MaskLMHead(SMALL["dim"], SMALL["vocab"], "gelu_erf")
        dist_head = DistanceHead(SMALL["heads"], "gelu_erf")
        p2c = NonLinearHead(SMALL["heads"], 1, "gelu_erf", hidden=SMALL["heads"])
        load_heads(lm, dist_head, p2c, self.weights)

        x = w["small_fp64/enc_out/x"].astype(np.float64)
        pair = w["small_fp64/enc_out/pair_rep"].astype(np.float64)
        pair = np.where(np.isneginf(pair), 0.0, pair)
        np.testing.assert_allclose(
            lm(x, w["input/masked_tokens"]),
            w["small_fp64/model/logits"],
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            dist_head(pair),
            w["small_fp64/model/encoder_distance"],
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            coord_update(
                w["input/src_coord"].astype(np.float64),
                w["small_fp64/enc_out/delta_pair_rep"].astype(np.float64),
                w["small_fp64/enc_in/padding_mask"].astype(np.float64),
                p2c,
            ),
            w["small_fp64/model/encoder_coord"],
            rtol=1e-11,
            atol=1e-11,
        )


class TestUniMolDescriptor(UniMolGoldenMixin, unittest.TestCase):
    """The descriptor, driven through deepmd-shaped inputs."""

    groups = (
        "input/src_coord",
        "small_fp64/enc_out/x",
        "small_weights/encoder.",
        "small_weights/gbf",
        "small_weights/embed_tokens.",
    )

    def test_forward_matches_upstream(self) -> None:
        desc = self.build_descriptor()
        coord, atype, nlist = self.deepmd_inputs()
        # Move padding inside the shorter molecules without permuting real atoms.
        for frame, count in enumerate(self.n_real):
            if count < atype.shape[1]:
                coord[frame, 1:] = np.roll(coord[frame, 1:], 1, axis=0)
                atype[frame, 1:] = np.roll(atype[frame, 1:], 1)
        self.assertTrue(np.any(atype[:, 1] < 0))
        out = desc.forward_tokens(coord, atype, nlist)
        molecular = desc.forward_tokens(coord, atype)
        np.testing.assert_array_equal(molecular["tokens"], out["tokens"])
        np.testing.assert_allclose(molecular["node_ebd"], out["node_ebd"])
        node, rot, g2, h2, sw = desc.call(coord, atype, nlist)
        self.assertEqual(node.shape, (*atype.shape, SMALL["dim"]))
        self.assertEqual((rot, g2, h2, sw), (None, None, None, None))
        ref = self.golden["small_fp64/enc_out/x"].astype(np.float64)
        for f in range(len(self.n_real)):
            n = int(self.n_real[f])
            with self.subTest(molecule=f):
                np.testing.assert_allclose(
                    node[f, atype[f] >= 0],
                    ref[f, 1 : n + 1],
                    rtol=1e-6,
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    out["node_ebd"][f, 1 : n + 1],
                    ref[f, 1 : n + 1],
                    rtol=1e-6,
                    atol=1e-6,
                )
                np.testing.assert_array_equal(
                    out["tokens"][f, : n + 2],
                    self.golden["input/src_tokens"][f, : n + 2],
                )

    def test_rejects_periodic_and_tiny_frames(self) -> None:
        desc = self.build_descriptor()
        coord, atype, nlist = self.deepmd_inputs()
        with self.assertRaisesRegex(ValueError, "every atom to be local"):
            desc.forward_tokens(np.concatenate([coord, coord], axis=1), atype, nlist)
        lonely = np.full_like(nlist[:, :1, :], -1)
        with self.assertRaisesRegex(ValueError, "two real atoms"):
            desc.forward_tokens(coord[:, :1], atype[:, :1], lonely)

    def test_serialize_round_trip(self) -> None:
        desc = self.build_descriptor()
        clone = DescrptUniMol.deserialize(desc.serialize())
        coord, atype, nlist = self.deepmd_inputs()
        np.testing.assert_allclose(
            clone.forward_tokens(coord, atype, nlist)["node_ebd"],
            desc.forward_tokens(coord, atype, nlist)["node_ebd"],
            rtol=1e-14,
            atol=1e-14,
        )


class TestUniMolLoss(UniMolGoldenMixin, unittest.TestCase):
    """The five-term objective."""

    groups = (
        "input/src_coord",
        "target/",
        "small_fp64/loss/",
        "small_weights/",
    )

    def _labels(self, nloc: int, ncol: int) -> dict[str, np.ndarray]:
        nf = len(self.n_real)
        labels = {
            "unimol_token_target": np.zeros((nf, nloc), dtype=np.int64),
            "unimol_coord_target": np.zeros((nf, nloc, 3)),
            "unimol_dist_target": np.zeros((nf, nloc, ncol)),
            "unimol_token_mask": np.zeros((nf, ncol), dtype=np.int64),
        }
        for f in range(nf):
            n = int(self.n_real[f])
            labels["unimol_token_target"][f, :n] = self.golden["target/tokens_target"][
                f, 1 : n + 1
            ]
            labels["unimol_coord_target"][f, :n] = self.golden["target/coord_target"][
                f, 1 : n + 1
            ]
            labels["unimol_dist_target"][f, :n, : n + 2] = self.golden[
                "target/distance_target"
            ][f, 1 : n + 1, : n + 2]
            labels["unimol_token_mask"][f, : n + 2] = 1
        return labels

    def test_terms_match_upstream(self) -> None:
        desc = self.build_descriptor()
        fitting = UniMolPretrainFitting(
            ntypes=len(desc.get_type_map()),
            dim_descrpt=SMALL["dim"],
            n_token=SMALL["vocab"],
            attention_heads=SMALL["heads"],
            max_atoms=desc.max_atoms,
            activation_function="gelu_erf",
        )
        fitting.reinit_exclude([])
        with self.assertRaisesRegex(NotImplementedError, "excluded types"):
            fitting.reinit_exclude([0])
        load_heads(
            fitting.lm_head, fitting.dist_head, fitting.pair2coord_proj, self.weights
        )

        coord, atype, nlist = self.deepmd_inputs()
        pred = fitting(desc.forward_tokens(coord, atype, nlist))
        labels = self._labels(coord.shape[1], fitting.max_atoms + 2)
        total, more = UniMolLoss()(1.0, 0, pred, labels)

        for mine, ref in LOSS_TERMS.items():
            with self.subTest(term=mine):
                np.testing.assert_allclose(
                    float(more[mine]),
                    float(self.golden[f"small_fp64/loss/{ref}"]),
                    rtol=1e-5,
                    atol=1e-8,
                )
        np.testing.assert_allclose(
            float(total),
            float(self.golden["small_fp64/loss/loss_total"]),
            rtol=1e-5,
            atol=1e-8,
        )

    def test_an_empty_selection_stays_finite(self) -> None:
        """Real atoms can have no selected tokens. Masked losses must remain finite."""
        nf, nloc, ncol = 1, 4, 8
        rng = np.random.default_rng(0)
        pred = {
            "token_logits": rng.normal(size=(nf, nloc, SMALL["vocab"])),
            "coord_update": rng.normal(size=(nf, nloc, 3)),
            "pair_dist": rng.normal(size=(nf, nloc, ncol)),
            "x_norm": np.full((nf, nloc, 1), 1.25),
            "delta_pair_norm": np.full((nf, nloc, 1), 2.5),
            "mask": np.ones((nf, nloc), dtype=np.int64),
        }
        labels = {
            "unimol_token_target": np.zeros((nf, nloc), dtype=np.int64),
            "unimol_coord_target": rng.normal(size=(nf, nloc, 3)),
        }
        total, more = UniMolLoss()(1.0, 0, pred, labels)
        self.assertTrue(np.isfinite(float(total)))
        self.assertAlmostEqual(float(more["x_norm_loss"]), 1.25)
        self.assertAlmostEqual(float(more["delta_pair_norm_loss"]), 2.5)
        for name, term in more.items():
            with self.subTest(term=name):
                self.assertTrue(np.isfinite(float(term)))

    def test_derived_labels_match_explicit_ones(self) -> None:
        """Storing the distance target would cost O(natoms^2) per frame.

        The loss derives it, and the token column mask, from the clean
        coordinates and the real-atom mask instead. Both routes must agree.
        """
        nf, nloc = len(self.n_real), int(self.n_real.max())
        ncol = nloc + 2
        rng = np.random.default_rng(0)
        labels = self._labels(nloc, ncol)
        mask = np.zeros((nf, nloc), dtype=np.int64)
        for f in range(nf):
            mask[f, : int(self.n_real[f])] = 1
        pred = {
            "token_logits": rng.normal(size=(nf, nloc, SMALL["vocab"])),
            "coord_update": rng.normal(size=(nf, nloc, 3)),
            "pair_dist": rng.normal(size=(nf, nloc, ncol)),
            "x_norm": np.zeros((nf, nloc, 1)),
            "delta_pair_norm": np.zeros((nf, nloc, 1)),
            "mask": mask,
        }
        explicit, _ = UniMolLoss()(1.0, 0, pred, labels)
        self.assertTrue(np.isfinite(explicit))
        labels["unimol_token_target"][mask == 0] = -1
        labels["unimol_coord_target"][mask == 0] = np.nan
        pred["x_norm"][mask == 0] = np.nan
        derived, _ = UniMolLoss()(
            1.0,
            0,
            pred,
            {
                k: v
                for k, v in labels.items()
                if k not in ("unimol_dist_target", "unimol_token_mask")
            },
        )
        # The upstream distances are stored in float32 before comparison.
        np.testing.assert_allclose(float(derived), float(explicit), rtol=1e-7)
