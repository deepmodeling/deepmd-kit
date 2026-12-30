# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import torch

from deepmd.pt.utils import (
    env,
)
from deepmd.pt_expt.runtime.cxx_op import (
    ENABLE_CUSTOMIZED_OP,
)

from ..consistent.common import (
    parameterized,
)
from .tabulate_test_utils import (
    assert_forward_and_backward,
    assert_second_order_backward_matches_finite_difference,
    make_se_a_inputs,
)


@parameterized((torch.float64, torch.float32))
@unittest.skipIf(not ENABLE_CUSTOMIZED_OP, "PyTorch customized OPs are not built")
class TestTabulateFusionSeAttenOp(unittest.TestCase):
    def setUp(self) -> None:
        (dtype,) = self.param
        self.prec = 1e-10 if dtype == torch.float64 else 1e-5
        (
            self.table_tensor,
            self.table_info_tensor,
            self.em_x_tensor,
            self.em_tensor,
        ) = make_se_a_inputs(dtype)
        self.two_embed_tensor = torch.tensor(
            [
                0.41783850884461693,
                0.06917892522383784,
                0.07309949640440838,
                0.57828038123179,
                0.30460107001129133,
                0.0641857998132136,
                0.016519028000859692,
                0.46818914782665344,
                0.7524658161955905,
                0.7366050152276675,
                0.5442923017739666,
                0.6984532784508917,
                0.8794579292532613,
                0.933333068809702,
                0.052557248156142045,
                0.3158695444821408,
                0.6104896498153188,
                0.3190616402773879,
                0.39327308944220873,
                0.9555810861515368,
                0.45845946239660273,
                0.2836952640436372,
                0.7129235830370116,
                0.21678811087765415,
                0.8589385334305147,
                0.8664288996198418,
                0.2392088190073245,
                0.44554156483185636,
                0.4554902141228184,
                0.6929437508125064,
                0.680397459717037,
                0.47499455998030615,
                0.19872841218252735,
                0.0593083660501722,
                0.20593103822290515,
                0.8377626566866462,
                0.9006561442856688,
                0.9451358048366522,
                0.03886827486931199,
                0.9395629463676399,
                0.0018941296317954714,
                0.08140115779980839,
                0.9309153205767321,
                0.4697357303240055,
                0.9164471895052549,
                0.5957401092143415,
                0.40338864067603986,
                0.9096349710860572,
                0.027870073369474335,
                0.9614765307496669,
                0.3142035164603587,
                0.4027282032956391,
                0.05129061735552376,
                0.18018240347684844,
                0.8391548601089657,
                0.25198333808352436,
                0.07903335895654717,
                0.9831396742713334,
                0.21328884297544115,
                0.8119626188647525,
                0.1734453905861253,
                0.014174310472666818,
                0.06890574596678134,
                0.3490769935686088,
                0.34055562797730554,
                0.9834924063503578,
                0.1689164263315952,
                0.9611024936313157,
                0.6796725725159389,
                0.7902946379060674,
                0.3045916985592084,
                0.6923776720247495,
                0.5626994287153583,
                0.12132066580981216,
                0.13356198804830732,
                0.5332034125146011,
                0.6155216974624633,
                0.3080851791499254,
                0.8391387652641518,
                0.8588772315368923,
                0.9414859699900482,
                0.9852118289755771,
                0.7514252073835589,
                0.6780090883007501,
                0.1472721338720271,
                0.4785493098407567,
                0.8825343095166535,
                0.1562449821247882,
                0.5809096109347806,
                0.653605647812403,
                0.26158060329219845,
                0.28359029181509054,
                0.23111396285536823,
                0.6711415141607222,
                0.5955230293073148,
                0.14336394912405104,
                0.48478135042139503,
                0.34621668898158153,
                0.7962234329935334,
                0.40204538487553787,
                0.09600971949708359,
                0.985025266359638,
                0.4949655728846287,
                0.23503981206241742,
                0.607828476455725,
                0.21634419784756398,
                0.04166567958728129,
                0.132198384508056,
                0.4112021863641492,
                0.9441979803962212,
                0.993462871462463,
                0.4524002115880147,
                0.6322719605196645,
                0.5121196654684579,
                0.7844974619880201,
                0.6783684708633317,
                0.6402712236722511,
                0.43899788665378925,
                0.6060330628471464,
                0.7082475921988166,
                0.1614968711069913,
                0.6289247345866867,
                0.4034261331727077,
                0.7906075239905527,
                0.9325509002602962,
                0.44489583733770977,
                0.5194672674960213,
                0.04635102497306032,
            ],
            dtype=dtype,
            device=env.DEVICE,
        ).reshape(8, 16)
        self.two_embed_tensor.requires_grad_(True)
        self.is_sorted = True
        self.last_layer_size = 8

        self.expected_descriptor_tensor = torch.tensor(
            [
                0.47347690809281584,
                -0.938671106172836,
                -0.566066031386074,
                0.24346508156830923,
                0.8202563571070155,
                -1.0373756242429473,
                -0.17010015427406364,
                -0.8710788156620061,
                0.395670826145944,
                -0.7164061254932106,
                -0.5182353938571188,
                0.24032480431966494,
                0.7295250448255718,
                -0.8217164571528093,
                -0.14650667106275897,
                -0.743917788428106,
                0.2284657683159583,
                -0.42325060475528936,
                -0.28528185044441623,
                0.1299218265387629,
                0.4122891899913208,
                -0.4792844297628545,
                -0.07999903336182355,
                -0.44416840002965857,
                0.4349292047304616,
                -0.866714677458846,
                -0.5207292765686371,
                0.22332001940248375,
                0.7498173442166285,
                -0.9546906311960559,
                -0.15936409133917512,
                -0.7878577875263373,
                0.3466925422373803,
                -0.994380783370134,
                -0.6270917901063118,
                0.2981402728321051,
                0.9195320780786727,
                -1.0718892456307918,
                -0.15698461575270795,
                -1.1789262485734189,
                0.28814823365263476,
                -0.9885184495221915,
                -0.5748462943377031,
                0.24501712277073154,
                0.6966426111509829,
                -0.7918732495676203,
                -0.15816622107875547,
                -0.9232820446171233,
                0.22378298591000056,
                -0.6859112389106587,
                -0.49619127436326704,
                0.19242493499693383,
                0.622786588111436,
                -0.666018566891193,
                -0.11621443478059659,
                -0.7927712244868067,
                0.33146082229500645,
                -0.910623259021886,
                -0.6975451800757693,
                0.2708230994848638,
                0.9436440642240583,
                -1.103250728415007,
                -0.18643132646601496,
                -1.1918841520358467,
                0.37921786279033454,
                -0.8962410980736447,
                -0.500721492855562,
                0.22977304492608347,
                0.6894967253035347,
                -0.9081285527067445,
                -0.16659833566436824,
                -0.8496545388057982,
                0.5137998029000233,
                -1.1537368698160295,
                -0.656860645256254,
                0.31042037927337496,
                0.9814343841081181,
                -1.232310461500326,
                -0.23314406631295234,
                -1.2304015706558842,
                0.45797993385377606,
                -1.1074919572397988,
                -0.6048852416894798,
                0.2616527005842335,
                0.7879703504421955,
                -1.1362711906177663,
                -0.1981304325148623,
                -0.9310107317132751,
                0.21315309858654777,
                -0.41274344906220745,
                -0.2588508380504396,
                0.1066634142045425,
                0.3672005243972004,
                -0.4840002903711901,
                -0.10065024885011888,
                -0.4546504875519408,
                0.47121911760467616,
                -0.8813734369794723,
                -0.7156169154744415,
                0.242949784111888,
                0.8695344392466614,
                -1.2333547296658691,
                -0.22100811739419962,
                -1.0344804237112,
                0.3541853556808732,
                -0.7889099992546985,
                -0.632615806745115,
                0.2240548602116392,
                0.7597588014275503,
                -1.035877717989762,
                -0.17525344544740995,
                -0.7266950510645241,
                0.293533442380667,
                -0.6807511051238859,
                -0.5158926321437481,
                0.19381846340306683,
                0.6817081536687413,
                -0.8591698632437857,
                -0.15090870856670646,
                -0.6035960397897837,
                0.3364163288609897,
                -0.6117855193715979,
                -0.4783834090534011,
                0.1649210671780133,
                0.6081937728291197,
                -0.9156559135117243,
                -0.16287243502858786,
                -0.7232291367106685,
            ],
            dtype=dtype,
            device=env.DEVICE,
        ).reshape(4, 4, 8)
        self.expected_dy_dem_x = torch.tensor(
            [
                -0.02944485238565673,
                -0.09481442615634611,
                -0.039285023803917796,
                -0.08263513336597483,
                -0.1147941391226924,
                -0.053028707974760975,
                -0.04045111384033326,
                -0.09645372744447589,
                -0.148871652361389,
                -0.03949164509537857,
                -0.03304671059396837,
                -0.07677112538315375,
                -0.08936844295120971,
                -0.0666033025810816,
                -0.036086280282677796,
                -0.053263385364202,
            ],
            dtype=dtype,
            device=env.DEVICE,
        ).reshape(4, 4)
        self.expected_dy_dem = torch.tensor(
            [
                -3.437493391458747,
                -3.437493391458747,
                -3.437493391458747,
                -3.437493391458747,
                -4.917683334085319,
                -4.917683334085319,
                -4.917683334085319,
                -4.917683334085319,
                -3.7978352380265443,
                -3.7978352380265443,
                -3.7978352380265443,
                -3.7978352380265443,
                -5.39483968657882,
                -5.39483968657882,
                -5.39483968657882,
                -5.39483968657882,
                -4.918657812120523,
                -4.918657812120523,
                -4.918657812120523,
                -4.918657812120523,
                -5.405511948034504,
                -5.405511948034504,
                -5.405511948034504,
                -5.405511948034504,
                -5.5647056342671615,
                -5.5647056342671615,
                -5.5647056342671615,
                -5.5647056342671615,
                -4.870290792037633,
                -4.870290792037633,
                -4.870290792037633,
                -4.870290792037633,
                -5.712629223988493,
                -5.712629223988493,
                -5.712629223988493,
                -5.712629223988493,
                -4.279958255143791,
                -4.279958255143791,
                -4.279958255143791,
                -4.279958255143791,
                -5.554543471933205,
                -5.554543471933205,
                -5.554543471933205,
                -5.554543471933205,
                -5.072772403587814,
                -5.072772403587814,
                -5.072772403587814,
                -5.072772403587814,
                -5.967810024526445,
                -5.967810024526445,
                -5.967810024526445,
                -5.967810024526445,
                -5.08155970167425,
                -5.08155970167425,
                -5.08155970167425,
                -5.08155970167425,
                -5.238429358303623,
                -5.238429358303623,
                -5.238429358303623,
                -5.238429358303623,
                -3.906538220487487,
                -3.906538220487487,
                -3.906538220487487,
                -3.906538220487487,
            ],
            dtype=dtype,
            device=env.DEVICE,
        ).reshape(4, 4, 4)

    def _forward(self) -> torch.Tensor:
        return torch.ops.deepmd.tabulate_fusion_se_atten(
            self.table_tensor,
            self.table_info_tensor,
            self.em_x_tensor,
            self.em_tensor,
            self.two_embed_tensor,
            self.last_layer_size,
            self.is_sorted,
        )[0]

    def test_forward_and_backward(self) -> None:
        assert_forward_and_backward(
            self._forward(),
            self.expected_descriptor_tensor,
            (self.em_x_tensor, self.expected_dy_dem_x),
            (self.em_tensor, self.expected_dy_dem),
            tol=self.prec,
        )

    def test_second_order_backward(self) -> None:
        assert_second_order_backward_matches_finite_difference(
            self._forward(),
            (self.em_x_tensor, self.em_tensor, self.two_embed_tensor),
        )

    def test_extended_component_basis(self) -> None:
        for basis_dim in (9, 16, 25):
            with self.subTest(basis_dim=basis_dim):
                base_basis = self.em_tensor.detach()
                base_output = self.expected_descriptor_tensor
                extra_basis = []
                extra_output = []
                for row in range(basis_dim - 4):
                    first = row % 4
                    second = (row + 1) % 4
                    scale = 0.25 * (row + 1)
                    extra_basis.append(
                        scale * base_basis[..., first] - base_basis[..., second]
                    )
                    extra_output.append(
                        scale * base_output[:, first] - base_output[:, second]
                    )
                basis = torch.cat(
                    (base_basis, torch.stack(extra_basis, dim=-1)),
                    dim=-1,
                ).requires_grad_(True)
                expected_output = torch.cat(
                    (base_output, torch.stack(extra_output, dim=1)),
                    dim=1,
                )

                output = torch.ops.deepmd.tabulate_fusion_se_atten(
                    self.table_tensor,
                    self.table_info_tensor,
                    self.em_x_tensor,
                    basis,
                    self.two_embed_tensor,
                    self.last_layer_size,
                    self.is_sorted,
                )[0]
                unsorted_output = torch.ops.deepmd.tabulate_fusion_se_atten(
                    self.table_tensor,
                    self.table_info_tensor,
                    self.em_x_tensor,
                    basis,
                    self.two_embed_tensor,
                    self.last_layer_size,
                    False,
                )[0]
                torch.testing.assert_close(
                    output,
                    expected_output,
                    atol=self.prec,
                    rtol=self.prec,
                )
                torch.testing.assert_close(
                    unsorted_output,
                    expected_output,
                    atol=self.prec,
                    rtol=self.prec,
                )

                (basis_grad,) = torch.autograd.grad(
                    output.sum(),
                    basis,
                    retain_graph=True,
                )
                expected_grad = self.expected_dy_dem[..., :1].expand_as(basis)
                torch.testing.assert_close(
                    basis_grad,
                    expected_grad,
                    atol=self.prec,
                    rtol=self.prec,
                )
                assert_second_order_backward_matches_finite_difference(
                    output,
                    (self.em_x_tensor, basis, self.two_embed_tensor),
                )

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is not available")
    def test_wide_lmax_four_backward_launch(self) -> None:
        """Exercise backward above the default CUDA shared-memory limit."""
        (dtype,) = self.param
        width = 256 if dtype == torch.float64 else 512
        generator = torch.Generator(device=env.DEVICE).manual_seed(17)
        table = torch.randn(
            20,
            width * 6,
            dtype=dtype,
            device=env.DEVICE,
            generator=generator,
        )
        table_info = torch.tensor(
            [0.0, 1.0, 2.0, 0.1, 0.2],
            dtype=dtype,
            device="cpu",
        )
        em_x = torch.full(
            (1, 2),
            0.05,
            dtype=dtype,
            device=env.DEVICE,
            requires_grad=True,
        )
        basis = torch.randn(
            1,
            2,
            25,
            dtype=dtype,
            device=env.DEVICE,
            generator=generator,
            requires_grad=True,
        )
        two_embed = torch.randn(
            2,
            width,
            dtype=dtype,
            device=env.DEVICE,
            generator=generator,
            requires_grad=True,
        )
        output = torch.ops.deepmd.tabulate_fusion_se_atten(
            table,
            table_info,
            em_x,
            basis,
            two_embed,
            width,
            False,
        )[0]
        first_gradients = torch.autograd.grad(
            output.sum(),
            (em_x, basis, two_embed),
            create_graph=True,
        )
        second_gradients = torch.autograd.grad(
            sum(gradient.sum() for gradient in first_gradients),
            (em_x, basis, two_embed),
            allow_unused=True,
        )
        for gradient in (*first_gradients, *second_gradients):
            if gradient is not None:
                self.assertTrue(torch.isfinite(gradient).all())


@parameterized((torch.float64, torch.float32))
@unittest.skipIf(not ENABLE_CUSTOMIZED_OP, "PyTorch customized OPs are not built")
class TestTabulateFusionSeAttenUnsortedOp(unittest.TestCase):
    """Verify that an unsorted attention neighbor row is not folded as padding."""

    def setUp(self) -> None:
        (self.dtype,) = self.param
        self.last_layer_size = 8
        coefficients = torch.arange(
            1,
            self.last_layer_size + 1,
            dtype=self.dtype,
            device=env.DEVICE,
        )
        table = torch.zeros(
            (2, self.last_layer_size, 6),
            dtype=self.dtype,
            device=env.DEVICE,
        )
        table[0, :, 0] = coefficients
        table[0, :, 1] = coefficients
        table[1, :, 0] = 2.0 * coefficients
        table[1, :, 1] = 2.0 * coefficients
        self.table_tensor = table.reshape(self.last_layer_size, -1)
        self.table_info_tensor = torch.tensor(
            [0.0, 1.0, 2.0, 1.0, 1.0, -1.0],
            dtype=self.dtype,
            device="cpu",
        )
        # The first row looks like sorted padding because its scalar input
        # matches the final row and its directional components are zero. The
        # middle row is nevertheless a real neighbor and must still contribute
        # when ``is_sorted`` is false.
        self.em_x_tensor = torch.tensor(
            [[0.5, 1.5, 0.5]],
            dtype=self.dtype,
            device=env.DEVICE,
            requires_grad=True,
        )
        self.em_tensor = torch.tensor(
            [[[0.2, 0.0, 0.0, 0.0], [0.3, 0.1, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0]]],
            dtype=self.dtype,
            device=env.DEVICE,
            requires_grad=True,
        )
        self.two_embed_tensor = torch.tensor(
            [
                [0.0] * self.last_layer_size,
                [0.5] * self.last_layer_size,
                [-0.25] * self.last_layer_size,
            ],
            dtype=self.dtype,
            device=env.DEVICE,
            requires_grad=True,
        )

    def _forward(self, is_sorted: bool) -> torch.Tensor:
        return torch.ops.deepmd.tabulate_fusion_se_atten(
            self.table_tensor,
            self.table_info_tensor,
            self.em_x_tensor,
            self.em_tensor,
            self.two_embed_tensor,
            self.last_layer_size,
            is_sorted,
        )[0]

    def test_forward_and_backward_use_is_sorted(self) -> None:
        coefficients = torch.arange(
            1,
            self.last_layer_size + 1,
            dtype=self.dtype,
            device=env.DEVICE,
        )
        expected_unsorted = torch.zeros(
            (1, 4, self.last_layer_size),
            dtype=self.dtype,
            device=env.DEVICE,
        )
        expected_unsorted[0, 0] = 2.1 * coefficients
        expected_unsorted[0, 1] = 0.45 * coefficients
        expected_sorted = torch.zeros_like(expected_unsorted)
        expected_sorted[0, 0] = 0.9 * coefficients

        unsorted_output = self._forward(False)
        sorted_output = self._forward(True)
        torch.testing.assert_close(unsorted_output, expected_unsorted)
        torch.testing.assert_close(sorted_output, expected_sorted)

        unsorted_grads = torch.autograd.grad(
            unsorted_output.sum(),
            (self.em_x_tensor, self.em_tensor, self.two_embed_tensor),
        )
        sorted_dem = torch.autograd.grad(sorted_output.sum(), self.em_tensor)[0]

        expected_dem = torch.tensor(
            [[[54.0] * 4, [162.0] * 4, [40.5] * 4]],
            dtype=self.dtype,
            device=env.DEVICE,
        )
        expected_dtwo = torch.stack(
            (0.3 * coefficients, 1.2 * coefficients, 0.6 * coefficients)
        )
        expected_dem_x = torch.tensor(
            [[7.2, 43.2, 10.8]],
            dtype=self.dtype,
            device=env.DEVICE,
        )

        torch.testing.assert_close(unsorted_grads[0], expected_dem_x)
        torch.testing.assert_close(unsorted_grads[1], expected_dem)
        torch.testing.assert_close(unsorted_grads[2], expected_dtwo)
        self.assertFalse(torch.equal(unsorted_grads[1], sorted_dem))

    def test_second_order_backward_uses_is_sorted(self) -> None:
        descriptor_tensor = self._forward(False)
        assert_second_order_backward_matches_finite_difference(
            descriptor_tensor,
            (self.em_x_tensor, self.em_tensor, self.two_embed_tensor),
        )


if __name__ == "__main__":
    unittest.main()
