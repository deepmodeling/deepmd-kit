# SPDX-License-Identifier: LGPL-3.0-or-later
"""cuTile rotations, gated mixing, attention and Wigner bases for DPA4.

Each functional ``custom_op`` pairs with an explicit analytical backward.
The ``make_fx`` force trace records these operators for replay under
``torch.no_grad``. Backward operators execute below autograd, so a nested
``torch.autograd.grad`` cannot compute these derivatives. Inductor treats
each operator as opaque and cannot fuse it with surrounding computations or
plan storage for its internal buffers.
"""
