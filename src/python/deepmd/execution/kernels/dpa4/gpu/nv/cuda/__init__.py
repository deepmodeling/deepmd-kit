# SPDX-License-Identifier: LGPL-3.0-or-later
"""Hand-written CUDA operators for the uncompressed DPA4 / SeZM descriptor.

Modules
-------
:mod:`.so2_conv`
    The fused SO(2) convolution value path: one operator for the Wigner
    rotation, the radial degree mixer, the gated mixing stack, the inverse
    rotation, the attention weighting and the destination reduction, plus its
    analytic backward.
:mod:`.so2_conv_train`
    Trainable SO(2) value path with a force-loss double backward.
:mod:`.wigner_runs`
    Packed Wigner rows for convolution and zonal embedding.
:mod:`.wigner_dense`
    The fused dense Wigner build: the packed block-diagonal pair
    ``(D_full, Dt_full)`` evaluated from edge quaternions as fitted sparse
    polynomials in one kernel.
:mod:`.grid_pair`
    The fused SO(3) grid pair product ``from_grid(to_grid(a) * to_grid(b))``
    with the grid field kept in registers.
:mod:`.zonal_scatter`
    The fused geometric initial embedding: the per-edge message built in
    registers and reduced through the destination CSR.
:mod:`.edge_radial`
    The fused cutoff envelope and radial basis of the pair distance.
"""
