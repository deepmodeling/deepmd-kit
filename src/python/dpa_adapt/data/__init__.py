# SPDX-License-Identifier: LGPL-3.0-or-later
"""Data loading, conversion, validation, and SMILES/type-map utilities.

All public names are lazily imported so that ``import dpa_adapt.data``
(and therefore ``dpa-adapt --help`` / ``dpaad --help``) does not pull in
dpdata, torch, or rdkit.
"""

from dpa_adapt import (
    _lazy_exports,
)

_LAZY = {
    "load_data": ".loader",
    "load_dataset": ".loader",
    "read_checkpoint_type_map": ".type_map",
    "read_data_type_map_union": ".type_map",
    "validate_type_map_subset": ".type_map",
    "convert": ".conversion",
    "attach_labels": ".conversion",
    "check_data": ".validate",
    "Issue": ".validate",
    "DPADataError": ".errors",
    "SmilesDataResult": ".smiles",
    "read_mol_coords": ".smiles",
    "smiles_to_3d_coords": ".smiles",
    "smiles_to_npy": ".smiles",
    "predict_records_from_data": ".smiles",
    "records_from_direct_data": ".smiles",
}

__all__ = list(_LAZY)
__getattr__ = _lazy_exports(globals(), _LAZY)
