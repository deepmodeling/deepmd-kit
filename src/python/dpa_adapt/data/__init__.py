# SPDX-License-Identifier: LGPL-3.0-or-later
"""Data loading, conversion, validation, and SMILES/type-map utilities.

All public names are lazily imported so that ``import dpa_adapt.data``
(and therefore ``dpa-adapt --help``) does not pull in
dpdata, torch, or rdkit.
"""

from dpa_adapt import (
    _lazy_exports,
)

_LAZY = {
    "load_data": ".systems",
    "load_dataset": ".systems",
    "read_checkpoint_type_map": ".type_map",
    "read_data_type_map_union": ".type_map",
    "validate_type_map_subset": ".type_map",
    "convert": ".conversion",
    "attach_labels": ".labels",
    "check_data": ".validate",
    "Issue": ".validate",
    "DPADataError": ".errors",
    "SmilesDataResult": "..molecules.records",
    "read_mol_coords": "..molecules.conformers",
    "generate_conformer": "..molecules.conformers",
    "smiles_to_npy": "..molecules.records",
    "predict_records_from_data": "..molecules.records",
}

__all__ = list(_LAZY)
__getattr__ = _lazy_exports(globals(), _LAZY)
