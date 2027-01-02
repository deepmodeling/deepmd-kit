# SPDX-License-Identifier: LGPL-3.0-or-later
"""Convert Uni-Mol molecular records to a DeePMD LMDB dataset.

Each conformer becomes one nonperiodic frame. Conformers of the same
molecule share a system ID and the same sampled atom subset.
"""

import argparse
import logging
import pickle
from collections.abc import (
    Iterator,
)
from itertools import (
    islice,
)
from typing import (
    Any,
)

import numpy as np

__all__ = ["convert_unimol_lmdb", "read_unimol_lmdb"]

log = logging.getLogger(__name__)
_DEFAULT_MAX_ATOMS = 256


def read_unimol_lmdb(path: str) -> Iterator[tuple[bytes, dict[str, Any]]]:
    """Stream molecules out of a Uni-Mol LMDB file.

    .. warning::
       Read only trusted Uni-Mol files. Unpickling a record can execute code.

    Parameters
    ----------
    path : str
        Path to the single-file Uni-Mol database.

    Yields
    ------
    tuple
        Original binary key and the record containing element symbols in
        ``atoms``, conformer arrays with shape (natoms, 3) in ``coordinates``
        and a SMILES string in ``smi``.
    """
    import lmdb

    env = lmdb.open(
        path, subdir=False, readonly=True, lock=False, readahead=False, meminit=False
    )
    try:
        with env.begin() as txn:
            for key, value in txn.cursor():
                yield key, pickle.loads(value)
    finally:
        env.close()


def _conformers(
    record: dict[str, Any], add_2d_conformer: bool
) -> Iterator[tuple[int | None, np.ndarray]]:
    """Pair coordinates with their original index, or None for generated 2D."""
    for index, coord in enumerate(record["coordinates"]):
        yield index, np.asarray(coord, dtype=np.float32)
    if add_2d_conformer:
        try:
            from rdkit import (
                Chem,
            )
        except ModuleNotFoundError as exc:
            if exc.name != "rdkit":
                raise
            raise ModuleNotFoundError(
                "Install 'deepmd-kit[rdkit]' to append a 2D Uni-Mol conformer.",
                name=exc.name,
            ) from exc
        from rdkit.Chem import (
            AllChem,
        )

        # Preserve explicit H sites only for an exact SMILES sequence.
        # Appending H to a partially hydrogenated prefix can place an O-H
        # hydrogen before C-H sites even when all element symbols match.
        params = Chem.SmilesParserParams()
        params.removeHs = False
        mol = Chem.MolFromSmiles(record["smi"], params)
        if mol is None:
            raise ValueError(f"Invalid SMILES for the 2D conformer: {record['smi']!r}")
        atoms = list(record["atoms"])
        if [atom.GetSymbol() for atom in mol.GetAtoms()] != atoms:
            mol = Chem.RemoveHs(mol)
            if len(atoms) > mol.GetNumAtoms():
                mol = Chem.AddHs(mol)
            if [atom.GetSymbol() for atom in mol.GetAtoms()] != atoms:
                raise ValueError(
                    f"SMILES atom order for {record['smi']!r} does not match the source "
                    "elements. Check the atom order and explicit hydrogen atoms."
                )
        AllChem.Compute2DCoords(mol)
        yield None, mol.GetConformer().GetPositions().astype(np.float32)


def convert_unimol_lmdb(
    src: str,
    dst: str,
    type_map: list[str] | None = None,
    add_2d_conformer: bool = False,
    max_molecules: int | None = None,
    max_conformers: int | None = None,
    max_atoms: int | None = _DEFAULT_MAX_ATOMS,
    map_size: int = 1024**4,
) -> dict[str, int]:
    """Write a DeePMD LMDB dataset from a trusted Uni-Mol file.

    Parameters
    ----------
    src : str
        The Uni-Mol ``.lmdb`` file.
    dst : str
        Output directory. An existing DeePMD dataset is replaced.
    type_map : list[str], optional
        Element names for the output. Defaults to Uni-Mol's own 26 elements.
    add_2d_conformer : bool
        Append a 2D conformer to each molecule. Requires RDKit and atom order
        matching the SMILES, optionally followed by its explicit hydrogens.
    max_molecules : int, optional
        Maximum number of accepted molecules.
    max_conformers : int, optional
        Keep at most this many conformers per molecule.
    max_atoms : int, optional
        Sample this many atoms from larger molecules without replacement.
        The zero-based index among accepted molecules seeds the generator.
    map_size : int
        Maximum size of the output database.

    Returns
    -------
    dict
        Counts of accepted molecules and written frames. ``cropped`` counts
        accepted molecules reduced to an atom subset. ``skipped`` combines
        rejected molecules and conformers with mismatched coordinate counts.
    """
    from deepmd.data.lmdb.codec import (
        encode_array,
        pack_record,
    )
    from deepmd.data.lmdb.destination import (
        staged_lmdb,
    )
    from deepmd.data.reading.fields import (
        validate_stored_types,
    )
    from deepmd.dpmodel.descriptor.unimol.vocabulary import (
        UNIMOL_ELEMENTS,
    )

    if max_atoms is not None and max_atoms < 2:
        raise ValueError(f"max_atoms must be at least 2, got {max_atoms}")
    if max_molecules is not None and max_molecules < 0:
        raise ValueError(f"max_molecules must be non-negative, got {max_molecules}")
    if max_conformers is not None and max_conformers < 0:
        raise ValueError(f"max_conformers must be non-negative, got {max_conformers}")

    if max_molecules == 0 or max_conformers == 0:
        raise ValueError(
            "A zero molecule or conformer limit produces no usable frames."
        )

    names = list(type_map) if type_map is not None else list(UNIMOL_ELEMENTS)
    validate_stored_types(names, f"LMDB type_map in {dst!r}")
    index_of = {sym: i for i, sym in enumerate(names)}

    fmt = "012d"
    frame_idx = 0
    molecules = 0
    cropped = 0
    skipped = 0
    frame_system_ids: list[int] = []
    frame_nlocs: list[int] = []

    with staged_lmdb([src], dst, map_size) as env, env.begin(write=True) as txn:
        for key, record in read_unimol_lmdb(src):
            atoms = [str(a) for a in record["atoms"]]
            if len(atoms) < 2 or any(a not in index_of for a in atoms):
                log.debug("Skipping molecule %r with unsupported atoms %s", key, atoms)
                skipped += 1
                continue
            selection: slice | np.ndarray = slice(None)
            if max_atoms is not None and len(atoms) > max_atoms:
                rng = np.random.default_rng(molecules)
                selection = np.sort(rng.choice(len(atoms), max_atoms, replace=False))
            # Keep the source identity with each frame so that raw record
            # copies preserve it and readers need no molecule index in RAM.
            indices = selection.tolist() if isinstance(selection, np.ndarray) else None
            source = {
                "key": key,
                "atom_count": len(atoms),
                "atom_indices": indices,
            }
            types = np.asarray([index_of[a] for a in atoms], dtype=np.int32)
            atom_types = types[selection]
            atom_numbs = np.bincount(atom_types, minlength=len(names)).tolist()
            encoded_types = encode_array(atom_types)
            pool = _conformers(record, add_2d_conformer)
            first_frame = frame_idx
            for index, coords in islice(pool, max_conformers):
                # Validate before sampling. A truncated conformer can
                # coincidentally have the size of the selected subset.
                if coords.shape != (len(atoms), 3):
                    log.debug(
                        "Skipping molecule %r conformer %s with shape %s, expected (%d, 3)",
                        key,
                        index,
                        coords.shape,
                        len(atoms),
                    )
                    skipped += 1
                    continue
                if not np.isfinite(coords).all():
                    raise ValueError(
                        f"Non-finite conformer coordinates in {src!r}, "
                        f"molecule {key!r}, conformer {index}"
                    )
                frame = {
                    "__metadata__": {
                        "unimol_source": {**source, "conformer_index": index}
                    },
                    "atom_numbs": atom_numbs,
                    "atom_types": encoded_types,
                    "coords": encode_array(coords[selection]),
                }
                txn.put(
                    format(frame_idx, fmt).encode(),
                    pack_record(frame),
                )
                frame_system_ids.append(molecules)
                frame_nlocs.append(len(atom_types))
                frame_idx += 1
            if frame_idx > first_frame:
                molecules += 1
                cropped += len(atom_types) < len(atoms)
                if molecules == max_molecules:
                    break
            elif not len(record["coordinates"]):
                log.debug("Skipping molecule %r without conformers", key)
                skipped += 1
        metadata = {
            "nframes": frame_idx,
            "frame_idx_fmt": fmt,
            "type_map": names,
            "frame_system_ids": frame_system_ids,
            "frame_nlocs": frame_nlocs,
            "system_info": {"nframes": frame_idx},
        }
        txn.put(b"__metadata__", pack_record(metadata))
        if frame_idx == 0:
            raise ValueError(
                f"Conversion of {src} produced no usable frames. Check the molecule "
                "and conformer limits, element map and coordinate counts."
            )
    return {
        "molecules": molecules,
        "frames": frame_idx,
        "cropped": cropped,
        "skipped": skipped,
    }


def main(args: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert a trusted Uni-Mol file to a DeePMD LMDB dataset. "
            f"Each molecule retains at most {_DEFAULT_MAX_ATOMS} atoms. Use max_atoms=None "
            "in convert_unimol_lmdb to keep larger molecules intact."
        )
    )
    parser.add_argument("src", help="Uni-Mol .lmdb file.")
    parser.add_argument(
        "dst", help="Output DeePMD dataset directory. Replaces an existing dataset."
    )
    parser.add_argument(
        "--add-2d-conformer",
        action="store_true",
        help="Append a 2D conformer to each molecule. Requires RDKit.",
    )
    parser.add_argument(
        "--max-molecules", type=int, help="Maximum number of accepted molecules."
    )
    parser.add_argument(
        "--max-conformers",
        type=int,
        help="Limit per molecule, applied after appending the optional 2D conformer.",
    )
    parsed = parser.parse_args(args)
    counts = convert_unimol_lmdb(
        parsed.src,
        parsed.dst,
        add_2d_conformer=parsed.add_2d_conformer,
        max_molecules=parsed.max_molecules,
        max_conformers=parsed.max_conformers,
    )
    logging.basicConfig(level=logging.INFO)
    log.info(
        "Converted %d molecules into %d frames. Cropped %d molecules to "
        "%d atoms each. Skipped %d molecules or "
        "conformers in total.",
        counts["molecules"],
        counts["frames"],
        counts["cropped"],
        _DEFAULT_MAX_ATOMS,
        counts["skipped"],
    )


if __name__ == "__main__":
    main()
