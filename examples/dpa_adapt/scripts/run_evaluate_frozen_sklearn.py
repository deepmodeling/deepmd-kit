#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Minimal demo: frozen_sklearn + Ridge on QM9 HOMO-LUMO gap."""

import argparse
import logging
from pathlib import (
    Path,
)

from dpa_adapt import (
    DPAFineTuner,
)

logger = logging.getLogger(__name__)

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Path to a pretrained .pt checkpoint.")
    parser.add_argument("--head", help="Branch of a multitask checkpoint.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    model = DPAFineTuner(
        pretrained=args.checkpoint,
        model_branch=args.head,
        strategy="frozen_sklearn",
        predictor="linear",
        seed=42,
    )
    model.fit(train_data=str(DATA / "train" / "*"), target_key="gap")

    m = model.evaluate(data=str(DATA / "test" / "*"))
    logger.info("MAE  = %.4f eV", m.mae)
    logger.info("RMSE = %.4f eV", m.rmse)
    logger.info("R2   = %.4f", m.r2)


if __name__ == "__main__":
    main()
