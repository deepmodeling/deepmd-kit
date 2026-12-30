#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Minimal demo: frozen_head fine-tuning on QM9 HOMO-LUMO gap."""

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
        init_branch=args.head,
        strategy="frozen_head",
        property_name="gap",
        learning_rate=1e-3,
        batch_size=128,
        max_steps=5,
    )
    model.fit(train_data=str(DATA / "train" / "*"), valid_data=str(DATA / "test" / "*"))

    metrics = model.evaluate(data=str(DATA / "test" / "*"))

    logger.info(metrics.predictions)
    logger.info("MAE  = %.4f eV", metrics.mae)
    logger.info("RMSE = %.4f eV", metrics.rmse)
    logger.info("R2   = %.4f", metrics.r2)


if __name__ == "__main__":
    main()
