# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.descriptor.se_r import DescrptSeR as DescrptSeRDP
from deepmd.model.descriptor.se import (
    SECommon,
)


class DescrptSeR(SECommon, DescrptSeRDP):
    """Smooth radial descriptor with type-indexed embeddings."""
