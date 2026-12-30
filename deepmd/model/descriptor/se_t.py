# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.descriptor.se_t import DescrptSeT as DescrptSeTDP
from deepmd.model.descriptor.se import (
    SECommon,
)


class DescrptSeT(SECommon, DescrptSeTDP):
    """Smooth three-body descriptor with type-indexed embeddings."""
