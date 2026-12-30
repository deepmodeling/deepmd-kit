# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.descriptor.se_e2_a import DescrptSeA as DescrptSeADP
from deepmd.model.descriptor.se import (
    SECommon,
)


class DescrptSeA(SECommon, DescrptSeADP):
    """SE-A projection with species-resolved tabulated embeddings."""
