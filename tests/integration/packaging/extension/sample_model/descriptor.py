# SPDX-License-Identifier: LGPL-3.0-or-later
"""An external descriptor with the same public options as SE-A."""

from deepmd.dpmodel import (
    Component,
    lookup,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)


class ExternalDescriptor(DescrptSeA):
    def serialize(self) -> dict:
        return {**super().serialize(), "type": "external"}


class CallOnlyOverride(DescrptSeA):
    def call(self, *args: object, **kwargs: object) -> tuple:
        return super().call(*args, **kwargs)


incomplete = Component("descriptor", "call_only", CallOnlyOverride)
declaration = Component(
    "descriptor",
    "external",
    ExternalDescriptor,
    lookup("descriptor", "se_a").fields,
    aliases=("external_alias",),
)
