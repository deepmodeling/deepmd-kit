# SPDX-License-Identifier: LGPL-3.0-or-later
"""Atom-type embeddings with registered network parameters."""

from deepmd.dpmodel.nn.type_embed import TypeEmbedNet as TypeEmbedNetDP
from deepmd.model.module import (
    Module,
)
from deepmd.model.nn.network import (
    EmbeddingNet,
)


class TypeEmbedNet(Module, TypeEmbedNetDP):
    embedding_cls = EmbeddingNet
