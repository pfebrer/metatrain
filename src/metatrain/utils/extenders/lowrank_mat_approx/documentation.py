"""
Graph2mat
========

Builds edge features from node features.
"""

from typing import Optional

from typing_extensions import TypedDict


class Hypers(TypedDict):
    """
    Hyperparameters for the graph2mat extender.
    """

    contraction: str
    """The contraction to be used for the low-rank approximation."""

    outputs: Optional[str | list[str]] = None
    """The names of the outputs to be produced by the extender."""

    contracted_basis: dict
    """The irreps of the basis to be used for the low-rank approximation."""
