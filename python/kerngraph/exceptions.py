"""NetworkX-compatible exception hierarchy for KernGraph.

All exceptions inherit from ``ValueError`` (preserving existing KernGraph error
contracts) as well as ``networkx.NetworkXError`` when NetworkX is installed.
"""

from __future__ import annotations

try:
    import networkx as _nx  # type: ignore

    _NxBase = _nx.NetworkXError
    _NxNoPath = _nx.NetworkXNoPath
    _NxUnfeasible = _nx.NetworkXUnfeasible
except Exception:
    _NxBase = Exception
    _NxNoPath = ValueError
    _NxUnfeasible = ValueError


class KernGraphError(ValueError, _NxBase):
    """Base exception for KernGraph algorithmic errors."""


class NetworkXError(KernGraphError):
    """Compatibility alias for NetworkXError."""


class NetworkXNoPath(ValueError, _NxNoPath):
    """Raised when no path exists between source and target."""


class NetworkXUnfeasible(ValueError, _NxUnfeasible):
    """Raised when an algorithm input makes the problem unfeasible (e.g. cyclic DAG)."""


__all__ = [
    "KernGraphError",
    "NetworkXError",
    "NetworkXNoPath",
    "NetworkXUnfeasible",
]
