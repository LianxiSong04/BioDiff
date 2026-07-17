"""Forward modeling: the fixed lead-field operator `L` bridging source and scalp space."""

from biodiff.forward.leadfield import ForwardOperator, build_forward_operator, load_or_build

__all__ = ["ForwardOperator", "build_forward_operator", "load_or_build"]
