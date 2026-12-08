"""Private matrix helpers shared by library modules (convex, control)."""

from __future__ import annotations

from itertools import combinations

import sympy

from symproof.evaluation import evaluation


def principal_minors(
    M: sympy.Matrix, *, leading_only: bool = False
) -> list[tuple[tuple[int, ...], sympy.Basic]]:
    """Return ``(indices, simplified_minor)`` for the principal minors of ``M``.

    ``leading_only=True`` gives the n leading minors (Sylvester's criterion
    for positive definiteness).  Otherwise all 2^n - 1 principal minors
    (required for positive semi-definiteness).

    Both criteria are only valid for symmetric matrices; see
    ``require_symmetric``.
    """
    n = M.shape[0]
    if leading_only:
        index_sets = [tuple(range(k)) for k in range(1, n + 1)]
    else:
        index_sets = [idx for k in range(1, n + 1) for idx in combinations(range(n), k)]
    minors = []
    for idx in index_sets:
        sub = M.extract(list(idx), list(idx))
        with evaluation():
            minors.append((idx, sympy.simplify(sub.det())))
    return minors


def require_symmetric(M: sympy.Matrix, name: str) -> None:
    """Raise ``ValueError`` unless ``M`` is square and provably symmetric.

    Minor-based definiteness tests are only valid for symmetric matrices.
    If symmetry cannot be established (e.g. symbolic entries SymPy cannot
    simplify), the matrix is rejected.
    """
    if not M.is_square:
        raise ValueError(f"{name} must be square, got shape {M.shape}.")
    with evaluation():
        diff = (M - M.T).applyfunc(sympy.simplify)
    if diff.is_zero_matrix is not True:
        raise ValueError(f"{name} must be symmetric.")


def minor_label(idx: tuple[int, ...]) -> str:
    """Format minor indices for lemma names: ``(0, 2) -> "0_2"``."""
    return "_".join(str(i) for i in idx)
