
import numpy as np
from numba import njit

from srcs.evaluation.optimized_bitwise_pattern_detector import (
    detect_patterns,
)


# Compile the existing V2 detector.
_detect_patterns = njit(
    cache=True,
    inline="always",
)(detect_patterns)


@njit(cache=True, inline="always")
def _popcount(bits: int) -> int:
    """Count set bits using Brian Kernighan's algorithm."""
    count = 0

    while bits:
        bits &= bits - 1
        count += 1

    return count


@njit(cache=True)
def detect_patterns_batch(
    lines: np.ndarray,
) -> np.ndarray:
    """Detect patterns for multiple directional lines.

    Args:
        lines: An integer array with shape (N, 3).
               Each row contains:
               [own, opponent, length].

    Returns:
        An integer array containing the number of
        matching patterns for each line.
    """
    size = lines.shape[0]
    results = np.empty(size, dtype=np.int64)

    for i in range(size):
        own = lines[i, 0]
        opponent = lines[i, 1]
        length = lines[i, 2]

        patterns = _detect_patterns(
            own,
            opponent,
            length,
        )

        count = 0

        for bits in patterns:
            count += _popcount(bits)

        results[i] = count

    return results
