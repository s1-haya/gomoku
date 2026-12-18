
import numpy as np
from numba import njit

from srcs.evaluation.optimized_bitwise_pattern_detector import (
    detect_patterns,
)

PATTERN_SCORES = (
    1_000_000,  # Five
    100_000,    # Free four
    10_000,     # Closed four
    10_000,     # Broken four
    1_000,      # Free three
    1_000,      # Broken free three
    100,        # Closed three
    50,         # Free two
    10,         # Closed two
)

PATTERN_LENGTHS = (
    5, 6, 6, 5, 6, 6, 6, 6, 6,
)


@njit(cache=True, inline="always")
def _score_line(
    own: int,
    opponent: int,
    length: int,
) -> int:
    """Evaluate a directional line without overlapping stones."""

    patterns = _detect_patterns(
        own,
        opponent,
        length,
    )

    # Match the padded representation used by the detector.
    own <<= 1

    # Merge patterns with the same score and window length.
    patterns = (
        patterns[0],
        patterns[1],
        patterns[2],
        patterns[3],
        patterns[4] | patterns[5],
        0,
        patterns[6],
        patterns[7],
        patterns[8],
    )

    used_stones = 0
    score = 0

    for i in range(len(PATTERN_SCORES)):
        matches = patterns[i]

        window_mask = (
            (1 << PATTERN_LENGTHS[i]) - 1
        )

        while matches:
            lowest_bit = matches & -matches

            stones = own & (
                lowest_bit * window_mask
            )

            if not (used_stones & stones):
                score += PATTERN_SCORES[i]
                used_stones |= stones

            matches &= matches - 1

    return score


@njit(cache=True)
def score_patterns_batch(
    lines: np.ndarray,
) -> int:
    """Return the total weighted score of directional lines."""

    score = 0

    for i in range(lines.shape[0]):
        score += _score_line(
            lines[i, 0],
            lines[i, 1],
            lines[i, 2],
        )

    return score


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

@njit(cache=True)
def score_moves_batch(
    board_lines: np.ndarray,
    line_lengths: np.ndarray,
    position_table: np.ndarray,
    moves: np.ndarray,
    lines_scores: np.ndarray
) -> np.ndarray:
    """Evaluate all candidate moves in a single batch."""

    line_count = board_lines.shape[0]
    move_count = moves.shape[0]

    scores = np.empty(
        move_count,
        dtype=np.int64,
    )

    before_scores = np.full(
        line_count,
        -1,
        dtype=np.int64,
    )

    for i in range(move_count):
        row = moves[i, 0]
        col = moves[i, 1]

        score = 0

        for d in range(4):
            index = position_table[row, col, d, 0]
            mask = position_table[row, col, d, 1]

            black = board_lines[index, 0]
            white = board_lines[index, 1]
            length = line_lengths[index]

            # Calculate the original line score only once.
            if before_scores[index] == -1:
                before_scores[index] = (
                    lines_scores[index, 0]
                    + lines_scores[index, 1]
                )

            # Simulate a black move.
            black_after = _score_line(
                black | mask,
                white,
                length,
            )

            # Simulate a white move.
            white_after = _score_line(
                white | mask,
                black,
                length,
            )

            score += (
                black_after
                + white_after
                - before_scores[index]
            )

        scores[i] = score

    return scores


def score_batch_patterns(
    lines: np.ndarray,
) -> int:
    """Evaluate the board using precomputed pattern scores."""

    score = 0
    for i in range(lines.shape[0]):
        score = _score_line(
            lines[i, 0],
            lines[i, 1],
            lines[i, 2],
        )
    return score


@njit(cache=True)
def initialize_line_scores(
    board_lines: np.ndarray,
    line_lengths: np.ndarray,
    line_scores: np.ndarray,
) -> int:
    """Initialize individual line scores and return their total."""

    total_score = 0

    for i in range(board_lines.shape[0]):
        black = board_lines[i, 0]
        white = board_lines[i, 1]
        length = line_lengths[i]

        black_score = _score_line(
            black, white, length
        )

        white_score = _score_line(
            white, black, length
        )

        line_scores[i, 0] = black_score
        line_scores[i, 1] = white_score

        total_score += black_score - white_score

    return total_score


@njit(cache=True)
def score_affected_lines(
    board_lines: np.ndarray,
    affected_lines: np.ndarray,
    line_lengths: np.ndarray,
    previous_scores: np.ndarray,
) -> np.ndarray:
    """Reevaluate only the affected board lines."""

    new_scores = np.empty(
        (affected_lines.shape[0], 2),
        dtype=np.int64,
    )

    line_delta = 0
    for i in range(affected_lines.shape[0]):

        index = affected_lines[i]

        black = board_lines[i, 0]
        white = board_lines[i, 1]
        length = line_lengths[index]

        new_scores[i, 0] = _score_line(
            black, white, length
        )

        new_scores[i, 1] = _score_line(
            white, black, length
        )

        line_delta += (
            new_scores[i, 0]
            - new_scores[i, 1]
            - previous_scores[i, 0]
            + previous_scores[i, 1]
        )

    return new_scores, line_delta