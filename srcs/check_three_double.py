import numpy as np

EMPTY = 0
DOUBLE_THREE_COUNT = 2

DIRECTIONS = (
    (0, 1),
    (1, 0),
    (1, 1),
    (1, -1),
)

FREE_THREE_PATTERNS = {
    (0, 0, 1, 1, 1, 0),
    (0, 1, 1, 1, 0, 0),
    (0, 1, 0, 1, 1, 0),
    (0, 1, 1, 0, 1, 0),
}

PATTERN_LENGTH = 6
PATTERN_RADIUS = 4


def _extract_local_line(
    board: np.ndarray,
    move: tuple[int, int],
    player: int,
    dr: int,
    dc: int,
) -> tuple[int, ...]:
    """Extract a normalized line around the placed stone."""
    rows, cols = board.shape
    row, col = move
    line = []

    for offset in range(-PATTERN_RADIUS, PATTERN_RADIUS + 1):
        r = row + dr * offset
        c = col + dc * offset

        if 0 <= r < rows and 0 <= c < cols:
            cell = board[r, c]

            if cell == EMPTY:
                line.append(0)
            elif cell == player:
                line.append(1)
            else:
                line.append(-1)
        else:
            line.append(-1)

    return tuple(line)


def _find_free_threes(
    line: tuple[int, ...],
) -> set[tuple[int, ...]]:
    """Find distinct free threes containing the placed stone."""
    center = len(line) // 2
    groups = set()

    for start in range(len(line) - PATTERN_LENGTH + 1):
        pattern = line[start:start + PATTERN_LENGTH]

        if pattern not in FREE_THREE_PATTERNS:
            continue

        positions = tuple(
            start + i
            for i, cell in enumerate(pattern)
            if cell == 1
        )

        if center in positions:
            groups.add(positions)

    return groups


def check_three_double(
    board: np.ndarray,
    move: tuple[int, int],
    player: int,
) -> bool:
    """Check whether the placed stone introduces a double three.

    The board must already contain the newly placed stone.
    Capture-related exceptions are handled by GameRules.
    """
    count = 0

    for dr, dc in DIRECTIONS:
        line = _extract_local_line(
            board, move, player, dr, dc
        )

        groups = _find_free_threes(line)
        count += len(groups)

        if count >= DOUBLE_THREE_COUNT:
            return True

    return False
