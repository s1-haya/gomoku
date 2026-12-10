import numpy as np

from srcs.constants import DIRECTIONS, EMPTY_CELL

def check_line(board, player):
    board_arr = np.array(board, dtype=int)
    rows, cols = board_arr.shape
    
    directions = [
        (0, 1),
        (1, 0),
        (1, 1),
        (-1, 1)
    ]
    
    for r in range(rows):
        for c in range(cols):
            if board_arr[r, c] != player:
                continue
                
            for dr, dc in directions:
                count = 0
                for i in range(5):
                    nr, nc = r + dr * i, c + dc * i
                    if not (0 <= nr < rows and 0 <= nc < cols) or board_arr[nr, nc] != player:
                        break
                    count += 1
                
                if count >= 5:
                    return True
                    
    return False


EMPTY = 0
DOUBLE_THREE_COUNT = 2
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
        pattern = line[start : start + PATTERN_LENGTH]

        if pattern not in FREE_THREE_PATTERNS:
            continue

        positions = tuple(start + i for i, cell in enumerate(pattern) if cell == 1)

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
    Capture-related exceptions are handled by GameRule.
    """
    count = 0

    for dr, dc in DIRECTIONS:
        line = _extract_local_line(board, move, player, dr, dc)

        groups = _find_free_threes(line)
        count += len(groups)

        if count >= DOUBLE_THREE_COUNT:
            return True

    return False



CAPTURE_DIRECTIONS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def update_board(
    board: np.ndarray,
    move: tuple[int, int],
    current_player: int = 1,
) -> tuple[np.ndarray, int]:
    """Place a stone and capture surrounded opponent pairs.

    Returns:
        A new board and the number of captured stones.
    """
    new_board = board.copy()
    rows, cols = board.shape
    row, col = move

    if current_player not in (1, -1):
        return new_board, 0

    if not (0 <= row < rows and 0 <= col < cols):
        return new_board, 0

    if new_board[row, col] != EMPTY_CELL:
        return new_board, 0

    new_board[row, col] = current_player

    opponent_player = -current_player
    captured = 0

    for dr, dc in CAPTURE_DIRECTIONS:
        r1, c1 = row + dr, col + dc
        r2, c2 = row + 2 * dr, col + 2 * dc
        r3, c3 = row + 3 * dr, col + 3 * dc

        if not (0 <= r3 < rows and 0 <= c3 < cols):
            continue

        if (
            new_board[r1, c1] == opponent_player
            and new_board[r2, c2] == opponent_player
            and new_board[r3, c3] == current_player
        ):
            new_board[r1, c1] = EMPTY_CELL
            new_board[r2, c2] = EMPTY_CELL
            captured += 2

    return new_board, captured
