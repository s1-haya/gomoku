from collections.abc import Iterator

import numpy as np

from srcs.game.array_board.state import ArrayBoardGameState
from srcs.game.base_generator import CandidateGenerator


class ArrayBoardCandidateGenerator(
    CandidateGenerator[ArrayBoardGameState]
):
    """Generate candidate moves using a NumPy board."""

    def __init__(self, radius: int = 2) -> None:
        if radius < 1:
            raise ValueError("Radius must be positive")

        self._radius = radius

    def generate(
        self,
        state: ArrayBoardGameState,
    ) -> Iterator[list[tuple[int, int]]]:
        """Yield empty positions near existing stones as a single stage."""

        board = state.board
        rows, cols = board.shape

        occupied_rows, occupied_cols = np.nonzero(board)

        if len(occupied_rows) == 0:
            yield [(rows // 2, cols // 2)]
            return

        candidates: set[tuple[int, int]] = set()
        radius = self._radius

        for row, col in zip(occupied_rows, occupied_cols):
            row, col = int(row), int(col)

            row_start = max(0, row - radius)
            row_end = min(rows, row + radius + 1)

            col_start = max(0, col - radius)
            col_end = min(cols, col + radius + 1)

            for r in range(row_start, row_end):
                for c in range(col_start, col_end):
                    if board[r, c] == 0:
                        candidates.add((r, c))

        yield sorted(candidates)
