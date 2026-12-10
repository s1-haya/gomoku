from dataclasses import dataclass
import numpy as np

from srcs.constants import BLACK, GRID_SIZE


@dataclass(frozen=True, eq=False)
class ArrayBoardGameState:
    """Represent a game state using a NumPy array."""

    board: np.ndarray
    captures: tuple[int, int] = (0, 0)
    current_turn: int = BLACK
    last_move: tuple[int, int] | None = None
    pending_winner: int | None = None
    winner: int | None = None

    @classmethod
    def initial(cls) -> "ArrayBoardGameState":
        """Create an initial game state."""
        return cls(
            board=np.zeros(
                (GRID_SIZE, GRID_SIZE),
                dtype=int,
            ),
        )


    def stone_at(self, row: int, col: int) -> int:
        return int(self.board[row, col])
