from dataclasses import dataclass
import numpy as np
from srcs.constants import (
    BLACK,
    GRID_SIZE,
)

@dataclass(frozen=True)
class GameState:
    board: np.ndarray
    captures: tuple[int, int]
    current_turn: int = BLACK
    last_move: tuple[int, int] | None = None
    pending_winner: int | None = None
    winner: int | None = None

    @classmethod
    def initial(cls) -> "GameState":
        """Create an initial game state."""
        return cls(
            board=np.zeros(
                (GRID_SIZE, GRID_SIZE),
                dtype=int,
            ),
            captures=(0, 0),
        )

from dataclasses import dataclass

# from srcs.gomoku.bit_board import BitBoard


# @dataclass(frozen=True, slots=True)
# class GameState:
#     board: BitBoard
#     captures: tuple[int, int]
#     current_turn: int = 1
#     last_move: tuple[int, int] | None = None
#     pending_winner: int | None = None
#     winner: int | None = None

#     @classmethod
#     def initial(cls) -> "GameState":
#         return cls(
#             board=BitBoard.empty(),
#             captures=(0, 0),
#         )