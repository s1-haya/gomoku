from dataclasses import dataclass
from typing import Protocol, TypeVar

import numpy as np

from srcs.constants import BLACK, GRID_SIZE
from srcs.gomoku.bit_board import BitBoard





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


@dataclass(frozen=True)
class BitBoardGameState:
    """Represent a game state using a directional bitboard."""

    board: BitBoard
    captures: tuple[int, int] = (0, 0)
    current_turn: int = BLACK
    last_move: tuple[int, int] | None = None
    pending_winner: int | None = None
    winner: int | None = None

    @classmethod
    def initial(cls) -> "BitBoardGameState":
        """Create an initial game state."""
        return cls(
            board=BitBoard.empty(),
        )
