from dataclasses import dataclass
import numpy as np

from srcs.constants import BLACK, WHITE, EMPTY_CELL
from srcs.game.bit_wise.bit_board import BitBoard

@dataclass(frozen=True, eq=False)
class BitBoardGameState:
    """Represent a game state using a bit board."""

    board: BitBoard
    captures: tuple[int, int] = (0, 0)
    current_turn: int = BLACK
    last_move: tuple[int, int] | None = None
    pending_winner: int | None = None
    winner: int | None = None
    stone_counts: tuple[int, int] = (0, 0)

    @classmethod
    def initial(cls) -> "BitBoardGameState":
        """Create an initial game state."""
        return cls(board=BitBoard.empty())


    def stone_at(self, row: int, col: int) -> int:
        mask = 1 << col

        if self.board.horizontal.black[row] & mask:
            return BLACK

        if self.board.horizontal.white[row] & mask:
            return WHITE

        return EMPTY_CELL
