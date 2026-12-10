
from dataclasses import dataclass
from srcs.constants import GRID_SIZE
from typing import NamedTuple


class DirectionBits(NamedTuple):
    """Bitmasks for black and white stones in one direction."""
    black: tuple[int, ...]
    white: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BitBoard:
    """Immutable directional bitboard for a 19x19 Gomoku board.

    Stores the positions of black and white stones separately
    within a single board object.

    Each integer represents a line of the board using individual
    bits, where:
        1: A stone belonging to the corresponding player.
        0: An opponent's stone or an empty intersection.

    The same board information is stored in four directions
    to optimize pattern detection and board evaluation:

        Direction       Lines per player
        --------------------------------
        Horizontal      19
        Vertical        19
        Diagonal        37
        Anti-diagonal   37
        --------------------------------
        Total          112

    Each direction contains two named tuples of integers:
        black: Bitmasks representing black stones.
        white: Bitmasks representing white stones.

    In total, 224 integer elements represent the 361 intersections
    of the board from four different directions.

    Empty intersections are not stored separately. They can be
    calculated using bitwise operations on both players' bitmasks.

    This redundant representation reduces the need for repeated
    board traversal and line extraction, allowing efficient
    pattern detection through bitwise operations.

    The board is immutable to preserve independent game states
    during Minimax search.
    """

    horizontal: DirectionBits
    vertical: DirectionBits
    diagonal: DirectionBits
    anti_diagonal: DirectionBits

    @classmethod
    def empty(cls) -> "BitBoard":
        """Create an empty board with all bits set to zero."""
        straight = (0,) * GRID_SIZE
        diagonal = (0,) * (2 * GRID_SIZE - 1)

        return cls(
            horizontal=DirectionBits(black=straight, white=straight),
            vertical=DirectionBits(black=straight, white=straight),
            diagonal=DirectionBits(black=diagonal, white=diagonal),
            anti_diagonal=DirectionBits(black=diagonal, white=diagonal),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (GRID_SIZE, GRID_SIZE)
