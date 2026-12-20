from collections.abc import Iterator

from srcs.constants import GRID_SIZE
from srcs.game.bit_wise.constants import BOARD_MASK
from srcs.game.bit_wise.state import BitBoardGameState
from srcs.game.base_generator import CandidateGenerator


class BitBoardCandidateGenerator(CandidateGenerator[BitBoardGameState]):
    """Generate candidate moves using bitwise operations."""

    def __init__(self, radius: int = 2) -> None:
        if radius < 1:
            raise ValueError("Radius must be positive")

        self._radius = radius

    def generate(
        self,
        state: BitBoardGameState,
    ) -> Iterator[list[tuple[int, int]]]:
        """Yield empty positions near existing stones as a single stage."""

        horizontal = state.board.horizontal
        radius = self._radius

        # Combine black and white stones.
        occupied = tuple(
            black | white
            for black, white in zip(
                horizontal.black,
                horizontal.white,
            )
        )

        # Yield the center for an empty board.
        if not any(occupied):
            center = GRID_SIZE // 2
            yield [(center, center)]
            return

        # Expand occupied positions horizontally.
        expanded = []

        for bits in occupied:
            mask = bits

            for offset in range(1, radius + 1):
                mask |= (bits << offset) | (bits >> offset)

            expanded.append(mask & BOARD_MASK)

        candidates: list[tuple[int, int]] = []

        # Expand vertically and extract empty positions.
        for row in range(GRID_SIZE):
            nearby = 0

            start = max(0, row - radius)
            end = min(GRID_SIZE, row + radius + 1)

            for neighbor in range(start, end):
                nearby |= expanded[neighbor]

            # Exclude occupied intersections.
            matches = nearby & ~occupied[row] & BOARD_MASK

            # Extract candidate coordinates.
            while matches:
                lowest_bit = matches & -matches
                col = lowest_bit.bit_length() - 1

                candidates.append((row, col))

                matches &= matches - 1

        yield candidates
