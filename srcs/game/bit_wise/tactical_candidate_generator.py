"""Generate geometric tactical moves, not necessarily legal or winning moves.

Each public method scans only the requested tactical category. The caller must
validate moves with GameRule and retain ordinary candidates when no cutoff occurs.
"""
from collections.abc import Callable, Iterator
from srcs.game.base_generator import CandidateGenerator
from srcs.constants import BLACK, WHITE, GRID_SIZE
from srcs.game.bit_wise.constants import LINE_LENGTHS
from srcs.game.bit_wise.state import BitBoardGameState
from srcs.game.bit_wise.generator import BitBoardCandidateGenerator
from numba import njit
import numpy as np


@njit(cache=True, inline="always")
def _to_position(direction: int, line: int, bit: int) -> tuple[int, int]:
    if direction == 0:
        return line, bit
    if direction == 1:
        return bit, line
    if direction == 2:
        offset = line - (GRID_SIZE - 1)
        return bit + max(offset, 0), bit + max(-offset, 0)
    return max(0, line - GRID_SIZE + 1) + bit, min(GRID_SIZE - 1, line) - bit

LINE_MASKS = tuple((1 << n) - 1 for n in range(GRID_SIZE + 1))
POSITION_LOOKUP = tuple(
    tuple(
        tuple(
            _to_position(direction, line, bit)
            for bit in range(length)
        )
        for line, length in enumerate(lengths)
    )
    for direction, lengths in enumerate(LINE_LENGTHS)
)

COLUMN_MASKS = tuple(
    1 << col for col in range(GRID_SIZE)
)

FLAT_LINE_LENGTHS = np.array(
    [
        length
        for direction in LINE_LENGTHS
        for length in direction
    ],
    dtype=np.int64,
)


@njit(cache=True)
def _generate_batch(
    own_lines,
    opponent_lines,
    detector,
    min_own: int,
    min_length: int,
    min_opponent: int,
):
    rows = np.zeros(GRID_SIZE, dtype=np.int64)
    index = 0

    for direction in range(4):
        line_count = (
            GRID_SIZE if direction < 2
            else 2 * GRID_SIZE - 1
        )

        for line in range(line_count):
            length = FLAT_LINE_LENGTHS[index]
            own = own_lines[index]
            opponent = opponent_lines[index]
            index += 1

            if length < min_length:
                continue

            if not _has_min_stones(own, min_own):
                continue

            if min_opponent and not _has_min_stones(
                opponent, min_opponent
            ):
                continue

            mask = detector(own, opponent, length)

            if not mask:
                continue

            # Merge candidate masks.
            if direction == 0:
                rows[line] |= mask
                continue

            for bit in range(length):
                if mask & (1 << bit):
                    row, col = _to_position(
                        direction, line, bit
                    )
                    rows[row] |= 1 << col

    return rows


@njit(cache=True, inline="always")
def _detect_five_candidates(own: int, opponent: int, length: int) -> int:
    """Complete a five-cell window containing four own stones."""
    empty = LINE_MASKS[length] & ~(own | opponent)
    o1, o2, o3, o4 = (own >> 1, own >> 2, own >> 3, own >> 4)
    p01, p12, p23, p34 = own & o1, o1 & o2, o2 & o3, o3 & o4
    return empty & (
        (p12 & p34)
        | ((own & o2 & p34) << 1)
        | ((p01 & p34) << 2)
        | ((p01 & o2 & o4) << 3)
        | ((p01 & p23) << 4)
    )


@njit(cache=True, inline="always")
def _detect_free_four_candidates(own: int, opponent: int, length: int) -> int:
    """Create .XXXX. with the new stone inside the four."""
    empty = LINE_MASKS[length] & ~(own | opponent)
    ends = empty & (empty >> 5)
    a, b, c, d = own >> 1, own >> 2, own >> 3, own >> 4
    return empty & (
        ((ends & b & c & d) << 1)
        | ((ends & a & c & d) << 2)
        | ((ends & a & b & d) << 3)
        | ((ends & a & b & c) << 4)
    )


@njit(cache=True, inline="always")
def _detect_four_candidates(own: int, opponent: int, length: int) -> int:
    """Create a five-cell threat with four stones and one empty winning cell.

    Includes open, closed and broken fours; stages may deduplicate overlaps.
    """
    empty = LINE_MASKS[length] & ~(own | opponent)

    o0, o1, o2, o3, o4 = (
        own, own >> 1, own >> 2, own >> 3, own >> 4
    )
    e0, e1, e2, e3, e4 = (
        empty, empty >> 1, empty >> 2, empty >> 3, empty >> 4
    )

    p01 = o0 & o1
    p12 = o1 & o2
    p23 = o2 & o3
    p34 = o3 & o4

    s01 = e0 & e1 & p23 & o4
    s02 = e0 & e2 & o1 & p34
    s03 = e0 & e3 & p12 & o4
    s04 = e0 & e4 & p12 & o3

    s12 = e1 & e2 & o0 & p34
    s13 = e1 & e3 & o0 & o2 & o4
    s14 = e1 & e4 & o0 & p23

    s23 = e2 & e3 & p01 & o4
    s24 = e2 & e4 & p01 & o3
    s34 = e3 & e4 & p01 & o2

    # Merge patterns before shifting.
    candidates = (
        (s01 | s02 | s03 | s04)
        | ((s01 | s12 | s13 | s14) << 1)
        | ((s02 | s12 | s23 | s24) << 2)
        | ((s03 | s13 | s23 | s34) << 3)
        | ((s04 | s14 | s24 | s34) << 4)
    )

    return candidates & empty


@njit(cache=True, inline="always")
def _detect_free_three_candidates(
    own: int,
    opponent: int,
    length: int,
) -> int:
    """Create three stones in the interior of a six-cell open-four window.

    Includes straight and broken free threes, not rule-level legality checks.
    """
    empty = LINE_MASKS[length] & ~(own | opponent)
    ends = empty & (empty >> 5)

    o1, o2, o3, o4 = (
        own >> 1, own >> 2, own >> 3, own >> 4
    )
    e1, e2, e3, e4 = (
        empty >> 1, empty >> 2, empty >> 3, empty >> 4
    )

    starts = ends & (
        (e1 & e2 & o3 & o4)
        | (e1 & e3 & o2 & o4)
        | (e1 & e4 & o2 & o3)
        | (e2 & e3 & o1 & o4)
        | (e2 & e4 & o1 & o3)
        | (e3 & e4 & o1 & o2)
    )

    span = starts | (starts << 1)
    candidates = (span | (span << 2)) << 1

    return candidates & empty


@njit(cache=True, inline="always")
def _detect_capture_candidates(own: int, opponent: int, length: int) -> int:
    """Complete .OOX or XOO. (X = own, O = opponent)."""
    empty = LINE_MASKS[length] & ~(own | opponent)
    pairs = opponent & (opponent >> 1)
    return empty & (((pairs >> 1) & (own >> 3)) | ((pairs << 2) & (own << 3)))


def _extract_candidate_indices(candidates: int) -> Iterator[int]:
    while candidates:
        lowest = candidates & -candidates
        yield lowest.bit_length() - 1
        candidates ^= lowest


@njit(cache=True, inline="always")
def _has_min_stones(bits: int, minimum: int) -> bool:
    """Check whether the mask contains at least minimum set bits."""
    for _ in range(minimum):
        if not bits:
            return False
        bits &= bits - 1

    return True


class TacticalCandidateGenerator(
    BitBoardCandidateGenerator
):
    """Generate tactical candidates in lazy stages."""

    def __init__(self) -> None:
        super().__init__()
        self.warm_up()

    @staticmethod
    def warm_up() -> None:
        """Compile all tactical batch specializations."""
        own_lines = (0,) * len(FLAT_LINE_LENGTHS)
        opponent_lines = (0,) * len(FLAT_LINE_LENGTHS)

        configurations = (
            (_detect_five_candidates, 4, 5, 0),
            (_detect_free_four_candidates, 3, 6, 0),
            (_detect_four_candidates, 3, 5, 0),
            (_detect_capture_candidates, 1, 4, 2),
            (_detect_free_three_candidates, 2, 6, 0),
        )

        for detector, min_own, min_length, min_opponent in configurations:
            _generate_batch(
                own_lines,
                opponent_lines,
                detector,
                min_own,
                min_length,
                min_opponent,
            )

    def generate(
        self,
        state: BitBoardGameState,
    ) -> Iterator[list[tuple[int, int]]]:
        stone = state.current_turn
        seen: set[tuple[int, int]] = set()

        detectors = (
            self.generate_five_candidates,
            self.generate_free_four_candidates,
            self.generate_four_candidates,
            self.generate_capture_candidates,
            self.generate_free_three_candidates,
        )

        # Generate tactical candidates.
        for detector in detectors:
            for color in (stone, -stone):
                stage = []

                for move in detector(state, color):
                    if move not in seen:
                        seen.add(move)
                        stage.append(move)

                if stage:
                    yield stage

        # Generate remaining geometric candidates.
        for candidates in super().generate(state):
            stage = [
                move for move in candidates
                if move not in seen
            ]

            if stage:
                yield stage

    def generate_five_candidates(self, state: BitBoardGameState, stone: int) -> list[tuple[int, int]]:
        return self._generate(state, stone, _detect_five_candidates, 4, 5)

    def generate_free_four_candidates(self, state: BitBoardGameState, stone: int) -> list[tuple[int, int]]:
        return self._generate(state, stone, _detect_free_four_candidates, 3, 6)

    def generate_four_candidates(self, state: BitBoardGameState, stone: int) -> list[tuple[int, int]]:
        return self._generate(state, stone, _detect_four_candidates, 3, 5)

    def generate_free_three_candidates(self, state: BitBoardGameState, stone: int) -> list[tuple[int, int]]:
        return self._generate(state, stone, _detect_free_three_candidates, 2, 6)

    def generate_capture_candidates(self, state: BitBoardGameState, stone: int) -> list[tuple[int, int]]:
        return self._generate(state, stone, _detect_capture_candidates, 1, 4, 2)

    @staticmethod
    def _generate(
        state: BitBoardGameState,
        stone: int,
        detector: Callable[[int, int, int], int],
        min_own: int,
        min_length: int,
        min_opponent: int = 0,
    ) -> list[tuple[int, int]]:
        if stone not in (BLACK, WHITE):
            raise ValueError("Invalid stone color")

        black_count, white_count = state.stone_counts
        own_count, opponent_count = (
            (black_count, white_count)
            if stone == BLACK
            else (white_count, black_count)
        )

        if own_count < min_own or opponent_count < min_opponent:
            return []

        board = state.board
        directions = (
            board.horizontal,
            board.vertical,
            board.diagonal,
            board.anti_diagonal,
        )

        black_lines = (
            board.horizontal.black
            + board.vertical.black
            + board.diagonal.black
            + board.anti_diagonal.black
        )

        white_lines = (
            board.horizontal.white
            + board.vertical.white
            + board.diagonal.white
            + board.anti_diagonal.white
        )

        own_lines, opponent_lines = (
            (black_lines, white_lines)
            if stone == BLACK
            else (white_lines, black_lines)
        )

        rows = _generate_batch(
            own_lines,
            opponent_lines,
            detector,
            min_own,
            min_length,
            min_opponent,
        )

        return [
            (row, col)
            for row, mask in enumerate(rows)
            for col in _extract_candidate_indices(int(mask))
        ]