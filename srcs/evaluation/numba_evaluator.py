import numpy as np

from srcs.constants import BLACK, GRID_SIZE
from srcs.game.bit_wise.constants import (
    LINE_LENGTHS,
    POSITION_TABLE,
)
from srcs.game.bit_wise.state import BitBoardGameState
from srcs.evaluation.base import Evaluator
from srcs.evaluation.numba_bitwise_pattern_detector import (
    score_patterns_batch,
    score_moves_batch,
)


CAPTURE_SCORES = (
    0,          # 0 captured pairs
    500,        # 1 captured pair
    2_000,      # 2 captured pairs
    10_000,     # 3 captured pairs
    100_000,    # 4 captured pairs
)

LINE_COUNT = (
    2 * GRID_SIZE
    + 2 * (2 * GRID_SIZE - 1)
)

LINE_OFFSETS = (
    0,
    GRID_SIZE,
    2 * GRID_SIZE,
    4 * GRID_SIZE - 1,
)

FLAT_LINE_LENGTHS = np.array(
    [
        length
        for direction in LINE_LENGTHS
        for length in direction
    ],
    dtype=np.int64,
)

FLAT_POSITION_TABLE = np.array(
    [
        [
            [
                (LINE_OFFSETS[d] + index, mask)
                for d, (index, mask) in enumerate(
                    POSITION_TABLE[row][col]
                )
            ]
            for col in range(GRID_SIZE)
        ]
        for row in range(GRID_SIZE)
    ],
    dtype=np.int64,
)

class NumbaBatchEvaluator(
    Evaluator[BitBoardGameState]
):
    """Evaluate BitBoard states using Numba JIT compilation."""

    def __init__(self) -> None:
        self.warm_up()

    @staticmethod
    def warm_up() -> None:
        """Compile scoring functions before AI searches."""

        lines = np.array(
            [[0, 0, GRID_SIZE]],
            dtype=np.int64,
        )

        score_patterns_batch(lines)

        board_lines = np.zeros(
            (LINE_COUNT, 2),
            dtype=np.int64,
        )

        center = GRID_SIZE // 2

        moves = np.array(
            [[center, center]],
            dtype=np.int64,
        )

        score_moves_batch(
            board_lines,
            FLAT_LINE_LENGTHS,
            FLAT_POSITION_TABLE,
            moves,
        )

    def score_move(
        self,
        state: BitBoardGameState,
        move: tuple[int, int],
        stone: int,
    ) -> float:
        """Score the offensive and defensive value of a move.

        The move is assumed to be a legal empty intersection.
        """

        board = state.board
        row, col = move

        directions = (
            board.horizontal,
            board.vertical,
            board.diagonal,
            board.anti_diagonal,
        )

        positions = POSITION_TABLE[row][col]
        is_black = stone == BLACK

        before = np.empty((8, 3), dtype=np.int64)
        after = np.empty((8, 3), dtype=np.int64)

        for d, (index, mask) in enumerate(positions):
            direction = directions[d]

            if is_black:
                own = direction.black[index]
                opponent = direction.white[index]
            else:
                own = direction.white[index]
                opponent = direction.black[index]

            length = LINE_LENGTHS[d][index]

            i = d * 2

            # Current offensive and defensive patterns.
            before[i] = (own, opponent, length)
            before[i + 1] = (opponent, own, length)

            # Simulate the player's move.
            after[i] = (
                own | mask,
                opponent,
                length,
            )

            # Simulate the opponent's potential move.
            after[i + 1] = (
                opponent | mask,
                own,
                length,
            )

        return float(
            score_patterns_batch(after)
            - score_patterns_batch(before)
        )

    def score_board(
        self,
        state: BitBoardGameState,
        stone: int,
    ) -> float:
        """Evaluate the board from the given player's perspective."""

        board = state.board

        directions = (
            board.horizontal,
            board.vertical,
            board.diagonal,
            board.anti_diagonal,
        )

        is_black = stone == BLACK

        own_lines = np.empty(
            (LINE_COUNT, 3),
            dtype=np.int64,
        )

        opponent_lines = np.empty(
            (LINE_COUNT, 3),
            dtype=np.int64,
        )

        i = 0

        for d, direction in enumerate(directions):

            if is_black:
                own = direction.black
                opponent = direction.white
            else:
                own = direction.white
                opponent = direction.black

            for index, (own_bits, opponent_bits) in enumerate(
                zip(own, opponent)
            ):
                length = LINE_LENGTHS[d][index]

                own_lines[i] = (
                    own_bits,
                    opponent_bits,
                    length,
                )

                opponent_lines[i] = (
                    opponent_bits,
                    own_bits,
                    length,
                )

                i += 1

        own_score = score_patterns_batch(own_lines)
        opponent_score = score_patterns_batch(opponent_lines)

        capture_score = self._score_captures(
            state,
            stone,
        )

        return float(
            own_score
            - opponent_score
            + capture_score
        )

    @staticmethod
    def _score_captures(
        state: BitBoardGameState,
        stone: int,
    ) -> int:
        """Evaluate the difference in captured stones."""

        black_captured, white_captured = state.captures

        black_pairs = min(black_captured // 2, 4)
        white_pairs = min(white_captured // 2, 4)

        black_score = CAPTURE_SCORES[black_pairs]
        white_score = CAPTURE_SCORES[white_pairs]

        if stone == BLACK:
            return black_score - white_score

        return white_score - black_score

    @staticmethod
    def _pack_board(
        state: BitBoardGameState,
    ) -> np.ndarray:
        """Convert directional BitBoards into a flat array."""

        board = state.board

        directions = (
            board.horizontal,
            board.vertical,
            board.diagonal,
            board.anti_diagonal,
        )

        lines = np.empty(
            (LINE_COUNT, 2),
            dtype=np.int64,
        )

        for d, direction in enumerate(directions):
            start = LINE_OFFSETS[d]
            end = start + len(direction.black)

            lines[start:end, 0] = direction.black
            lines[start:end, 1] = direction.white

        return lines

    def score_moves(
        self,
        state: BitBoardGameState,
        moves: list[tuple[int, int]],
        stone: int,
    ) -> list[float]:
        """Score candidate moves in a single Numba batch.

        Candidates must be valid empty intersections,
        but they do not have to be legal moves.
        """

        if not moves:
            return []

        board_lines = self._pack_board(state)

        move_array = np.asarray(
            moves,
            dtype=np.int64,
        )

        scores = score_moves_batch(
            board_lines,
            FLAT_LINE_LENGTHS,
            FLAT_POSITION_TABLE,
            move_array,
        )

        return scores.astype(np.float64).tolist()