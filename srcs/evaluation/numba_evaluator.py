import numpy as np

from srcs.constants import BLACK, GRID_SIZE
from srcs.game.bit_wise.constants import (
    LINE_LENGTHS,
    POSITION_TABLE,
)
from srcs.game.bit_wise.state import BitBoardGameState
from srcs.evaluation.base import Evaluator
from srcs.evaluation.numba_bitwise_pattern_detector import (
    initialize_line_scores,
    score_affected_lines,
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
        self._line_scores = np.zeros(
            (LINE_COUNT, 2),
            dtype=np.int64,
        )
        self._total_score = 0
        self._capture_score = 0
        self._undo_stack = []

    def initialize(
        self,
        state: BitBoardGameState,
    ) -> None:
        """Initialize the evaluation cache for a new search."""

        board_lines = self._pack_board(state)

        line_score = initialize_line_scores(
            board_lines,
            FLAT_LINE_LENGTHS,
            self._line_scores,
        )

        self._capture_score = int(self._score_captures(
            state, BLACK
        ))

        self._total_score = int(
            line_score + self._capture_score
        )

        self._undo_stack.clear()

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
        
        line_scores = np.zeros(
            (LINE_COUNT, 2),
            dtype=np.int64
        )

        score_moves_batch(
            board_lines,
            FLAT_LINE_LENGTHS,
            FLAT_POSITION_TABLE,
            moves,
            line_scores
        )

        board_lines = np.zeros(
            (LINE_COUNT, 2),
            dtype=np.int64,
        )

        line_scores = np.empty(
            (LINE_COUNT, 2),
            dtype=np.int64,
        )

        initialize_line_scores(
            board_lines,
            FLAT_LINE_LENGTHS,
            line_scores,
        )

        affected_lines = np.array(
            [9, 28, 56, 93],
            dtype=np.int64,
        )

        board_lines = np.zeros(
            (4, 2),
            dtype=np.int64,
        )

        previous_scores = np.zeros(
            (4, 2),
            dtype=np.int64,
        )

        score_affected_lines(
            board_lines,
            affected_lines,
            FLAT_LINE_LENGTHS,
            previous_scores,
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
        """Return the cached board evaluation.

        Evaluation formulas:
            S_black = L_black - L_white + C_black - C_white
            S_white = -S_black

        Preconditions:
            The evaluation cache must be initialized and
            synchronized with the given game state.

        Time complexity:
            O(1)
        """

        return float(
            self._total_score
            if stone == BLACK
            else -self._total_score
        )

    def score_board_full(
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
            self._line_scores
        )

        return scores.astype(np.float64).tolist()

    @staticmethod
    def _get_affected_lines(
        move: tuple[int, int],
        captured_positions: tuple[tuple[int, int], ...],
    ) -> np.ndarray:
        """
        Return unique line indices affected by a move.

        Fast path:
            Retrieve four unique line indices directly
            when no stones are captured.

        General path:
            Collect and deduplicate all lines affected
            by placed and captured stones.
        """
        row, col = move

        move_lines = FLAT_POSITION_TABLE[row, col, :, 0]
        if not captured_positions:
            return move_lines

        affected_lines = set(
            FLAT_POSITION_TABLE[row, col, :, 0]
        )

        for row, col in captured_positions:
            affected_lines.update(
                FLAT_POSITION_TABLE[row, col, :, 0]
            )

        return np.array(
            # delete sorted for debugging
            sorted(affected_lines),
            dtype=np.int64,
        )

    @staticmethod
    def _pack_affected_lines(
        state: BitBoardGameState,
        affected_lines: np.ndarray,
    ) -> np.ndarray:
        """Pack only the affected directional bitboards."""

        board = state.board

        directions = (
            board.horizontal,
            board.vertical,
            board.diagonal,
            board.anti_diagonal,
        )

        lines = np.empty(
            (len(affected_lines), 2),
            dtype=np.int64,
        )

        for i, index in enumerate(affected_lines):

            if index < LINE_OFFSETS[1]:
                d = 0

            elif index < LINE_OFFSETS[2]:
                d = 1

            elif index < LINE_OFFSETS[3]:
                d = 2

            else:
                d = 3

            local_index = index - LINE_OFFSETS[d]

            direction = directions[d]

            lines[i, 0] = direction.black[local_index]
            lines[i, 1] = direction.white[local_index]

        return lines

    def make(
        self,
        next_state: BitBoardGameState,
        move: tuple[int, int],
        captured_positions: tuple[tuple[int, int], ...],
    ) -> None:
        """Incrementally update the evaluation cache.

        Reevaluate only the lines affected by newly placed
        or captured stones, reusing unaffected line scores.

        Evaluation formulas:
            S_total = L_black - L_white + C_black - C_white

            L_delta = L_new - L_previous
            C_delta = C_new - C_previous

            S_new = S_previous + L_delta + C_delta

        Where:
            S: Total evaluation score.
            L: Line evaluation score.
            C: Capture evaluation score.

            L_previous and L_new represent the score
            differences (BLACK - WHITE) of affected lines.

            C_previous and C_new represent the capture
            score differences (BLACK - WHITE).

        Args:
            next_state: Game state after applying a legal move.
            move: Position of the newly placed stone.
            captured_positions: Positions of captured stones.

        Preconditions:
            The evaluation cache must be initialized and
            synchronized with the parent game state.

        Side effects:
            Updates the affected line scores, total score,
            and capture score in place.
            Pushes previous evaluation data onto the undo
            stack for subsequent restoration by unmake().
        """

        # 1. Identify affected lines.
        affected_lines = self._get_affected_lines(
            move,
            captured_positions,
        )

        # 2. Save previous evaluation scores.
        previous_scores = self._line_scores[
            affected_lines
        ]

        previous_total_score = self._total_score
        previous_capture_score = self._capture_score

        # 3. Extract affected bitboards.
        board_lines = self._pack_affected_lines(
            next_state,
            affected_lines,
        )
    
        # 4. Reevaluate affected lines.
        new_scores, line_delta = score_affected_lines(
            board_lines,
            affected_lines,
            FLAT_LINE_LENGTHS,
            previous_scores
        )

        # 6. Calculate the capture score difference.
        new_capture_score = int(
            self._score_captures(next_state, BLACK)
        )

        capture_delta = (
            new_capture_score - previous_capture_score
        )

        # 7. Prepare the new total score.
        new_total_score = (
            previous_total_score
            + line_delta
            + capture_delta
        )

        # 8. Save undo information.
        self._undo_stack.append(
            (
                affected_lines,
                previous_scores,
                previous_total_score,
                previous_capture_score,
            )
        )

        # 9. Update the evaluation cache.
        self._line_scores[affected_lines] = new_scores

        self._total_score = new_total_score
        self._capture_score = new_capture_score



    def unmake(self) -> None:
        """Restore the previous evaluation cache.

        Restore only the affected line scores and previously
        saved evaluation values without reevaluating the board.

        Restoration formulas:
            L_current[A] = L_previous[A]
            S_current = S_previous
            C_current = C_previous

        Where:
            A: Set of affected line indices.
            L: Individual line scores (BLACK and WHITE).
            S: Total evaluation score.
            C: Capture evaluation score.

        Preconditions:
            The undo stack must contain at least one entry.

        Side effects:
            Pops the latest undo entry and restores the
            previous evaluation cache in place.

        Raises:
            RuntimeError: If the undo stack is empty.
        """

        if not self._undo_stack:
            raise RuntimeError("Undo stack is empty")

        (
            affected_lines,
            previous_scores,
            previous_total_score,
            previous_capture_score,
        ) = self._undo_stack.pop()

        self._line_scores[affected_lines] = previous_scores
        self._total_score = previous_total_score
        self._capture_score = previous_capture_score