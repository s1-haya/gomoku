import unittest
from dataclasses import replace

import numpy as np

from srcs.constants import BLACK, WHITE
from srcs.game.bit_wise.state import BitBoardGameState
from srcs.game.bit_wise.operations import update_bit_board
from srcs.evaluation.numba_evaluator import (
    NumbaBatchEvaluator,
    LINE_COUNT,
    FLAT_POSITION_TABLE,
)


class TestNumbaBatchEvaluator(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        """Compile Numba functions before running tests."""
        evaluator = NumbaBatchEvaluator()
        evaluator.warm_up()

    def setUp(self) -> None:
        """Create an independent evaluator for each test."""
        self.evaluator = NumbaBatchEvaluator()

    def _create_state(
        self,
        black: tuple[tuple[int, int], ...] = (),
        white: tuple[tuple[int, int], ...] = (),
        captures: tuple[int, int] = (0, 0),
    ) -> BitBoardGameState:
        """Create a game state for evaluation tests."""

        state = BitBoardGameState.initial()
        board = state.board

        for stone, positions in (
            (BLACK, black),
            (WHITE, white),
        ):
            for move in positions:
                result = update_bit_board(
                    board, move, stone
                )

                if result is None:
                    self.fail(f"Invalid test move: {move}")

                board, captured_positions = result

                self.assertFalse(captured_positions)

        return replace(
            state,
            board=board,
            captures=captures,
        )

    def _assert_cache_matches(
        self,
        state: BitBoardGameState,
    ) -> None:
        """Compare cached scores with full board evaluation."""

        expected_black = self.evaluator.score_board_full(
            state, BLACK
        )

        expected_white = self.evaluator.score_board_full(
            state, WHITE
        )

        self.evaluator.initialize(state)

        self.assertEqual(
            self.evaluator._total_score,
            expected_black,
        )

        self.assertEqual(
            -self.evaluator._total_score,
            expected_white,
        )

    def test_empty_board(self) -> None:
        state = self._create_state()

        self._assert_cache_matches(state)

        self.assertEqual(
            self.evaluator._total_score, 0
        )

        np.testing.assert_array_equal(
            self.evaluator._line_scores,
            np.zeros((LINE_COUNT, 2), dtype=np.int64),
        )

    def test_single_stone(self) -> None:
        state = self._create_state(
            black=((9, 9),),
        )

        self._assert_cache_matches(state)

    def test_multiple_stones(self) -> None:
        state = self._create_state(
            black=((9, 8), (9, 9), (9, 10)),
            white=((5, 5), (5, 6)),
        )

        self._assert_cache_matches(state)

    def test_open_three(self) -> None:
        state = self._create_state(
            black=((9, 8), (9, 9), (9, 10)),
        )

        self._assert_cache_matches(state)

        self.assertEqual(
            self.evaluator._total_score,
            1000,
        )

    def test_open_four(self) -> None:
        state = self._create_state(
            black=((9, 7), (9, 8), (9, 9), (9, 10)),
        )

        self._assert_cache_matches(state)

        self.assertEqual(
            self.evaluator._total_score,
            100000,
        )

    def test_capture_scores(self) -> None:
        cases = (
            ((0, 0), 0),
            ((2, 0), 500),
            ((4, 0), 2000),
            ((6, 0), 10000),
            ((8, 0), 100000),
            ((0, 2), -500),
            ((4, 2), 1500),
            ((2, 4), -1500),
            ((4, 4), 0),
        )

        for captures, expected in cases:
            with self.subTest(captures=captures):
                state = self._create_state(
                    captures=captures,
                )

                self._assert_cache_matches(state)

                self.assertEqual(
                    self.evaluator._total_score,
                    expected,
                )

    def test_line_and_capture_scores(self) -> None:
        state = self._create_state(
            black=((9, 8), (9, 9), (9, 10)),
            captures=(4, 2),
        )

        self._assert_cache_matches(state)

        # Open-three: 1000
        # Capture difference: 2000 - 500
        self.assertEqual(
            self.evaluator._total_score,
            2500,
        )

    def test_white_perspective(self) -> None:
        state = self._create_state(
            white=((9, 8), (9, 9), (9, 10)),
        )

        self._assert_cache_matches(state)

        self.assertEqual(
            self.evaluator._total_score,
            -1000,
        )

    def test_line_scores_shape(self) -> None:
        self.evaluator.initialize(
            self._create_state()
        )

        self.assertEqual(
            self.evaluator._line_scores.shape,
            (112, 2),
        )

    def test_line_scores_dtype(self) -> None:
        self.evaluator.initialize(
            self._create_state()
        )

        self.assertEqual(
            self.evaluator._line_scores.dtype,
            np.dtype(np.int64),
        )

    def test_individual_line_scores(self) -> None:
        state = self._create_state(
            black=((9, 8), (9, 9), (9, 10)),
        )

        self.evaluator.initialize(state)

        expected = np.zeros(
            (LINE_COUNT, 2),
            dtype=np.int64,
        )

        horizontal_index = FLAT_POSITION_TABLE[
            9, 9, 0, 0
        ]

        expected[horizontal_index, 0] = 1000

        np.testing.assert_array_equal(
            self.evaluator._line_scores,
            expected,
        )

    def test_reinitialize(self) -> None:
        state_a = self._create_state(
            black=((9, 8), (9, 9), (9, 10)),
            captures=(4, 0),
        )

        state_b = self._create_state()

        self.evaluator.initialize(state_a)

        self.assertNotEqual(
            self.evaluator._total_score,
            0,
        )

        self.evaluator.initialize(state_b)

        self.assertEqual(
            self.evaluator._total_score,
            0,
        )

        np.testing.assert_array_equal(
            self.evaluator._line_scores,
            np.zeros((LINE_COUNT, 2), dtype=np.int64),
        )

    def test_reuse_line_scores_array(self) -> None:
        state_a = self._create_state()

        state_b = self._create_state(
            black=((9, 8), (9, 9), (9, 10)),
        )

        original_array = self.evaluator._line_scores

        self.evaluator.initialize(state_a)
        self.evaluator.initialize(state_b)

        self.assertIs(
            self.evaluator._line_scores,
            original_array,
        )

    def test_clear_undo_stack(self) -> None:
        state = self._create_state()

        # Simulate an existing undo entry.
        self.evaluator._undo_stack.append(
            (
                np.array([0], dtype=np.int64),
                np.array([[100, 0]], dtype=np.int64),
                100,
            )
        )

        self.evaluator.initialize(state)

        self.assertEqual(
            len(self.evaluator._undo_stack),
            0,
        )

    def test_make_without_capture(self) -> None:
        state = self._create_state(
            black=((9, 7), (9, 8)),
        )

        self.evaluator.initialize(state)

        move = (9, 9)

        result = update_bit_board(
            state.board, move, BLACK
        )

        self.assertIsNotNone(result)

        board, captured_positions = result

        next_state = replace(
            state,
            board=board,
            last_move=move,
            current_turn=WHITE,
        )

        self.evaluator.make(
            next_state,
            move,
            captured_positions,
        )

        expected = self.evaluator.score_board_full(
            next_state, BLACK
        )

        self.assertEqual(
            self.evaluator._total_score,
            expected,
        )

        self.assertEqual(
            len(self.evaluator._undo_stack),
            1,
        )

        reference = NumbaBatchEvaluator()
        reference.initialize(next_state)

        np.testing.assert_array_equal(
            self.evaluator._line_scores,
            reference._line_scores,
        )

    def test_unmake_without_capture(self) -> None:
        state = self._create_state(
            black=((9, 7), (9, 8)),
        )

        self.evaluator.initialize(state)

        previous_scores = self.evaluator._line_scores.copy()
        previous_total = self.evaluator._total_score
        previous_capture = self.evaluator._capture_score

        move = (9, 9)

        result = update_bit_board(
            state.board, move, BLACK
        )

        self.assertIsNotNone(result)

        board, captured_positions = result

        self.assertEqual(captured_positions, ())

        next_state = replace(
            state,
            board=board,
            last_move=move,
            current_turn=WHITE,
        )

        self.evaluator.make(
            next_state,
            move,
            captured_positions,
        )

        self.assertNotEqual(
            self.evaluator._total_score,
            previous_total,
        )

        self.evaluator.unmake()

        np.testing.assert_array_equal(
            self.evaluator._line_scores,
            previous_scores,
        )

        self.assertEqual(
            self.evaluator._total_score,
            previous_total,
        )

        self.assertEqual(
            self.evaluator._capture_score,
            previous_capture,
        )

        self.assertEqual(
            len(self.evaluator._undo_stack),
            0,
        )


    def test_unmake_with_capture(self) -> None:
        state = self._create_state(
            black=((9, 6),),
            white=((9, 7), (9, 8)),
        )

        self.evaluator.initialize(state)

        previous_scores = self.evaluator._line_scores.copy()
        previous_total = self.evaluator._total_score
        previous_capture = self.evaluator._capture_score

        move = (9, 9)

        result = update_bit_board(
            state.board, move, BLACK
        )

        self.assertIsNotNone(result)

        board, captured_positions = result

        self.assertEqual(
            set(captured_positions),
            {(9, 7), (9, 8)},
        )

        next_state = replace(
            state,
            board=board,
            captures=(2, 0),
            last_move=move,
            current_turn=WHITE,
        )

        self.evaluator.make(
            next_state,
            move,
            captured_positions,
        )

        self.assertEqual(
            self.evaluator._capture_score,
            500,
        )

        self.assertEqual(
            self.evaluator._total_score,
            self.evaluator.score_board_full(next_state, BLACK),
        )

        self.evaluator.unmake()

        np.testing.assert_array_equal(
            self.evaluator._line_scores,
            previous_scores,
        )

        self.assertEqual(
            self.evaluator._total_score,
            previous_total,
        )

        self.assertEqual(
            self.evaluator._capture_score,
            previous_capture,
        )

        self.assertFalse(self.evaluator._undo_stack)


    def test_unmake_empty_stack(self) -> None:
        self.evaluator.initialize(
            self._create_state()
        )

        with self.assertRaises(RuntimeError):
            self.evaluator.unmake()


    def test_multiple_make_unmake(self) -> None:
        state = self._create_state()

        self.evaluator.initialize(state)

        snapshots = []

        moves = (
            ((9, 9), BLACK),
            ((10, 9), WHITE),
            ((9, 8), BLACK),
            ((10, 8), WHITE),
            ((9, 7), BLACK),
        )

        for move, stone in moves:
            snapshots.append(
                (
                    self.evaluator._line_scores.copy(),
                    self.evaluator._total_score,
                    self.evaluator._capture_score,
                )
            )

            result = update_bit_board(
                state.board, move, stone
            )

            self.assertIsNotNone(result)

            board, captured_positions = result

            self.assertFalse(captured_positions)

            state = replace(
                state,
                board=board,
                last_move=move,
                current_turn=-stone,
            )

            self.evaluator.make(
                state,
                move,
                captured_positions,
            )

            reference = NumbaBatchEvaluator()
            reference.initialize(state)

            np.testing.assert_array_equal(
                self.evaluator._line_scores,
                reference._line_scores,
            )

            self.assertEqual(
                self.evaluator._total_score,
                reference._total_score,
            )

        for scores, total, capture in reversed(snapshots):
            self.evaluator.unmake()

            np.testing.assert_array_equal(
                self.evaluator._line_scores,
                scores,
            )

            self.assertEqual(
                self.evaluator._total_score,
                total,
            )

            self.assertEqual(
                self.evaluator._capture_score,
                capture,
            )

        self.assertFalse(self.evaluator._undo_stack)

    def test_sibling_nodes(self) -> None:
        """Verify cache consistency when exploring sibling nodes.

        Each child node must be evaluated independently.
        After unmake(), the evaluation cache must be restored
        to the original parent state.

        Invariants:
            S_cached(child) = S_full(child)
            S_cached(parent_after) = S_cached(parent_before)
            L_parent_after = L_parent_before
            C_parent_after = C_parent_before
        """
        state = self._create_state(
            black=((9, 7), (9, 8)),
            captures=(4, 2),
        )

        self.evaluator.initialize(state)

        original_array = self.evaluator._line_scores
        original_scores = original_array.copy()
        original_total = self.evaluator._total_score
        original_capture = self.evaluator._capture_score

        reference = NumbaBatchEvaluator()

        moves = (
            (9, 6),
            (9, 9),
            (8, 8),
            (10, 8),
        )

        for move in moves:
            with self.subTest(move=move):
                result = update_bit_board(
                    state.board,
                    move,
                    BLACK,
                )

                self.assertIsNotNone(result)

                board, captured_positions = result

                self.assertFalse(captured_positions)

                next_state = replace(
                    state,
                    board=board,
                    last_move=move,
                    current_turn=WHITE,
                )

                self.evaluator.make(
                    next_state,
                    move,
                    captured_positions,
                )

                try:
                    # Verify the undo stack size.
                    self.assertEqual(
                        len(self.evaluator._undo_stack),
                        1,
                    )

                    # Compare cached and full evaluation scores.
                    for stone in (BLACK, WHITE):
                        self.assertEqual(
                            self.evaluator.score_board(
                                next_state, stone
                            ),
                            self.evaluator.score_board_full(
                                next_state, stone
                            ),
                        )

                    # Compare individual line scores.
                    reference.initialize(next_state)

                    np.testing.assert_array_equal(
                        self.evaluator._line_scores,
                        reference._line_scores,
                    )

                    # Verify the capture score.
                    self.assertEqual(
                        self.evaluator._capture_score,
                        reference._capture_score,
                    )

                finally:
                    self.evaluator.unmake()

                # Verify restoration of the parent line scores.
                np.testing.assert_array_equal(
                    self.evaluator._line_scores,
                    original_scores,
                )

                # Verify restoration of the total score.
                self.assertEqual(
                    self.evaluator._total_score,
                    original_total,
                )

                # Verify restoration of the capture score.
                self.assertEqual(
                    self.evaluator._capture_score,
                    original_capture,
                )

                # Verify that the original array is reused.
                self.assertIs(
                    self.evaluator._line_scores,
                    original_array,
                )

                # Verify that no undo entries remain.
                self.assertFalse(
                    self.evaluator._undo_stack
                )

if __name__ == "__main__":
    unittest.main()


