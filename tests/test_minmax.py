
def test_sibling_nodes(self) -> None:
    state = self._create_state(
        black=((9, 7), (9, 8)),
    )

    self.evaluator.initialize(state)

    original_scores = self.evaluator._line_scores.copy()
    original_total = self.evaluator._total_score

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
                self.assertEqual(
                    self.evaluator.score_board(
                        next_state, BLACK
                    ),
                    self.evaluator.score_board_full(
                        next_state, BLACK
                    ),
                )

            finally:
                self.evaluator.unmake()

            np.testing.assert_array_equal(
                self.evaluator._line_scores,
                original_scores,
            )

            self.assertEqual(
                self.evaluator._total_score,
                original_total,
            )

            self.assertFalse(
                self.evaluator._undo_stack
            )