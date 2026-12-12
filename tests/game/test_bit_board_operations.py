import unittest

from srcs.constants import BLACK, WHITE, GRID_SIZE, DIRECTIONS

from srcs.game.bit_wise.constants import (
    LAST_INDEX,
    BOARD_MASK,
    LINE_MASKS,
    LINE_LENGTHS,
    POSITION_TABLE,
)

from srcs.game.bit_wise.bit_board import (
    BitBoard,
    DirectionBits,
)

from srcs.game.bit_wise.operations import (
    get_stone,
    is_empty,
    update_bit_board,
    check_bit_board_line,
    is_full,
    generate_capture_candidates,
)


Move = tuple[int, int]

CENTER = (9, 9)

EXPECTED_DIRECTIONS = (
    (0, 1),
    (1, 0),
    (1, 1),
    (1, -1),
)

ALL_DIRECTIONS = (
    (0, 1),
    (0, -1),
    (1, 0),
    (-1, 0),
    (1, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
)


def create_board(
    black: tuple[Move, ...] = (),
    white: tuple[Move, ...] = (),
) -> BitBoard:
    """Create a test board independently of production operations."""

    sizes = (
        GRID_SIZE,
        GRID_SIZE,
        2 * GRID_SIZE - 1,
        2 * GRID_SIZE - 1,
    )

    black_lines = [[0] * size for size in sizes]
    white_lines = [[0] * size for size in sizes]

    for stones, lines in (
        (black, black_lines),
        (white, white_lines),
    ):
        for row, col in stones:
            lines[0][row] |= 1 << col
            lines[1][col] |= 1 << row

            lines[2][row - col + GRID_SIZE - 1] |= (
                1 << min(row, col)
            )

            lines[3][row + col] |= (
                1 << min(row, GRID_SIZE - 1 - col)
            )

    directions = [
        DirectionBits(
            black=tuple(black_lines[d]),
            white=tuple(white_lines[d]),
        )
        for d in range(4)
    ]

    return BitBoard(
        horizontal=directions[0],
        vertical=directions[1],
        diagonal=directions[2],
        anti_diagonal=directions[3],
    )


class BitBoardTestCase(unittest.TestCase):
    """Common assertions for bitboard operations."""

    def assert_move_result(
        self,
        board: BitBoard,
        move: Move,
        stone: int,
        expected_board: BitBoard,
        expected_captured: int = 0,
    ) -> None:

        result = update_bit_board(board, move, stone)

        self.assertIsNotNone(result)

        if result is None:
            self.fail(f"Unexpected illegal move: {move}")

        updated_board, captured_positions = result

        self.assertEqual(updated_board, expected_board)
        self.assertEqual(len(captured_positions), expected_captured)

        self.assertIsNot(updated_board, board)


class TestConstants(unittest.TestCase):

    def test_grid_size(self):
        self.assertEqual(GRID_SIZE, 19)

    def test_last_index(self):
        self.assertEqual(LAST_INDEX, 18)

    def test_board_mask(self):
        self.assertEqual(BOARD_MASK, (1 << 19) - 1)

    def test_directions_order(self):
        self.assertEqual(
            tuple(DIRECTIONS),
            EXPECTED_DIRECTIONS,
        )

    def test_line_masks(self):
        for length in range(GRID_SIZE + 1):
            with self.subTest(length=length):
                self.assertEqual(
                    LINE_MASKS[length],
                    (1 << length) - 1,
                )

    def test_line_lengths(self):
        straight = (GRID_SIZE,) * GRID_SIZE

        diagonal = (
            tuple(range(1, GRID_SIZE + 1))
            + tuple(range(GRID_SIZE - 1, 0, -1))
        )

        self.assertEqual(tuple(LINE_LENGTHS[0]), straight)
        self.assertEqual(tuple(LINE_LENGTHS[1]), straight)
        self.assertEqual(tuple(LINE_LENGTHS[2]), diagonal)
        self.assertEqual(tuple(LINE_LENGTHS[3]), diagonal)

    def test_position_table_dimensions(self):
        self.assertEqual(len(POSITION_TABLE), GRID_SIZE)

        for row in POSITION_TABLE:
            self.assertEqual(len(row), GRID_SIZE)

    def test_position_table_all_intersections(self):
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                with self.subTest(row=row, col=col):

                    expected = (
                        (row, 1 << col),
                        (col, 1 << row),
                        (
                            row - col + GRID_SIZE - 1,
                            1 << min(row, col),
                        ),
                        (
                            row + col,
                            1 << min(
                                row,
                                GRID_SIZE - 1 - col,
                            ),
                        ),
                    )

                    self.assertEqual(
                        POSITION_TABLE[row][col],
                        expected,
                    )

    def test_position_table_direction_consistency(self):
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                for d, (dr, dc) in enumerate(
                    EXPECTED_DIRECTIONS
                ):
                    next_row = row + dr
                    next_col = col + dc

                    if not (
                        0 <= next_row < GRID_SIZE
                        and 0 <= next_col < GRID_SIZE
                    ):
                        continue

                    index, mask = POSITION_TABLE[row][col][d]

                    next_index, next_mask = (
                        POSITION_TABLE[next_row][next_col][d]
                    )

                    with self.subTest(
                        row=row,
                        col=col,
                        direction=d,
                    ):
                        self.assertEqual(index, next_index)
                        self.assertEqual(mask << 1, next_mask)


class TestGetStone(unittest.TestCase):

    def test_empty_intersection(self):
        board = BitBoard.empty()

        self.assertEqual(get_stone(board, CENTER), 0)

    def test_black_stone(self):
        board = create_board(black=(CENTER,))

        self.assertEqual(get_stone(board, CENTER), BLACK)

    def test_white_stone(self):
        board = create_board(white=(CENTER,))

        self.assertEqual(get_stone(board, CENTER), WHITE)

    def test_corner_intersections(self):
        corners = (
            (0, 0),
            (0, 18),
            (18, 0),
            (18, 18),
        )

        board = create_board(black=corners)

        for move in corners:
            with self.subTest(move=move):
                self.assertEqual(
                    get_stone(board, move),
                    BLACK,
                )

    def test_out_of_bounds(self):
        board = BitBoard.empty()

        for move in (
            (-1, 0),
            (0, -1),
            (19, 0),
            (0, 19),
        ):
            with self.subTest(move=move):
                with self.assertRaises(ValueError):
                    get_stone(board, move)


class TestIsEmpty(unittest.TestCase):

    def test_empty_intersection(self):
        self.assertTrue(
            is_empty(BitBoard.empty(), CENTER)
        )

    def test_black_intersection(self):
        board = create_board(black=(CENTER,))

        self.assertFalse(is_empty(board, CENTER))

    def test_white_intersection(self):
        board = create_board(white=(CENTER,))

        self.assertFalse(is_empty(board, CENTER))

    def test_out_of_bounds(self):
        board = BitBoard.empty()

        for move in (
            (-1, 0),
            (0, -1),
            (19, 0),
            (0, 19),
        ):
            with self.subTest(move=move):
                self.assertFalse(is_empty(board, move))


class TestStonePlacement(BitBoardTestCase):

    def test_place_black_stone(self):
        self.assert_move_result(
            board=BitBoard.empty(),
            move=CENTER,
            stone=BLACK,
            expected_board=create_board(black=(CENTER,)),
        )

    def test_place_white_stone(self):
        self.assert_move_result(
            board=BitBoard.empty(),
            move=CENTER,
            stone=WHITE,
            expected_board=create_board(white=(CENTER,)),
        )

    def test_all_intersections(self):
        board = BitBoard.empty()

        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                move = (row, col)

                for stone in (BLACK, WHITE):
                    with self.subTest(move=move, stone=stone):

                        expected = (
                            create_board(black=(move,))
                            if stone == BLACK
                            else create_board(white=(move,))
                        )

                        self.assert_move_result(
                            board,
                            move,
                            stone,
                            expected,
                        )

    def test_preserve_existing_stones(self):
        board = create_board(
            black=((0, 0),),
            white=((18, 18),),
        )

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            create_board(
                black=((0, 0), CENTER),
                white=((18, 18),),
            ),
        )

    def test_occupied_intersection(self):
        board = create_board(black=(CENTER,))

        for stone in (BLACK, WHITE):
            with self.subTest(stone=stone):
                self.assertIsNone(
                    update_bit_board(board, CENTER, stone)
                )

    def test_invalid_stone(self):
        board = BitBoard.empty()

        for stone in (0, 2, -2):
            with self.subTest(stone=stone):
                self.assertIsNone(
                    update_bit_board(board, CENTER, stone)
                )

    def test_out_of_bounds(self):
        board = BitBoard.empty()

        for move in (
            (-1, 0),
            (0, -1),
            (19, 0),
            (0, 19),
        ):
            with self.subTest(move=move):
                self.assertIsNone(
                    update_bit_board(board, move, BLACK)
                )

    def test_original_board_is_unchanged(self):
        board = create_board(black=((0, 0),))

        snapshot = create_board(black=((0, 0),))

        result = update_bit_board(board, CENTER, WHITE)

        self.assertIsNotNone(result)
        self.assertEqual(board, snapshot)

    def test_structural_sharing_without_capture(self):
        board = create_board(white=((0, 0),))

        result = update_bit_board(board, CENTER, BLACK)

        self.assertIsNotNone(result)

        if result is None:
            self.fail("Unexpected illegal move")

        updated, _ = result

        for name in (
            "horizontal",
            "vertical",
            "diagonal",
            "anti_diagonal",
        ):
            with self.subTest(direction=name):
                self.assertIs(
                    getattr(board, name).white,
                    getattr(updated, name).white,
                )


class TestCapture(BitBoardTestCase):

    def test_capture_all_eight_directions(self):
        row, col = CENTER

        for dr, dc in ALL_DIRECTIONS:

            first = (row + dr, col + dc)

            second = (
                row + 2 * dr,
                col + 2 * dc,
            )

            anchor = (
                row + 3 * dr,
                col + 3 * dc,
            )

            for stone in (BLACK, WHITE):
                with self.subTest(
                    direction=(dr, dc),
                    stone=stone,
                ):
                    if stone == BLACK:
                        board = create_board(
                            black=(anchor,),
                            white=(first, second),
                        )

                        expected = create_board(
                            black=(CENTER, anchor),
                        )
                    else:
                        board = create_board(
                            black=(first, second),
                            white=(anchor,),
                        )

                        expected = create_board(
                            white=(CENTER, anchor),
                        )

                    self.assert_move_result(
                        board,
                        CENTER,
                        stone,
                        expected,
                        expected_captured=2,
                    )

    def test_capture_multiple_pairs(self):
        board = create_board(
            black=((9, 6), (9, 12)),
            white=(
                (9, 7),
                (9, 8),
                (9, 10),
                (9, 11),
            ),
        )

        expected = create_board(
            black=((9, 6), CENTER, (9, 12)),
        )

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            expected,
            expected_captured=4,
        )

    def test_capture_all_eight_pairs(self):
        row, col = CENTER

        anchors = []
        opponents = []

        for dr, dc in ALL_DIRECTIONS:
            anchors.append(
                (row + 3 * dr, col + 3 * dc)
            )

            opponents.extend((
                (row + dr, col + dc),
                (row + 2 * dr, col + 2 * dc),
            ))

        board = create_board(
            black=tuple(anchors),
            white=tuple(opponents),
        )

        expected = create_board(
            black=tuple(anchors) + (CENTER,),
        )

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            expected,
            expected_captured=16,
        )

    def test_cannot_capture_single_stone(self):
        board = create_board(
            black=((9, 11),),
            white=((9, 10),),
        )

        expected = create_board(
            black=(CENTER, (9, 11)),
            white=((9, 10),),
        )

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            expected,
        )

    def test_cannot_capture_three_consecutive_stones(self):
        opponents = (
            (9, 10),
            (9, 11),
            (9, 12),
        )

        board = create_board(
            black=((9, 13),),
            white=opponents,
        )

        expected = create_board(
            black=(CENTER, (9, 13)),
            white=opponents,
        )

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            expected,
        )

    def test_capture_at_board_boundary(self):
        board = create_board(
            black=((0, 3),),
            white=((0, 1), (0, 2)),
        )

        expected = create_board(
            black=((0, 0), (0, 3)),
        )

        self.assert_move_result(
            board,
            (0, 0),
            BLACK,
            expected,
            expected_captured=2,
        )

    def test_no_automatic_self_capture(self):
        board = create_board(
            black=((9, 10),),
            white=((9, 8), (9, 11)),
        )

        expected = create_board(
            black=(CENTER, (9, 10)),
            white=((9, 8), (9, 11)),
        )

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            expected,
        )

    def test_capture_preserves_unrelated_stones(self):
        board = create_board(
            black=((9, 12), (0, 0)),
            white=((9, 10), (9, 11), (18, 18)),
        )

        expected = create_board(
            black=(CENTER, (9, 12), (0, 0)),
            white=((18, 18),),
        )

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            expected,
            expected_captured=2,
        )

    def test_capture_does_not_modify_original_board(self):
        board = create_board(
            black=((9, 12),),
            white=((9, 10), (9, 11)),
        )

        snapshot = create_board(
            black=((9, 12),),
            white=((9, 10), (9, 11)),
        )

        result = update_bit_board(board, CENTER, BLACK)

        self.assertIsNotNone(result)
        self.assertEqual(board, snapshot)


class TestDoubleThree(BitBoardTestCase):

    def test_single_free_three_is_legal(self):
        black = ((9, 8), (9, 10))

        board = create_board(black=black)

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            create_board(black=black + (CENTER,)),
        )

    def test_straight_double_three_is_illegal(self):
        board = create_board(
            black=(
                (9, 8),
                (9, 10),
                (8, 9),
                (10, 9),
            ),
        )

        self.assertIsNone(
            update_bit_board(board, CENTER, BLACK)
        )

    def test_white_double_three_is_illegal(self):
        board = create_board(
            white=(
                (9, 8),
                (9, 10),
                (8, 9),
                (10, 9),
            ),
        )

        self.assertIsNone(
            update_bit_board(board, CENTER, WHITE)
        )

    def test_broken_double_three_is_illegal(self):
        board = create_board(
            black=(
                (9, 7),
                (9, 10),
                (7, 9),
                (10, 9),
            ),
        )

        self.assertIsNone(
            update_bit_board(board, CENTER, BLACK)
        )

    def test_diagonal_double_three_is_illegal(self):
        board = create_board(
            black=(
                (8, 8),
                (10, 10),
                (8, 10),
                (10, 8),
            ),
        )

        self.assertIsNone(
            update_bit_board(board, CENTER, BLACK)
        )

    def test_blocked_three_is_legal(self):
        black = (
            (9, 8),
            (9, 10),
            (8, 9),
            (10, 9),
        )

        white = ((9, 7),)

        board = create_board(
            black=black,
            white=white,
        )

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            create_board(
                black=black + (CENTER,),
                white=white,
            ),
        )

    def test_overlapping_windows_count_as_one_three(self):
        black = ((9, 8), (9, 10))

        board = create_board(black=black)

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            create_board(black=black + (CENTER,)),
        )

    def test_existing_unrelated_free_three(self):
        black = (
            (2, 2),
            (2, 3),
            (2, 4),
            (9, 8),
            (9, 10),
        )

        board = create_board(black=black)

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            create_board(black=black + (CENTER,)),
        )

    def test_board_boundary_is_not_empty(self):
        black = (
            (0, 0),
            (0, 2),
            (1, 1),
            (2, 1),
        )

        board = create_board(black=black)

        self.assert_move_result(
            board,
            (0, 1),
            BLACK,
            create_board(
                black=black + ((0, 1),),
            ),
        )

    def test_capture_induced_double_three_is_legal(self):
        black = (
            (9, 8),
            (9, 10),
            (8, 9),
            (7, 9),
            (6, 12),
        )

        white = (
            (8, 10),
            (7, 11),
        )

        board = create_board(
            black=black,
            white=white,
        )

        # Separate, explicitly constructed capture-induced
        # double-three fixture.
        black = (
            (9, 7),
            (9, 8),
            (7, 9),
            (8, 9),
            (12, 9),
        )

        white = (
            (10, 9),
            (11, 9),
        )

        board = create_board(
            black=black,
            white=white,
        )

        expected = create_board(
            black=black + (CENTER,),
        )

        self.assert_move_result(
            board,
            CENTER,
            BLACK,
            expected,
            expected_captured=2,
        )

    def test_illegal_move_preserves_original_board(self):
        black = (
            (9, 8),
            (9, 10),
            (8, 9),
            (10, 9),
        )

        board = create_board(black=black)

        snapshot = create_board(black=black)

        self.assertIsNone(
            update_bit_board(board, CENTER, BLACK)
        )

        self.assertEqual(board, snapshot)


class TestCheckBitBoardLine(unittest.TestCase):

    def test_empty_board(self):
        board = BitBoard.empty()

        self.assertFalse(
            check_bit_board_line(board, BLACK)
        )

        self.assertFalse(
            check_bit_board_line(board, WHITE)
        )

    def test_five_stones_all_directions(self):
        for dr, dc in EXPECTED_DIRECTIONS:
            stones = tuple(
                (9 + i * dr, 9 + i * dc)
                for i in range(5)
            )

            for stone in (BLACK, WHITE):
                with self.subTest(
                    direction=(dr, dc),
                    stone=stone,
                ):
                    board = (
                        create_board(black=stones)
                        if stone == BLACK
                        else create_board(white=stones)
                    )

                    self.assertTrue(
                        check_bit_board_line(board, stone)
                    )

                    self.assertFalse(
                        check_bit_board_line(board, -stone)
                    )

    def test_four_stones_are_not_five(self):
        board = create_board(
            black=tuple((9, col) for col in range(4)),
        )

        self.assertFalse(
            check_bit_board_line(board, BLACK)
        )

    def test_six_or_more_stones(self):
        for length in range(6, GRID_SIZE + 1):
            with self.subTest(length=length):
                board = create_board(
                    black=tuple(
                        (9, col)
                        for col in range(length)
                    ),
                )

                self.assertTrue(
                    check_bit_board_line(board, BLACK)
                )

    def test_interrupted_alignment(self):
        board = create_board(
            black=(
                (9, 5),
                (9, 6),
                (9, 7),
                (9, 9),
                (9, 10),
            ),
        )

        self.assertFalse(
            check_bit_board_line(board, BLACK)
        )

    def test_opponent_interrupts_alignment(self):
        board = create_board(
            black=(
                (9, 5),
                (9, 6),
                (9, 7),
                (9, 9),
                (9, 10),
            ),
            white=((9, 8),),
        )

        self.assertFalse(
            check_bit_board_line(board, BLACK)
        )

    def test_alignment_at_board_boundary(self):
        board = create_board(
            black=tuple(
                (18, col)
                for col in range(14, 19)
            ),
        )

        self.assertTrue(
            check_bit_board_line(board, BLACK)
        )

    def test_no_wrapping_between_rows(self):
        board = create_board(
            black=(
                (0, 16),
                (0, 17),
                (0, 18),
                (1, 0),
                (1, 1),
            ),
        )

        self.assertFalse(
            check_bit_board_line(board, BLACK)
        )


class TestIsFull(unittest.TestCase):

    def test_empty_board(self):
        self.assertFalse(is_full(BitBoard.empty()))

    def test_partially_occupied_board(self):
        board = create_board(black=(CENTER,))

        self.assertFalse(is_full(board))

    def test_full_board(self):
        black = []
        white = []

        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                if (row + col) % 2 == 0:
                    black.append((row, col))
                else:
                    white.append((row, col))

        board = create_board(
            black=tuple(black),
            white=tuple(white),
        )

        self.assertTrue(is_full(board))

    def test_one_empty_intersection(self):
        stones = tuple(
            (row, col)
            for row in range(GRID_SIZE)
            for col in range(GRID_SIZE)
            if (row, col) != CENTER
        )

        board = create_board(black=stones)

        self.assertFalse(is_full(board))


class TestGenerateCaptureCandidates(unittest.TestCase):

    def test_empty_board(self):
        board = BitBoard.empty()

        self.assertEqual(
            generate_capture_candidates(board, BLACK),
            (),
        )

    def test_capture_candidates_all_directions(self):
        row, col = CENTER

        for dr, dc in ALL_DIRECTIONS:

            opponents = (
                (row + dr, col + dc),
                (row + 2 * dr, col + 2 * dc),
            )

            anchor = (
                row + 3 * dr,
                col + 3 * dc,
            )

            for stone in (BLACK, WHITE):
                with self.subTest(
                    direction=(dr, dc),
                    stone=stone,
                ):
                    board = (
                        create_board(
                            black=(anchor,),
                            white=opponents,
                        )
                        if stone == BLACK
                        else create_board(
                            black=opponents,
                            white=(anchor,),
                        )
                    )

                    self.assertEqual(
                        generate_capture_candidates(
                            board,
                            stone,
                        ),
                        (CENTER,),
                    )

    def test_duplicate_candidates_are_removed(self):
        board = create_board(
            black=((9, 6), (9, 12)),
            white=(
                (9, 7),
                (9, 8),
                (9, 10),
                (9, 11),
            ),
        )

        self.assertEqual(
            generate_capture_candidates(board, BLACK),
            (CENTER,),
        )

    def test_multiple_candidates_are_sorted(self):
        board = create_board(
            black=((2, 5), (15, 5)),
            white=(
                (2, 3),
                (2, 4),
                (15, 3),
                (15, 4),
            ),
        )

        self.assertEqual(
            generate_capture_candidates(board, BLACK),
            ((2, 2), (15, 2)),
        )

    def test_occupied_intersection_is_not_candidate(self):
        board = create_board(
            black=((9, 12),),
            white=(
                CENTER,
                (9, 10),
                (9, 11),
            ),
        )

        self.assertNotIn(
            CENTER,
            generate_capture_candidates(board, BLACK),
        )

    def test_single_stone_is_not_capture_candidate(self):
        board = create_board(
            black=((9, 11),),
            white=((9, 10),),
        )

        self.assertEqual(
            generate_capture_candidates(board, BLACK),
            (),
        )

    def test_capture_candidate_at_boundary(self):
        board = create_board(
            black=((0, 3),),
            white=((0, 1), (0, 2)),
        )

        self.assertEqual(
            generate_capture_candidates(board, BLACK),
            ((0, 0),),
        )

    def test_candidates_are_empty_intersections(self):
        board = create_board(
            black=((9, 6), (9, 12)),
            white=(
                (9, 7),
                (9, 8),
                (9, 10),
                (9, 11),
            ),
        )

        candidates = generate_capture_candidates(
            board,
            BLACK,
        )

        for move in candidates:
            with self.subTest(move=move):
                self.assertTrue(is_empty(board, move))


if __name__ == "__main__":
    unittest.main()
