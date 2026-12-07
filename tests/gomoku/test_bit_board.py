
import unittest
from dataclasses import FrozenInstanceError

from srcs.constants import GRID_SIZE
from srcs.game.bit_wise.bit_board import BitBoard, DirectionBits


class TestDirectionBits(unittest.TestCase):
    """Test the directional bitmask data structure."""

    def setUp(self):
        self.direction = DirectionBits(
            black=(1, 2, 4),
            white=(8, 16, 32),
        )

    def test_named_access(self):
        self.assertEqual(self.direction.black, (1, 2, 4))
        self.assertEqual(self.direction.white, (8, 16, 32))

    def test_indexed_access(self):
        self.assertEqual(self.direction[0], self.direction.black)
        self.assertEqual(self.direction[1], self.direction.white)

    def test_unpacking(self):
        black, white = self.direction

        self.assertEqual(black, (1, 2, 4))
        self.assertEqual(white, (8, 16, 32))

    def test_immutability(self):
        with self.assertRaises(AttributeError):
            self.direction.black = (0, 0, 0)

    def test_internal_tuple_immutability(self):
        with self.assertRaises(TypeError):
            self.direction.black[0] = 0


class TestBitBoard(unittest.TestCase):
    """Test the immutable directional bitboard."""

    def setUp(self):
        self.board = BitBoard.empty()

        self.directions = (
            self.board.horizontal,
            self.board.vertical,
            self.board.diagonal,
            self.board.anti_diagonal,
        )

    def test_grid_size(self):
        self.assertEqual(GRID_SIZE, 19)

    def test_empty_board_type(self):
        self.assertIsInstance(self.board, BitBoard)

    def test_direction_types(self):
        for direction in self.directions:
            with self.subTest(direction=direction):
                self.assertIsInstance(direction, DirectionBits)

    def test_horizontal_size(self):
        self.assertEqual(
            len(self.board.horizontal.black), GRID_SIZE
        )
        self.assertEqual(
            len(self.board.horizontal.white), GRID_SIZE
        )

    def test_vertical_size(self):
        self.assertEqual(
            len(self.board.vertical.black), GRID_SIZE
        )
        self.assertEqual(
            len(self.board.vertical.white), GRID_SIZE
        )

    def test_diagonal_size(self):
        expected = 2 * GRID_SIZE - 1

        self.assertEqual(
            len(self.board.diagonal.black), expected
        )
        self.assertEqual(
            len(self.board.diagonal.white), expected
        )

    def test_anti_diagonal_size(self):
        expected = 2 * GRID_SIZE - 1

        self.assertEqual(
            len(self.board.anti_diagonal.black), expected
        )
        self.assertEqual(
            len(self.board.anti_diagonal.white), expected
        )

    def test_all_bits_are_zero(self):
        for direction in self.directions:
            for player_bits in direction:
                self.assertTrue(
                    all(bits == 0 for bits in player_bits)
                )

    def test_bitmask_types(self):
        for direction in self.directions:
            for player_bits in direction:
                self.assertIsInstance(player_bits, tuple)

                for bits in player_bits:
                    self.assertIs(type(bits), int)

    def test_total_lines_per_player(self):
        black_lines = sum(
            len(direction.black)
            for direction in self.directions
        )
        white_lines = sum(
            len(direction.white)
            for direction in self.directions
        )

        self.assertEqual(black_lines, 112)
        self.assertEqual(white_lines, 112)

    def test_total_integer_elements(self):
        total = sum(
            len(direction.black) + len(direction.white)
            for direction in self.directions
        )

        self.assertEqual(total, 224)

    def test_board_immutability(self):
        with self.assertRaises(FrozenInstanceError):
            self.board.horizontal = DirectionBits(
                black=(1,) * GRID_SIZE,
                white=(0,) * GRID_SIZE,
            )

    def test_direction_immutability(self):
        with self.assertRaises(AttributeError):
            self.board.horizontal.black = (1,) * GRID_SIZE

    def test_bitmask_immutability(self):
        with self.assertRaises(TypeError):
            self.board.horizontal.black[0] = 1

    def test_empty_board_equality(self):
        another_board = BitBoard.empty()

        self.assertEqual(self.board, another_board)

    def test_independent_board_instances(self):
        another_board = BitBoard.empty()

        self.assertIsNot(self.board, another_board)


if __name__ == "__main__":
    unittest.main()
