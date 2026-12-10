
import unittest
import numpy as np

from srcs.player.basic import Player


class MockPlayer(Player):
    """Concrete implementation of Player for testing."""

    def get_move(self, board: np.ndarray) -> tuple[int, int]:
        return (9, 9)


class TestPlayer(unittest.TestCase):

    def setUp(self):
        """Create a new player before each test."""
        self.player = MockPlayer()

    def test_player_is_abstract(self):
        """Abstract Player cannot be instantiated."""
        with self.assertRaises(TypeError):
            Player()

    def test_get_move_is_required(self):
        """A subclass without get_move remains abstract."""

        class IncompletePlayer(Player):
            pass

        with self.assertRaises(TypeError):
            IncompletePlayer()

    def test_get_move(self):
        """get_move should return the mock position."""
        board = np.zeros((19, 19), dtype=np.int8)

        move = self.player.get_move(board)

        self.assertEqual(move, (9, 9))


if __name__ == "__main__":
    unittest.main()
