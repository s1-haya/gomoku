import unittest


def make_line_from_str(pattern: str) -> tuple[int, int, int]:
    """
    Convert a visual line string into (my_bits, opp_bits, length).
    Characters:
      '.' -> empty
      '1' -> own stone
      '2' -> opponent stone
    Bit 0 corresponds to index 0 (leftmost character).
    """
    my = 0
    opp = 0
    for idx, ch in enumerate(pattern):
        if ch == "1":
            my |= 1 << idx
        elif ch == "2":
            opp |= 1 << idx
    return my, opp, len(pattern)


LINE_MASKS = tuple((1 << length) - 1 for length in range(20))

C3_POS_MASK = tuple(
    (
        (1 << (p - 1) if p >= 1 else 0)
        | (1 << (p - 2) if p >= 2 else 0)
        | (1 << (p - 3) if p >= 3 else 0)
    )
    for p in range(19)
)


def _is_open4_at(my2: int, empty2: int, start: int) -> bool:
    """Return True if the 6 cells starting at `start` form a true open-4 (011110)."""
    return bool(
        ((empty2 >> start) & 1)
        and (((my2 >> (start + 1)) & 0b1111) == 0b1111)
        and ((empty2 >> (start + 5)) & 1)
    )


def count_new_c3(my: int, opponent: int, pos: int, length: int = 19) -> int:
    """
    Return the number of true consecutive open-3s (01110) on this line (0 or 1)
    that include the newly placed stone at `pos` and can become an open-4 (011110).
    """
    empty = ~(my | opponent) & LINE_MASKS[length]

    # 1. Detect all 01110 patterns (empty at i and i+4; own stones at i+1..i+3).
    c3 = empty & (my >> 1) & (my >> 2) & (my >> 3) & (empty >> 4)

    # 2. Keep only patterns that use the newly placed stone at `pos`.
    c3 &= C3_POS_MASK[pos]
    if not c3:
        return 0

    # At most one consecutive open-3 on a single line can contain `pos`.
    i = (c3 & -c3).bit_length() - 1

    # 3. Check if placing at the left end `i` yields a true open-4 at (i-1 .. i+4).
    if i >= 1 and _is_open4_at(my | (1 << i), empty & ~(1 << i), i - 1):
        return 1

    # 4. Check if placing at the right end `i+4` yields a true open-4 at (i .. i+5).
    if i + 5 < length and _is_open4_at(my | (1 << (i + 4)), empty & ~(1 << (i + 4)), i):
        return 1

    return 0


class TestCountNewC3(unittest.TestCase):
    def test_valid_consecutive_open3(self) -> None:
        # ".111.." (length 6) has room on the right to form open-4 (011110) at indices 0..5.
        my, opp, length = make_line_from_str(".111..")
        for pos in (1, 2, 3):
            with self.subTest(pos=pos):
                self.assertEqual(count_new_c3(my, opp, pos, length), 1)

    def test_existing_open3_not_counted_for_unrelated_move(self) -> None:
        # Left side has ".111." (indices 0..4), right side gets a new stone at index 8.
        my, opp, length = make_line_from_str(".111...1.")
        self.assertEqual(count_new_c3(my, opp, 8, length), 0)

    def test_011101110_overlong_extension_is_excluded(self) -> None:
        # ".111.111." -> filling index 4 creates 7-in-a-row rather than open-4 (011110).
        my, opp, length = make_line_from_str(".111.111.")
        self.assertEqual(count_new_c3(my, opp, 3, length), 0)
        self.assertEqual(count_new_c3(my, opp, 5, length), 0)

    def test_blocked_by_opponent_stone_on_one_side(self) -> None:
        # Left end is blocked by opponent stone '2'.
        my, opp, length = make_line_from_str("2111.")
        self.assertEqual(count_new_c3(my, opp, 2, length), 0)

    def test_pseudo_open3_with_outer_stone_not_forming_open4(self) -> None:
        # "1.111." -> filling index 1 produces "11111." (not 011110).
        my, opp, length = make_line_from_str("1.111.")
        self.assertEqual(count_new_c3(my, opp, 3, length), 0)

    def test_board_edge_boundary(self) -> None:
        # "111." at index 0..2 has no left cell outside index 0,
        # so it is closed on the left edge and not a true open-3.
        my, opp, length = make_line_from_str("111..")
        self.assertEqual(count_new_c3(my, opp, 1, length), 0)


if __name__ == "__main__":
    unittest.main()