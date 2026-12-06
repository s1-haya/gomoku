
import unittest
from itertools import product
from random import Random

from srcs.evaluation.bitwise_pattern_detector import (
    prepare_line,
    detect_five,
    detect_free_four,
    detect_closed_four,
    detect_broken_four,
    detect_free_three,
    detect_broken_free_three,
    detect_closed_three,
    detect_free_two,
    detect_closed_two,
)


def to_bitmasks(
    line: tuple[int, ...],
) -> tuple[int, int, int]:
    """Convert a traditional line into three bitmasks."""
    own = 0
    blocked = 0
    empty = 0

    for i, cell in enumerate(line):
        if cell == 1:
            own |= 1 << i
        elif cell == -1:
            blocked |= 1 << i
        else:
            empty |= 1 << i

    return own, blocked, empty


class TestBitwisePatternDetector(unittest.TestCase):
    """Test individual bitwise pattern detectors."""

    def test_five(self):
        self.assertEqual(detect_five(0b11111), 0b1)

    def test_five_shifted(self):
        self.assertEqual(detect_five(0b1111100), 0b100)

    def test_five_overlapping(self):
        self.assertEqual(detect_five(0b111111), 0b11)

    def test_five_multiple(self):
        self.assertEqual(
            detect_five(0b11111011111),
            0b1000001,
        )

    def test_five_invalid(self):
        self.assertEqual(detect_five(0b110111), 0)

    def test_free_four(self):
        own, blocked, empty = to_bitmasks(
            (0, 1, 1, 1, 1, 0)
        )

        self.assertEqual(detect_free_four(own, empty), 1)

    def test_free_four_blocked(self):
        own, blocked, empty = to_bitmasks(
            (-1, 1, 1, 1, 1, 0)
        )

        self.assertEqual(detect_free_four(own, empty), 0)

    def test_closed_four_left(self):
        own, blocked, empty = to_bitmasks(
            (-1, 1, 1, 1, 1, 0)
        )

        self.assertEqual(
            detect_closed_four(own, blocked, empty), 1
        )

    def test_closed_four_right(self):
        own, blocked, empty = to_bitmasks(
            (0, 1, 1, 1, 1, -1)
        )

        self.assertEqual(
            detect_closed_four(own, blocked, empty), 1
        )

    def test_closed_four_both_blocked(self):
        own, blocked, empty = to_bitmasks(
            (-1, 1, 1, 1, 1, -1)
        )

        self.assertEqual(
            detect_closed_four(own, blocked, empty), 0
        )

    def test_broken_four(self):
        patterns = (
            (1, 0, 1, 1, 1),
            (1, 1, 0, 1, 1),
            (1, 1, 1, 0, 1),
        )

        for pattern in patterns:
            with self.subTest(pattern=pattern):
                own, blocked, empty = to_bitmasks(pattern)

                self.assertEqual(
                    detect_broken_four(own, empty), 1
                )

    def test_broken_four_blocked_gap(self):
        own, blocked, empty = to_bitmasks(
            (1, 1, -1, 1, 1)
        )

        self.assertEqual(
            detect_broken_four(own, empty), 0
        )

    def test_free_three(self):
        patterns = (
            (0, 0, 1, 1, 1, 0),
            (0, 1, 1, 1, 0, 0),
        )

        for pattern in patterns:
            with self.subTest(pattern=pattern):
                own, blocked, empty = to_bitmasks(pattern)

                self.assertEqual(
                    detect_free_three(own, empty), 1
                )

    def test_free_three_overlapping(self):
        own, blocked, empty = to_bitmasks(
            (0, 0, 1, 1, 1, 0, 0)
        )

        self.assertEqual(
            detect_free_three(own, empty), 0b11
        )

    def test_broken_free_three(self):
        patterns = (
            (0, 1, 0, 1, 1, 0),
            (0, 1, 1, 0, 1, 0),
        )

        for pattern in patterns:
            with self.subTest(pattern=pattern):
                own, blocked, empty = to_bitmasks(pattern)

                self.assertEqual(
                    detect_broken_free_three(own, empty), 1
                )

    def test_closed_three(self):
        patterns = (
            (-1, 1, 1, 1, 0, 0),
            (0, 0, 1, 1, 1, -1),
        )

        for pattern in patterns:
            with self.subTest(pattern=pattern):
                own, blocked, empty = to_bitmasks(pattern)

                self.assertEqual(
                    detect_closed_three(own, blocked, empty),
                    1,
                )

    def test_free_two(self):
        own, blocked, empty = to_bitmasks(
            (0, 0, 1, 1, 0, 0)
        )

        self.assertEqual(detect_free_two(own, empty), 1)

    def test_closed_two(self):
        patterns = (
            (-1, 1, 1, 0, 0, 0),
            (0, 0, 0, 1, 1, -1),
        )

        for pattern in patterns:
            with self.subTest(pattern=pattern):
                own, blocked, empty = to_bitmasks(pattern)

                self.assertEqual(
                    detect_closed_two(own, blocked, empty),
                    1,
                )

    def test_full_line(self):
        own = (1 << 19) - 1

        self.assertEqual(
            detect_five(own).bit_count(), 15
        )


class TestBoundaryHandling(unittest.TestCase):
    """Test blocked boundaries and short directional lines."""

    def test_prepare_empty_line(self):
        own, blocked, empty = prepare_line(0, 0, 5)

        self.assertEqual(own, 0)
        self.assertEqual(blocked, 0b1000001)
        self.assertEqual(empty, 0b0111110)

    def test_prepare_occupied_line(self):
        own, blocked, empty = prepare_line(
            0b00110,
            0b01000,
            5,
        )

        self.assertEqual(own, 0b0001100)
        self.assertEqual(blocked, 0b1010001)
        self.assertEqual(empty, 0b0100010)

    def test_masks_do_not_overlap(self):
        own, blocked, empty = prepare_line(
            0b00110,
            0b01000,
            5,
        )

        self.assertEqual(own & blocked, 0)
        self.assertEqual(own & empty, 0)
        self.assertEqual(blocked & empty, 0)

    def test_masks_cover_padded_line(self):
        own, blocked, empty = prepare_line(
            0b00110,
            0b01000,
            5,
        )

        self.assertEqual(
            own | blocked | empty,
            0b1111111,
        )

    def test_closed_four_at_left_boundary(self):
        own, blocked, empty = prepare_line(
            0b01111, 0, 5
        )

        self.assertEqual(
            detect_closed_four(own, blocked, empty), 1
        )
        self.assertEqual(detect_free_four(own, empty), 0)

    def test_closed_four_at_right_boundary(self):
        own, blocked, empty = prepare_line(
            0b11110, 0, 5
        )

        self.assertEqual(
            detect_closed_four(own, blocked, empty),
            0b10,
        )
        self.assertEqual(detect_free_four(own, empty), 0)

    def test_short_diagonal(self):
        for length in range(1, 5):
            with self.subTest(length=length):
                own = (1 << length) - 1

                own, blocked, empty = prepare_line(
                    own, 0, length
                )

                self.assertEqual(detect_five(own), 0)
                self.assertEqual(
                    detect_free_four(own, empty), 0
                )



PATTERN_GROUPS = {
    "five": (
        (1, 1, 1, 1, 1),
    ),
    "free_four": (
        (0, 1, 1, 1, 1, 0),
    ),
    "closed_four": (
        (-1, 1, 1, 1, 1, 0),
        (0, 1, 1, 1, 1, -1),
    ),
    "broken_four": (
        (1, 0, 1, 1, 1),
        (1, 1, 0, 1, 1),
        (1, 1, 1, 0, 1),
    ),
    "free_three": (
        (0, 0, 1, 1, 1, 0),
        (0, 1, 1, 1, 0, 0),
    ),
    "broken_free_three": (
        (0, 1, 0, 1, 1, 0),
        (0, 1, 1, 0, 1, 0),
    ),
    "closed_three": (
        (-1, 1, 1, 1, 0, 0),
        (0, 0, 1, 1, 1, -1),
    ),
    "free_two": (
        (0, 0, 1, 1, 0, 0),
    ),
    "closed_two": (
        (-1, 1, 1, 0, 0, 0),
        (0, 0, 0, 1, 1, -1),
    ),
}


def reference_detect(
    line: tuple[int, ...],
    patterns: tuple[tuple[int, ...], ...],
) -> int:
    """Detect patterns using traditional sliding windows."""
    result = 0

    for pattern in patterns:
        length = len(pattern)

        for i in range(len(line) - length + 1):
            if line[i:i + length] == pattern:
                result |= 1 << i

    return result


def bitwise_detect(
    own: int,
    blocked: int,
    empty: int,
) -> dict[str, int]:
    """Run all bitwise pattern detectors."""
    return {
        "five": detect_five(own),
        "free_four": detect_free_four(own, empty),
        "closed_four": detect_closed_four(
            own, blocked, empty
        ),
        "broken_four": detect_broken_four(own, empty),
        "free_three": detect_free_three(own, empty),
        "broken_free_three": detect_broken_free_three(
            own, empty
        ),
        "closed_three": detect_closed_three(
            own, blocked, empty
        ),
        "free_two": detect_free_two(own, empty),
        "closed_two": detect_closed_two(
            own, blocked, empty
        ),
    }


class TestPatternEquivalence(unittest.TestCase):
    """Compare bitwise and sliding-window detection."""

    def assert_equivalent(
        self,
        line: tuple[int, ...],
        padded: bool = False,
    ):
        own, blocked, empty = to_bitmasks(line)

        if padded:
            own, blocked, empty = prepare_line(
                own, blocked, len(line)
            )
            line = (-1,) + line + (-1,)

        actual = bitwise_detect(own, blocked, empty)

        for name, patterns in PATTERN_GROUPS.items():
            expected = reference_detect(line, patterns)

            self.assertEqual(
                actual[name],
                expected,
                msg=(
                    f"Pattern: {name}, "
                    f"Line: {line}, "
                    f"Expected: {expected:b}, "
                    f"Actual: {actual[name]:b}"
                ),
            )

    def test_exhaustive_six_cells(self):
        """Test all possible six-cell configurations."""
        for line in product((-1, 0, 1), repeat=6):
            self.assert_equivalent(line)

    def test_exhaustive_short_lines(self):
        """Test every configuration from length 1 to 5."""
        for length in range(1, 6):
            for line in product((-1, 0, 1), repeat=length):
                self.assert_equivalent(line)

    def test_exhaustive_padded_six_cells(self):
        """Test every six-cell line with board boundaries."""
        for line in product((-1, 0, 1), repeat=6):
            self.assert_equivalent(line, padded=True)

    def test_random_full_lines(self):
        """Test 1,000 reproducible 19-cell configurations."""
        rng = Random(42)

        for _ in range(1000):
            line = tuple(
                rng.choice((-1, 0, 1))
                for _ in range(19)
            )

            self.assert_equivalent(line, padded=True)

    def test_all_directional_line_lengths(self):
        """Test every possible directional line length."""
        rng = Random(42)

        for length in range(1, 20):
            for _ in range(100):
                line = tuple(
                    rng.choice((-1, 0, 1))
                    for _ in range(length)
                )
                self.assert_equivalent(line, padded=True)

if __name__ == "__main__":
    unittest.main()
