import unittest

from runner.estimate import _aws_instance


class AwsInstanceTest(unittest.TestCase):
    def test_g7e_uses_exact_two_and_four_gpu_sizes(self) -> None:
        self.assertEqual(
            _aws_instance("rtx6000pro", 2, 2),
            "g7e.12xlarge (2 GPU)",
        )
        self.assertEqual(
            _aws_instance("rtx6000pro", 3, 3),
            "g7e.24xlarge (4 GPU)",
        )

    def test_g6e_skips_nonexistent_two_gpu_size(self) -> None:
        self.assertEqual(
            _aws_instance("l40s", 2, 2),
            "g6e.12xlarge (4 GPU)",
        )
        self.assertEqual(
            _aws_instance("l40s", 4, 4),
            "g6e.12xlarge (4 GPU)",
        )

    def test_range_uses_conservative_gpu_count(self) -> None:
        self.assertEqual(
            _aws_instance("rtx6000pro", 2, 3),
            "g7e.24xlarge (4 GPU)",
        )

    def test_no_single_node_recommendation_for_unbounded_range(self) -> None:
        self.assertEqual(_aws_instance("rtx6000pro", 7, None), "-")


if __name__ == "__main__":
    unittest.main()
