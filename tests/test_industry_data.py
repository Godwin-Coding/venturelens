from __future__ import annotations

import unittest
from pathlib import Path

from src.finance.industry_data import load_damodaran_multiples, multiple_for_industry


class IndustryDataTests(unittest.TestCase):
    def test_versioned_dataset_loads(self):
        path = Path(__file__).parents[1] / "data/reference/damodaran_psdata_2026.xls"
        table = load_damodaran_multiples(path)
        self.assertGreater(len(table), 80)
        self.assertGreater(multiple_for_industry(table, "Healthcare Products"), 0)


if __name__ == "__main__":
    unittest.main()
