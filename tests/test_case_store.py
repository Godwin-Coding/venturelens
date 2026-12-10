from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.audit.case_store import load_case, save_case


class CaseStoreTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.sqlite"
            case_id = save_case(path, {"company_name": "Example", "probability": 0.2}, "m1", "d1")
            self.assertEqual(load_case(path, case_id)["company_name"], "Example")


if __name__ == "__main__":
    unittest.main()
