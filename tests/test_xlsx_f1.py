import unittest
import tempfile
from pathlib import Path

from generation.xlsx_generator import generate_xlsx_spec
from generation.spec_xlsx import XLSX_SPECS


def _spec(fid: str) -> dict:
    return next(s for s in XLSX_SPECS if s["id"] == fid)


class TestXlsxF1(unittest.TestCase):
    """XLSX-F1 (D4): нет формул, все value-ячейки заполнены,
    computed expected не None."""

    def test_expected_not_none_for_s1_s4(self):
        for fid in ("XLSX-S1", "XLSX-S2", "XLSX-S3", "XLSX-S4"):
            with tempfile.TemporaryDirectory() as tmp:
                path, facts = generate_xlsx_spec(_spec(fid), Path(tmp))
                self.assertTrue(Path(path).exists())
                self.assertTrue(facts)
                for f in facts:
                    self.assertIsNotNone(f["expected"],
                                         f"{fid}/{f['fact_id']}")


if __name__ == "__main__":
    unittest.main()