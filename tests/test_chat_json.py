import unittest

import client.litellm as lm


def _mock(text: str):
    """Возвращает контекстный менеджер: lm.chat -> константа text."""
    import contextlib

    @contextlib.contextmanager
    def _cm():
        orig = lm.chat
        lm.chat = lambda *a, **k: text
        try:
            yield
        finally:
            lm.chat = orig
    return _cm()


class TestChatJson(unittest.TestCase):
    """12.03.2026: судья возвращает два JSON-объекта подряд — парсим первый."""

    def test_plain_json(self):
        with _mock('{"verdict": "correct", "accuracy": 1}'):
            self.assertEqual(lm.chat_json("m", "p"),
                             {"verdict": "correct", "accuracy": 1})

    def test_leading_text(self):
        with _mock('Вот результат:\n{"a": 1}'):
            self.assertEqual(lm.chat_json("m", "p"), {"a": 1})

    def test_doubled_json(self):
        t = ('{"verdict": "correct", "accuracy": 1, "reason": "ok"}\n'
             '{"verdict": "correct", "accuracy": 1, "reason": "ok"}')
        with _mock(t):
            r = lm.chat_json("m", "p")
        self.assertEqual(r["verdict"], "correct")

    def test_json_array_not_accepted(self):
        with _mock('[1, 2, 3]'):
            with self.assertRaises(ValueError):
                lm.chat_json("m", "p")

    def test_no_json_raises(self):
        with _mock("просто текст без json"):
            with self.assertRaises(ValueError):
                lm.chat_json("m", "p")


if __name__ == "__main__":
    unittest.main()