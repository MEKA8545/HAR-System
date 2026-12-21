"""Render every HAR Streamlit page without local models or test data.

    python -m unittest tests.gui_app_smoke_test -v
"""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    "◈  Overview",
    "✦  Activity Prediction",
    "▥  Model Comparison",
    "◉  Dataset Explorer",
    "⬡  Project & Methods",
]


class DashboardRenderTest(unittest.TestCase):
    def test_every_page_renders_without_crashing(self):
        test_app = AppTest.from_file(str(ROOT / "gui/app.py"), default_timeout=60)
        test_app.run(timeout=60)
        self.assertFalse(test_app.exception, [str(x.message) for x in test_app.exception])
        self.assertTrue(test_app.sidebar.radio)
        for page in PAGES:
            with self.subTest(page=page):
                test_app.sidebar.radio[0].set_value(page)
                test_app.run(timeout=60)
                self.assertFalse(test_app.exception, [str(x.message) for x in test_app.exception])


if __name__ == "__main__":
    unittest.main()
