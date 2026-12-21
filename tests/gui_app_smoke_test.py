"""Desktop app visual widget smoke tests, requiring a graphical display.

Use on Windows:
    python -m unittest tests.gui_app_smoke_test -v
Use headless Linux:
    xvfb-run -a python -m unittest tests.gui_app_smoke_test -v
"""
import unittest

from gui.app import HARStudio


class DesktopAppTests(unittest.TestCase):
    def test_render_navigation_without_checkpoints(self):
        app = HARStudio()
        try:
            app.withdraw()
            app.update_idletasks()
            pages = (
                "Overview", "Predict Activity", "Model Comparison",
                "Dataset Explorer", "About the Project",
            )
            for name in pages:
                with self.subTest(page=name):
                    app.show_page(name)
                    app.update_idletasks()
                    self.assertEqual(app.page, name)
            self.assertFalse(app.processing)
        finally:
            app.destroy()


if __name__ == "__main__":
    unittest.main()
