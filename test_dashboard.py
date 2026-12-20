import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class DashboardTest(unittest.TestCase):

    def setUp(self):
        self.app = AppTest.from_file(
            str(Path(__file__).with_name("app.py")),
            default_timeout=60
        ).run()

    def check_errors(self):
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(len(self.app.error), 0)

    def widget(self, elements, label):
        matches = [w for w in elements if w.label == label]
        self.assertEqual(
            len(matches), 1,
            f"Expected exactly one widget: {label}"
        )
        return matches[0]

    def navigate(self, page):
        nav = self.widget(self.app.sidebar.radio, "Research")
        nav.set_value(page).run()
        self.check_errors()
        print(f"PASS: Page {page}")

    def change(self, kind, label, value):
        widget = self.widget(getattr(self.app, kind), label)
        widget.set_value(value).run()
        self.check_errors()

        updated = self.widget(getattr(self.app, kind), label)
        self.assertEqual(updated.value, value)
        print(f"PASS: {label} = {value}")

    def test_pages(self):
        expected = [
            "Executive Overview",
            "Asset Analytics",
            "Portfolio Optimization",
            "Backtesting",
            "Risk Analytics",
            "Stress Testing",
            "Methodology"
        ]

        nav = self.widget(self.app.sidebar.radio, "Research")
        self.assertCountEqual(nav.options, expected)

        for page in expected:
            with self.subTest(page=page):
                self.navigate(page)

    def test_interactions(self):
        self.navigate("Backtesting")

        self.change("radio", "Returns basis", "Gross")
        self.change("radio", "Returns basis", "Net")

        self.change("select_slider", "Commission (bps)", 100)
        self.change("select_slider", "Commission (bps)", 0)
        self.change("select_slider", "Commission (bps)", 10)

        strategy = self.widget(
            self.app.selectbox, "Sensitivity strategy"
        )
        self.change(
            "selectbox", "Sensitivity strategy",
            strategy.options[-1]
        )

        self.navigate("Stress Testing")

        scenario = self.widget(
            self.app.selectbox, "Hypothetical scenario"
        )
        self.change(
            "selectbox", "Hypothetical scenario",
            scenario.options[-1]
        )

        self.change(
            "number_input",
            "Illustrative initial capital (currency units)",
            2000000.0
        )

        portfolio = self.widget(
            self.app.selectbox, "Attribution portfolio"
        )
        self.change(
            "selectbox", "Attribution portfolio",
            portfolio.options[-1]
        )

        self.navigate("Risk Analytics")

        portfolio = self.widget(
            self.app.selectbox, "Static portfolio"
        )
        self.change(
            "selectbox", "Static portfolio",
            portfolio.options[-1]
        )


if __name__ == "__main__":
    unittest.main()
