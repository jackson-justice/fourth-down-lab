import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pandas as pd
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class StreamlitAppTests(unittest.TestCase):
    def test_filters_handle_zero_attempts_and_empty_selections(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            app_path = root / APP.name
            copyfile(APP, app_path)
            app = AppTest.from_file(app_path).run()
            self.assertFalse(app.exception)
            self.assertIn("Build the modeling dataset", app.warning[0].value)

            snapshot = root / "data/processed/fourth_down_modeling.parquet"
            snapshot.parent.mkdir(parents=True)
            pd.DataFrame({
                "season": [2023, 2024], "posteam": ["BUF", "KC"], "ydstogo": [2, 1],
                "yardline_100": [70, 10], "decision": ["punt", "go_for_it"],
                "converted": pd.array([None, 1], dtype="Int64"),
            }).to_parquet(snapshot, index=False)

            app.run()
            app.selectbox[0].select(2023).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[-1].value, "No attempts")
            self.assertEqual(app.dataframe[0].value["Conversion rate"].to_list(), ["—"])

            app.selectbox[1].select("KC").run()
            self.assertFalse(app.exception)
            self.assertIn("No eligible fourth downs", app.info[0].value)
