"""Headless checks of the Streamlit app with AppTest."""

import sys
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "streamlit_app.py"
DATA = ROOT / "data/processed/fourth_down_modeling.parquet"


@pytest.fixture(autouse=True)
def fresh_app_support():
    """Each test imports app_support from its own app directory."""
    sys.modules.pop("app_support", None)
    yield
    sys.modules.pop("app_support", None)


def test_missing_dataset_shows_build_instructions():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        copyfile(APP, root / APP.name)
        copyfile(ROOT / "app_support.py", root / "app_support.py")
        copytree(ROOT / "app_pages", root / "app_pages")
        app = AppTest.from_file(str(root / APP.name), default_timeout=60).run()
        assert not app.exception
        assert "Build the modeling dataset" in app.warning[0].value


@pytest.mark.skipif(not DATA.is_file(), reason="Modeling dataset not built")
def test_assistant_handles_valid_invalid_and_unsupported_situations():
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not app.exception
    assert [m.label for m in app.metric] == ["Go for it", "Field goal", "Punt"]

    app.select_slider(key="spot").set_value("Opp 3").run()
    app.number_input(key="ydstogo").set_value(10).run()
    assert "cannot exceed" in app.error[0].value

    app.number_input(key="ydstogo").set_value(1).run()
    app.select_slider(key="spot").set_value("Own 10").run()
    assert not app.exception
    assert any("No recommendation" in (w.proto.title or "") or "Not enough" in w.value for w in app.warning)


@pytest.mark.skipif(not DATA.is_file(), reason="Modeling dataset not built")
def test_other_pages_render_and_explorer_handles_empty_selection():
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    for page in ("app_pages/explorer.py", "app_pages/teams.py", "app_pages/decision_map.py", "app_pages/about.py"):
        app.switch_page(page).run()
        assert not app.exception, page
    app.switch_page("app_pages/explorer.py").run()
    app.pills(key="seasons").set_value([]).run()
    assert "No eligible fourth downs" in app.info[0].value
