"""Open every screen with the model that ships in the repository."""

import pytest
from streamlit.testing.v1 import AppTest

from pumphealth.config import ROOT
from pumphealth.predict import predict

APP = ROOT / "app"


@pytest.fixture(autouse=True)
def app_folder_on_path(monkeypatch):
    monkeypatch.syspath_prepend(str(APP))


@pytest.mark.parametrize("screen", sorted(path.name for path in (APP / "screens").glob("*.py")))
def test_screen_opens(screen):
    app = AppTest.from_file(str(APP / "screens" / screen), default_timeout=60).run()
    assert not app.exception
    assert len(app.title) == 1


def test_dry_pump_is_reported_as_not_working():
    app = AppTest.from_file(str(APP / "screens" / "one_pump.py"), default_timeout=60).run()
    next(box for box in app.selectbox if box.label == "Water quantity").select("dry").run()
    assert not app.exception
    assert any("Not working" in text.value for text in app.markdown)


def test_shipped_model_reads_the_example_file(pumps):
    assert predict(pumps)["prediction"].nunique() > 1
