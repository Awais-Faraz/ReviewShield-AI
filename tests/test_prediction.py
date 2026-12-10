import io
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.predict import load_model, predict

def test_predict_after_reload():
    r = predict(["Great product, works well.", "", "zzqx vvkp", None], load_model())
    assert [x["prediction"] == "No text" for x in r] == [False, True, False, True]
    assert 0 <= r[2]["confidence"] <= 1
    assert len(pd.read_csv(io.StringIO(pd.DataFrame(r).to_csv(index=False)))) == 4

def test_all_pages():
    at = AppTest.from_file("../app.py", default_timeout=90).run()
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception and not at.error, page
    at.sidebar.radio[0].set_value("Review Analyzer").run()
    at.text_area[0].input("Love it! Best ever, must buy!")
    at.button[0].click().run()
    assert not at.exception
