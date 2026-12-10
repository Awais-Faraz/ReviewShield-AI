import io, pytest
from src.preprocessing import clean_text
from src.feature_engineering import linguistic_features
from src.dataset_loader import load_dataset

def test_cleaning_and_empty():
    assert clean_text("GREAT Cats! http://x.com") == "great cat !"
    assert clean_text(None) == "" and linguistic_features("")["word_count"] == 0

def test_loader():
    df, r = load_dataset(io.StringIO("Review,Class\na b,CG\na b,CG\nc d,OR\n,OR\n"))
    assert (r["usable"], r["duplicates"], r["missing"]) == (2, 1, 1)

def test_bad_csv():
    for bad in ["", "foo,bar\n1,2\n"]:
        with pytest.raises(ValueError):
            load_dataset(io.StringIO(bad))
