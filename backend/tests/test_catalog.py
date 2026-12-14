from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from backend.catalog import catalog, filtered, upload
from backend.recommender import rank, validate
from configuration.config import DATA, SAMPLE, ROOT
from machine_learning.features import encode, features


@pytest.fixture(scope="module")
def products():
    items = catalog(DATA / "sample.csv", SAMPLE)
    return items, np.stack(list(encode(items, "quick"))), np.array([i["id"] for i in items])


def test_sample(products):
    items, vectors, ids = products
    assert len(items) == 41 and vectors.shape == (41, 420)
    validate(vectors, ids, items, "quick")


@pytest.mark.parametrize("fault", ["duplicate", "missing", "width", "nan", "zero", "order"])
def test_invalid_index(products, fault):
    items, matrix, keys = products
    vectors, ids = matrix.copy(), keys.copy()
    if fault == "duplicate":
        ids[0] = ids[1]
    elif fault == "missing":
        ids = ids[:-1]
    elif fault == "order":
        ids = ids[::-1]
    elif fault == "width":
        vectors = vectors[:, :-1]
    elif fault == "nan":
        vectors[0, 0] = np.nan
    else:
        vectors[0] = 0
    with pytest.raises(ValueError):
        validate(vectors, ids, items, "quick")


def test_upload_and_rank(products):
    items, vectors, ids = products
    for i, item in enumerate(items):
        file = BytesIO(item["path"].read_bytes())
        file.size = len(file.getvalue())
        query = features(upload(file), "quick")
        results = rank(items, vectors, items, query)
        assert results[0]["score"] == pytest.approx(1, abs=1e-5)
        assert any(x["id"] == ids[i] and x["score"] > .999 for x in results)


def test_filter_before_ranking(products):
    items, vectors, ids = products
    subset = filtered(items, {"articleType": ["Tshirts"]})
    results = rank(items, vectors, subset, vectors[0], ids[0])
    assert results and all(r["articleType"] == "Tshirts" and r["id"] != ids[0] for r in results)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert not filtered(items, {"season": ["nonexistent"]})


def test_image_limits():
    file = BytesIO()
    Image.new("RGB", (8, 8)).save(file, format="GIF")
    for size in (len(file.getvalue()), 11 * 1024**2):
        file.size = size
        with pytest.raises(ValueError):
            upload(file)


def test_csv_title(tmp_path):
    (tmp_path / "1.jpg").touch()
    csv = tmp_path / "styles.csv"
    csv.write_text("id,articleType,baseColour,season,usage,productDisplayName\n1,Tee,Red,,,Red, White\n")
    assert catalog(csv, tmp_path)[0]["title"] == "Red, White"


def test_ui():
    app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=90).run()
    assert not app.exception and not app.error
    assert any("Collection · 41" in m.value for m in app.markdown)
    next(b for b in app.button if b.label == "Find similar").click().run()
    assert any("Closest matches · 40" in m.value for m in app.markdown)
    app.multiselect[0].select("Tshirts").run()
    assert not app.error and not app.exception
    next(b for b in app.button if b.label == "Reset all").click().run()
    assert any("Collection · 41" in m.value for m in app.markdown)
