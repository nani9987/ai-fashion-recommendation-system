"""Run from the project root with python -m streamlit run frontend/app.py."""
import base64
from html import escape
from io import BytesIO
import logging

import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from backend.catalog import catalog, filtered, upload
from backend.recommender import rank, validate
from configuration.config import DATA, FULL, INDEX, ROOT, SAMPLE
from machine_learning.features import encode, features

st.set_page_config(page_title="Form & Hue · Visual search", layout="wide")
st.markdown("<style>" + (ROOT / "frontend/style.css").read_text(encoding="utf-8") + "</style>",
            unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def thumbnail(path, modified):
    with Image.open(path) as image:
        pic = ImageOps.contain(image.convert("RGB"), (240, 220))
        buf = BytesIO()
        pic.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("ascii")


@st.cache_data(show_spinner=False)
def index(items, mode, file, modified):
    if modified:
        with np.load(file, allow_pickle=False) as data:
            vectors, ids = data["vectors"], data["ids"]
    else:
        vectors = np.stack(list(encode(items, mode)))
        ids = np.array([item["id"] for item in items])
    validate(vectors, ids, items, mode)
    return vectors


def choose(key):
    st.session_state.reference = key
    st.session_state.generation += 1
    st.session_state.page = 1


def reset():
    for field in filters:
        st.session_state[field] = []
    choose(None)


def first_page():
    st.session_state.page = 1


st.session_state.setdefault("generation", 0)
st.session_state.setdefault("page", 1)
filters = dict(articleType="Category", baseColour="Colour", season="Season", usage="Occasion")
with st.sidebar:
    st.markdown("### Search settings")
    full = FULL.is_dir() and st.checkbox("Use full catalog", on_change=reset)
    modes = {"Colour & edges · offline": "quick", "ResNet50 · deep learning": "resnet50"}
    mode = modes[st.radio("Visual matching", list(modes), on_change=first_page)]
    if mode == "resnet50":
        st.caption("Requires TensorFlow and ImageNet weights. The first run may download them.")
    st.markdown("### Refine results")
    st.button("Reset all", on_click=reset, use_container_width=True)

items = catalog(DATA / ("styles.csv" if full else "sample.csv"), FULL if full else SAMPLE)
if not items:
    st.warning("No matching images. Switch to the sample catalog or check your image filenames.")
    st.stop()
with st.sidebar:
    selections = {field: st.multiselect(label, sorted({i[field] for i in items}),
                                         key=field, on_change=first_page)
                  for field, label in filters.items()}
    st.caption("Filters apply to browsing and visual matches.")

st.markdown(f"""<div class="mast"><b>FORM <i>&amp;</i> HUE</b><span>VISUAL CATALOG &nbsp; / &nbsp; {len(items):02}</span></div>
<div class="banner"><div class="kicker">THE STYLE FINDER</div>
<h1>Find your <em>match.</em></h1>
<p>Upload a photo or choose a piece below to explore similar styles.</p></div>""",
            unsafe_allow_html=True)
file = st.file_uploader("Search with a photo · JPEG or PNG, up to 10 MiB", type=["jpg", "jpeg", "png"],
                        key="photo" + str(st.session_state.generation), on_change=first_page)
reference = next((i for i in items if i["id"] == st.session_state.get("reference")), None)
matches = filtered(items, selections)
searching = False
if file or reference:
    left, right = st.columns([1, 5])
    right.button("Clear reference", on_click=choose, args=(None,))
    try:
        if file:
            image = upload(file)
        else:
            with Image.open(reference["path"]) as source:
                image = source.convert("RGB")
        left.image(image, width=96)
        right.write("Your upload" if file else reference["title"])
        location = INDEX / (("full" if full else "sample") + "-" + mode + ".npz")
        if full and not location.exists():
            raise ValueError(f"Build the full index first: python -m machine_learning.build_embeddings --full --mode {mode}")
        with st.spinner("Comparing styles…"):
            vectors = index(items, mode, location, location.stat().st_mtime_ns if location.exists() else 0)
            query = features(image, mode) if file else vectors[items.index(reference)]
            matches = rank(items, vectors, matches, query, None if file else reference["id"])
            searching = True
    except Exception as exc:
        logging.exception("Visual comparison failed")
        st.error(str(exc) if isinstance(exc, ValueError) else
                 "Cannot compare this photo. Check the file or switch to offline matching.")
        st.info("Showing filtered products without similarity scores.")

st.markdown(f"### {'Closest matches' if searching else 'Collection'} · {len(matches)}")
if not matches:
    st.info("No products match these filters. Try removing one or reset all.")
else:
    pages = (len(matches) + 11) // 12
    if st.session_state.page > pages:
        st.session_state.page = 1
    if pages > 1:
        st.number_input("Page", 1, pages, key="page")
    start = (st.session_state.page - 1) * 12
    for offset in range(start, min(start + 12, len(matches)), 3):
        for column, item in zip(st.columns(3), matches[offset:min(offset + 3, start + 12)]):
            with column:
                photo = thumbnail(item["path"], item["path"].stat().st_mtime_ns)
                score = f'{item["score"]:.0%} similar' if searching else "#" + item["id"]
                name = escape(item["title"])
                st.markdown(f"""<article class="product"><div class="photo">
                <img alt="{name}" src="data:image/jpeg;base64,{photo}"></div>
                <div class="details"><span>{escape(item['baseColour'])}</span><b>{score}</b></div>
                <div class="name" title="{name}">{name}</div></article>""", unsafe_allow_html=True)
                st.button("Find similar", key="pick" + item["id"], on_click=choose,
                          args=(item["id"],), use_container_width=True)
if searching:
    st.caption("Scores measure cosine similarity with the selected image, not purchase probability.")
