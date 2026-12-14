# Form & Hue

Explore 41 fashion products, filter by category, colour, season and occasion, or use an image to find similar pieces. Pick **Find similar** on a card to try it without an upload. The reference product is excluded from its own results. **Reset all** clears the search and filters.

## Run the sample catalog

Use Python 3.11 from the repository root. In Windows PowerShell run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r configuration/requirements.txt
python -m streamlit run frontend/app.py
```

On macOS or Linux create the environment with `python3.11 -m venv .venv` and activate it with `source .venv/bin/activate`. Open http://localhost:8501. After installing dependencies, the default catalog works offline without Kaggle, TensorFlow or prebuilt vectors.

## Matching modes

- **Colour & edges** uses a 420-value descriptor combining spatial colour, a colour histogram and gradient orientations. It favours appearance and can match unrelated categories. Select a category to narrow the candidates.
- **ResNet50** uses 2,048 pooled ImageNet features from 224 × 224 RGB inputs. Install `python -m pip install -r configuration/requirements-ml.txt` and restart the app. The first use requires internet access unless weights are already in the Keras cache. This option can take longer on CPU.

Both modes filter before cosine ranking. A similarity percentage measures resemblance in the selected feature space. It is not a calibrated probability. Uploads are processed in memory by the Streamlit server. Use JPEG or PNG up to 10 MiB and 20 megapixels.

## Optional indexes and full catalog

The sample index is built on demand and cached. To save an index between sessions use `python -m machine_learning.build_embeddings` or append `--mode resnet50`. Rebuild and restart after changing images or metadata.

For the full [Fashion Product Images dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset), extract the numeric JPGs into `machine_learning/data/images/`. The original styles.csv is included alongside sample.csv. Only matching files appear. The loader rejoins extra fields in unquoted product titles and shows Unknown for missing filter values. Keep the original column order with productDisplayName last.

```bash
python -m machine_learning.build_embeddings --full
python -m machine_learning.build_embeddings --full --mode resnet50
```

Run only the command for your chosen mode. Restart and enable **Use full catalog**. Large catalogs require more memory and time. Index files store vectors and IDs together under machine_learning/embeddings/. Older standalone NPY files must be regenerated. No index is required to browse.

## Project layout

| Component | Responsibility |
| --- | --- |
| frontend/ | Streamlit entry point, product cards, upload and styles |
| backend/ | Catalog parsing, image validation, filtering, ranking and tests |
| machine_learning/ | Sample data, feature extraction and optional index builder |
| configuration/ | Paths, dependency sets and Dockerfile |

Streamlit serves the UI and calls Python functions directly. There is no separate HTTP API. The root .streamlit and .devcontainer folders configure their respective tools.

## Tests and container

```bash
python -m pip install -r configuration/requirements-dev.txt
python -m pytest -q backend/tests
docker build -f configuration/Dockerfile -t form-hue .
docker run --rm -p 127.0.0.1:8501:8501 form-hue
```

The default container includes the offline sample experience. The tests exercise actual sample JPEGs, malformed metadata, invalid indexes, ranking, filtering and Streamlit controls. To check the optional model, build its sample index and confirm the reported shape is (41, 2048).

Source code is MIT licensed. See LICENSE. Dataset and image rights remain with their respective owners.
