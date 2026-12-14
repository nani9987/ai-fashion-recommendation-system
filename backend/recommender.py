import numpy as np


def validate(vectors, ids, expected, mode):
    width = {"quick": 420, "resnet50": 2048}[mode]
    if ids.ndim != 1 or not len(ids) or len(set(ids.tolist())) != len(ids):
        raise ValueError("Missing or duplicate catalog IDs.")
    if ids.tolist() != [item["id"] for item in expected]:
        raise ValueError("Index and catalog differ. Rebuild the index.")
    if vectors.shape != (len(ids), width) or vectors.dtype != np.float32:
        raise ValueError("Invalid embedding shape or dtype.")
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Invalid embedding values.")


def rank(items, vectors, candidates, query, exclude=None):
    positions = {item["id"]: i for i, item in enumerate(items)}
    selected = [item for item in candidates if item["id"] != exclude]
    if not selected:
        return []
    if query.shape != (vectors.shape[1],) or not np.isfinite(query).all() or not np.linalg.norm(query):
        raise ValueError("Cannot compare this image.")
    rows = vectors[[positions[item["id"]] for item in selected]]
    scores = (rows @ (query / np.linalg.norm(query))) / np.linalg.norm(rows, axis=1)
    return [dict(selected[i], score=float(np.clip(scores[i], -1, 1)))
            for i in np.argsort(-scores, kind="stable")]
