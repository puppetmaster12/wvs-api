from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple
import openai

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from dotenv import load_dotenv

from sklearn.manifold import MDS
import numpy as np

import json

# ---------- Config & Setup ----------

load_dotenv()
DM_CSV_PATH = os.getenv("DM_CSV_PATH", "data/composite_distance_matrix.csv")
# DIM_CSV_PATH = os.getenv("DIM_CSV_PATH", "data/dimensional_cfst_summary.csv")

app = Flask(__name__)
CORS(app)

openai.api_key = os.environ.get("OPENAI_API_KEY")
RELIGION_DIMENSIONS = [
    "Metaphysics",
    "Cosmology",
    "Anthropology",
    "Soteriology",
    "Ethics & Morality",
    "Praxis",
    "Epistemology",
    "Ecclesiology",
    "Eschatology",
    "Exclusivity",
]

# Global in-memory cache
_DF: pd.DataFrame | None = None
_DIM_DF: pd.DataFrame | None = None
_LABEL_MAP: Dict[str, str] = {}  # normalized_label -> canonical label (as in CSV)
_LAST_MTIME: float | None = None



def _normalize_label(s: str) -> str:
    # Case-insensitive, whitespace-normalized key
    # (e.g., "  Roman  Catholic " -> "roman catholic")
    return " ".join(s.split()).casefold()


def _load_csv(force: bool = False) -> None:
    """Load CSV once (or when changed) into memory and build fast lookup maps."""
    global _DF, _LABEL_MAP, _LAST_MTIME

    if not os.path.exists(DM_CSV_PATH):
        raise FileNotFoundError(f"CSV file not found at: {DM_CSV_PATH}")

    mtime = os.path.getmtime(DM_CSV_PATH)
    if not force and _DF is not None and _LAST_MTIME == mtime:
        return  # Already loaded and unchanged

    df = pd.read_csv(DM_CSV_PATH, index_col=0)
    # dim_df = pd.read_csv(DIM_CSV_PATH, index_col=0)

    # Basic sanity checks
    if df.shape[0] != df.shape[1]:
        raise ValueError("Distance matrix must be square (same number of rows and columns).")

    # Ensure labels match (set equality), not necessarily same order
    if set(df.index.astype(str)) != set(df.columns.astype(str)):
        raise ValueError("Row and column labels must match exactly in the distance matrix.")

    # Enforce numeric dtype
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.isnull().values.any():
        raise ValueError("Distance matrix contains non-numeric values.")

    # Build lookup map (normalized -> canonical)
    label_map = {_normalize_label(lbl): str(lbl) for lbl in df.index.astype(str)}

    _DF = df
    # _DIM_DF = dim_df
    _LABEL_MAP = label_map
    _LAST_MTIME = mtime


def _subset_matrix(requested: List[str], strict: bool) -> Tuple[List[str], pd.DataFrame, List[str]]:
    """Return labels (in requested order, deduped), sub-DF, and list of missing labels."""
    assert _DF is not None and _LABEL_MAP

    seen = set()
    labels: List[str] = []
    missing: List[str] = []

    for raw in requested:
        key = _normalize_label(str(raw))
        if key in seen:
            continue
        seen.add(key)

        canonical = _LABEL_MAP.get(key)
        if canonical is None:
            missing.append(str(raw))
        else:
            labels.append(canonical)

    if strict and missing:
        # Strict mode: fail if any requested label is missing
        raise KeyError(f"The following labels were not found in the matrix: {missing}")

    # If nothing valid was found, return empty submatrix
    if not labels:
        return [], _DF.iloc[0:0, 0:0], missing

    # Reindex both axes by the chosen order
    sub = _DF.loc[labels, labels]
    dist_array = sub.values
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42)
    
    coords = mds.fit_transform(dist_array)
    # dim_sub = _DIM_DF.loc[labels]
    return labels, sub, missing, coords

@app.route("/religion-descriptions", methods=["POST"])
def religion_descriptions():
    data = request.json
    religions = data.get("religions", [])
    if not religions:
        return jsonify({"error": "No religions provided"}), 400

    descriptions = {}
    # for religion in religions:
    #     prompt = (
    #         f"Provide a concise, clear description of {religion} across the following "
    #         f"dimensions: {', '.join(RELIGION_DIMENSIONS)}. Format as a JSON object "
    #         f"with keys as dimensions and values as short descriptions."
    #     )

    #     try:
    #         response = openai.chat.completions.create(
    #             model="gpt-5-mini",
    #             messages=[
    #                 {"role": "system", "content": "You are an expert in comparative religion."},
    #                 {"role": "user", "content": prompt}
    #                 ],
    #         )
    #         text = response.choices[0].message.content

    #         # Try to parse as JSON
    #         import json
    #         try:
    #             desc_json = json.loads(text)
    #         except:
    #             # fallback: wrap entire text in a "Summary" key
    #             desc_json = {"Summary": text}

    #         descriptions[religion] = desc_json

    #     except Exception as e:
    #         descriptions[religion] = {"error": str(e)}
    with open ('data/rel_desc.json', 'r') as f:
        desc_json = json.load(f)
        for religion in religions:
            descriptions[religion] = desc_json.get(religion, {"error": "Description not found"})
            
    return jsonify(descriptions)

@app.before_request
def _hot_reload_if_changed():
    # Reload CSV if it changed on disk, so the API sees fresh data without restart
    _load_csv(force=False)


# ---------- Routes ----------

@app.get("/health")
def health():
    try:
        _load_csv(force=False)
        return jsonify({"status": "ok", "DM_CSV_PATH": DM_CSV_PATH, "last_modified": _LAST_MTIME}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.get("/labels")
def labels():
    """Return the full set of available labels in the matrix."""
    _load_csv(force=False)
    assert _DF is not None
    return jsonify(sorted([str(x) for x in _DF.index.tolist()])), 200


@app.post("/distance-matrix")
def distance_matrix():
    """
    Request body (JSON):
    {
      "religions": ["Christianity","Islam","Hinduism"],
      "strict": false              # optional (default false). If true, 400 when any label missing
    }
    """
    started = time.time()
    try:
        payload = request.get_json(silent=True)
        if not payload or "religions" not in payload or not isinstance(payload["religions"], list):
            return jsonify({
                "error": "invalid_request",
                "message": "Body must be JSON with a 'religions' array."
            }), 400

        strict = bool(payload.get("strict", False))
        _load_csv(force=False)
        labels, sub, missing, coords = _subset_matrix(payload["religions"], strict=strict)

        # Optional: include diagnostics
        resp = {
            "labels": labels,                          # row/column order of the matrix
            "matrix": sub.values.tolist(),             # 2D list of distances
            # "dimensions": dim_sub.reset_index().to_dict(orient="records"),  # list of dicts with dimensions
            "missing": missing,                        # labels not found
            "source": {
                "DM_CSV_PATH": DM_CSV_PATH,
                "last_modified": _LAST_MTIME
            },
            "timing_ms": int((time.time() - started) * 1000)
        }
        status = 200 if (labels or not strict) else 200  # empty matrix is still 200 in non-strict mode
        return jsonify(resp), status

    except KeyError as e:
        return jsonify({"error": "not_found", "message": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "server_error", "message": str(e)}), 500


if __name__ == "__main__":
    # Initial load at startup for faster first request
    _load_csv(force=True)
    app.run(host="0.0.0.0", port=8000, debug=True)
