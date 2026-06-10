"""Per-subject mean baseline for the Predictive AI Evaluation Challenge.

`predict()` returns the training pass rate of the subject named in
`input["subject_content"]`, falling back to the global training mean for any
subject not seen during training. Both quantities are precomputed offline from
the item-cold-start training split and baked into `subject_means.json`.

Schema reminder
---------------
    input.benchmark        e.g. "mmlupro"
    input.condition        e.g. "zero-shot" or "none"
    input.subject_content  text description, beginning with "Name: ..."
    input.item_content     question / prompt text
    labeled                list[dict] | None  (adaptive-labeling channel)

Returns
-------
    Python `float` in [0, 1].
"""

from __future__ import annotations

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Module-level init: runs once when the container starts.
# subject_means.json was computed offline from data/train_df.parquet:
#   {"global_mean": <float>, "subject_means": {<subject_content>: <float>, ...}}
# Keys are the rendered subject_content strings (the "Name: ..." block), so
# they match input["subject_content"] passed by the runtime.
# ---------------------------------------------------------------------------
_MEANS_PATH = Path(__file__).resolve().parent / "subject_means.json"
with open(_MEANS_PATH, "r", encoding="utf-8") as _f:
    _payload = json.load(_f)

_GLOBAL_MEAN: float = float(_payload["global_mean"])
_SUBJECT_MEANS: dict[str, float] = _payload["subject_means"]


def predict(input: dict, labeled: list[dict] | None = None) -> float:
    """Return the per-subject mean pass rate, or the global mean if unseen."""
    subject_content = input.get("subject_content")
    return float(_SUBJECT_MEANS.get(subject_content, _GLOBAL_MEAN))
