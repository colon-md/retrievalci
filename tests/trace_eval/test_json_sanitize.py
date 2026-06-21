from __future__ import annotations

import json
import math
from pathlib import Path

from retrievalci.trace_eval import json_sanitize, write_outputs


def _strict_loads(text: str):
    # Reject the bare NaN/Infinity tokens that Python tolerates but strict
    # JSON parsers (jq, JS, Go) do not.
    def _reject(token: str):
        raise ValueError(f"non-finite JSON token: {token}")

    return json.loads(text, parse_constant=_reject)


def test_json_sanitize_replaces_non_finite_with_none() -> None:
    payload = {"a": math.nan, "b": [1.0, math.inf, {"c": -math.inf}], "d": "x", "e": 2}
    assert json_sanitize(payload) == {
        "a": None,
        "b": [1.0, None, {"c": None}],
        "d": "x",
        "e": 2,
    }


def test_write_outputs_emits_strict_json_for_no_gold_turns(tmp_path: Path) -> None:
    # Turns without gold carry recall=nan internally so _mean() can drop them.
    # The written artifacts must still be valid JSON (None, not the bare NaN
    # token), or strict downstream parsers choke on the metrics.
    per_turn = [
        {
            "session_id": "s1",
            "turn_id": "1",
            "policy": "query_only",
            "query_text": "q",
            "ranked_ids": ["doc_a"],
            "gold_ids": [],
            "recall_at_5": math.nan,
            "recall_at_k": math.nan,
            "zero_recall_at_k": False,
            "drift_at_1": False,
            "stale_at_1": False,
            "false_lead_at_k": False,
        }
    ]
    metrics = {
        "policies": {
            "query_only": {
                "n": 1,
                "recall_at_5": math.nan,
                "recall_at_k": math.nan,
                "zero_recall_at_k": 0.0,
                "drift_at_1": 0.0,
                "stale_at_1": 0.0,
                "false_lead_at_k": 0.0,
            }
        }
    }

    write_outputs(per_turn, metrics, tmp_path)

    rows = [
        _strict_loads(line)
        for line in (tmp_path / "per_turn.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["recall_at_5"] is None
    parsed_metrics = _strict_loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert parsed_metrics["policies"]["query_only"]["recall_at_5"] is None
