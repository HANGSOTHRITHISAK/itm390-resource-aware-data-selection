# Compare answer-extraction rules on saved development outputs.
"""Rescore saved development generations without changing the pilot's parser."""

import argparse
import json
from pathlib import Path
import re

from .evaluate_pilot import ORIGINAL
from .random_pilot import FINAL_MARKER, NUMBER, numeric_answer
from .readiness import ROOT, write_new


BOLD_CONCLUSION = re.compile(r"(?:(?P<cue>So|Therefore|Thus|Hence),\s+[^*\d]+?)?"
                             r"\*\*(?P<body>[^*]+)\*\*\.?", re.I)
VALUE = re.compile(rf"(?<![\w.,/+\-])\$?(?P<value>{NUMBER}(?:\s*/\s*{NUMBER})?)"
                   r"(?![\w,/+\-]|\.\d)")


def numeric_answer_v2(text, *, ended_with_eos):
    """Additionally accept a completed, unambiguous bold final assertion."""
    original = numeric_answer(text)
    if original is not None or not ended_with_eos or FINAL_MARKER.search(text):
        return original
    lines = text.strip().splitlines()
    match = BOLD_CONCLUSION.fullmatch(lines[-1].strip()) if lines else None
    if not match:
        return None
    body = match["body"].replace(r"\$", "$")
    standalone = numeric_answer(body)
    if standalone is not None:
        return standalone
    # Prose needs a conclusion cue or a completed bold monetary assertion.
    if not (match["cue"] or body.endswith(".")) or re.search(r"[:=<>%]|\b(?:or|between)\b", body, re.I):
        return None
    values = list(VALUE.finditer(body))
    if len(values) != 1:
        return None
    value, = values
    if not match["cue"] and not value[0].startswith("$"):
        return None
    if re.search(r"\d", body[:value.start()] + body[value.end():]):
        return None
    return numeric_answer(value["value"])


# Read the saved prediction rows in their original order.
def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


# Compare original and revised parser scores on exactly the same generated text.
def rescore(rows):
    scored = []
    for row in rows:
        prediction = numeric_answer_v2(row["generated"], ended_with_eos=row["eos"])
        scored.append({"family_id": row["family_id"], "original": row["prediction"], "revised": prediction,
                       "original_correct": row["correct"], "revised_correct": prediction == row["reference"]})
    return {"questions": len(scored), "original_correct": sum(row["original_correct"] for row in scored),
            "revised_correct": sum(row["revised_correct"] for row in scored),
            "revised_parsed": sum(row["revised"] is not None for row in scored), "predictions": scored}


# Classify parsing failures after checking that the adapter replay matches the pilot.
def diagnose(output):
    original = read_jsonl(ORIGINAL / "development-predictions.jsonl")
    adapter = read_jsonl(output / "adapter-sequential-predictions.jsonl")
    base = read_jsonl(output / "base-sequential-predictions.jsonl")
    if len(original) != 32 or len(base) != 32 or len(adapter) != 32:
        raise ValueError("full development generations required")
    if any(any(old[key] != replay[key] for key in ("family_id", "generated", "prediction", "correct"))
           for old, replay in zip(original, adapter, strict=True)):
        raise ValueError("original and replayed adapter outputs differ; replay stop metadata cannot annotate the original")
    failures = []
    for index, row in enumerate(adapter, 1):
        if row["prediction"] is not None:
            continue
        revised = numeric_answer_v2(row["generated"], ended_with_eos=row["eos"])
        # Temporarily treat the text as finished to diagnose the effect of a generation cutoff.
        visible = numeric_answer_v2(row["generated"], ended_with_eos=True)
        if revised is not None:
            category = "answer_present_not_recognized"
        elif row["generation_cap"] and visible is not None:
            category = "answer_present_not_recognized_at_generation_limit"
        elif row["generation_cap"]:
            category = "output_truncated_at_generation_limit"
        else:
            category = "missing_or_unrecognized_final_answer"
        failures.append({"question_index": index, "family_id": row["family_id"], "category": category,
                         "output_tokens": row["output_tokens"], "eos": row["eos"],
                         "generation_cap": row["generation_cap"], "visible_numeric_candidate": visible,
                         "revised_prediction": revised, "last_line": row["generated"].strip().split("\n")[-1]})
    write_new(output / "parser-diagnostics.json", {
        "policy": "development diagnostic only; numeric_answer_v1 remains the comparison policy",
        "adapter_original_failures": failures, "base": rescore(base), "adapter": rescore(adapter),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output.resolve()
    if path.parent != ROOT / "artifacts" or path == ORIGINAL.parent:
        parser.error("choose an evaluation directory under repository artifacts")
    diagnose(path)
