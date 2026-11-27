# Apply the same batching, answer parser and correctness criterion to each model.
"""Shared frozen evaluation path. Callers supply questions in frozen split order."""

import re

from .evaluate_pilot import generate_group
from .evaluation_diagnostics import BOLD_CONCLUSION, numeric_answer_v2
from .random_pilot import FINAL_MARKER, numeric_answer


PARSER_VERSION = "numeric_answer_v3"
BOXED_NUMBER = re.compile(r"\\boxed\{([^{}]+)\}")


def boxed_final_answer(text):
    """Accept one explicit numeric box in a standalone or finished bold conclusion."""
    lines = text.strip().splitlines()
    if not lines or FINAL_MARKER.search(text):
        return None
    line = lines[-1].strip()
    bold = BOLD_CONCLUSION.fullmatch(line)
    field = bold["body"] if bold else line
    if field.startswith(r"\(") and field.endswith(r"\)"):
        field = field[2:-2].strip()
    matches = list(BOXED_NUMBER.finditer(field))
    if len(matches) != 1:
        return None
    match, = matches
    # Reject boxes surrounded by competing numbers or ambiguous answer wording.
    surroundings = field[:match.start()] + field[match.end():]
    if surroundings.strip() and (not bold or not (bold["cue"] or field.endswith("."))
                                 or re.search(r"[\d:=<>%]|\b(?:or|between)\b", surroundings, re.I)):
        return None
    return numeric_answer(match[1])


def numeric_answer_v3(text, *, ended_with_eos):
    """Accept EOS-completed answers or an already closed explicit numeric field."""
    text = text.replace(r"\$", "$")
    if ended_with_eos:
        prediction = numeric_answer_v2(text, ended_with_eos=True)
        return prediction if prediction is not None else boxed_final_answer(text)
    # At the generation cap, an open numeric field can be a partial number.
    markers = list(FINAL_MARKER.finditer(text))
    if not markers:
        return None
    field = text[markers[-1].end():].lstrip()
    line, newline, _ = field.partition("\n")
    return numeric_answer(line) if newline else None


# Compare the parsed final number with the normalized reference for this question.
def score_frozen(row):
    prediction = numeric_answer_v3(row["generated"], ended_with_eos=row["eos"])
    return {**row, "prediction": prediction, "correct": prediction == row["reference"]}


def evaluate_frozen(model, tokenizer, probes, protocol, deadline):
    """Yield ordered scored batches and timings without selecting or loading a split."""
    batch_size = protocol["batch_size"]
    config = protocol["evaluation"]
    if (protocol["schema_version"] != "itm390-evaluation-protocol-v1"
            or config["answer_extraction"] != PARSER_VERSION
            or batch_size not in (1, 4)
            or tokenizer.eos != protocol["eos_token_id"] or tokenizer.pad != protocol["pad_token_id"]):
        raise ValueError("unsupported frozen evaluation settings")
    model.eval()
    for offset in range(0, len(probes), batch_size):
        rows, timing = generate_group(model, tokenizer, probes[offset:offset + batch_size], config, deadline)
        yield [score_frozen(row) for row in rows], timing
