# Check frozen answer extraction and batch ordering using synthetic completions.
from types import SimpleNamespace

import pytest

from itm390 import evaluation_protocol as protocol


@pytest.mark.parametrize(("text", "eos", "expected"), [
    ("Work\n#### 1,234", True, "1234"),
    ("Work\n#### 1,234", False, None),
    ("Work\n#### 1,234\n", False, "1234"),
    ("Work\n####\n 1,234\n More unfinished text", False, "1234"),
    ("#### 123\nNew reasoning\n#### 1", False, None),
    (r"Answer: \$1,200.50", True, "2401/2"),
    (r"**He spent \$1,200.50 more.**", True, "2401/2"),
    (r"**He spent \$1,200.50 more.**", False, None),
    ("So, the length is **34 meters**", True, "34"),
    ("So, the length is **34 meters**", False, None),
    ("Reasoning: 400 + 25 = 425", True, None),
    ("Reasoning\n425", True, "425"),
    ("Reasoning\n425\n", False, None),
    ("Therefore, the result is **4 or 6**", True, None),
    ("#### 10 or 15\n", False, None),
    ("####", False, None),
    (r"\(\boxed{1,234}\)", True, "1234"),
    (r"**The total was \(\boxed{1,234}\) dollars.**", True, "1234"),
    (r"**The total was \(\boxed{1,234}\) dollars.**", False, None),
    (r"The intermediate result was \boxed{1,234} dollars.", True, None),
    (r"**The result was \boxed{4} or \boxed{5}.**", True, None),
    (r"**Step 3: calculate \boxed{4}.**", True, None),
])
def test_frozen_numeric_answer(text, eos, expected):
    assert protocol.numeric_answer_v3(text, ended_with_eos=eos) == expected


def test_frozen_evaluator_preserves_order_and_leaves_short_final_batch(monkeypatch):
    seen = []

    # Supply a fixed response so this test exercises scoring and batching without a model.
    def generate(model, tokenizer, group, config, deadline):
        seen.append([row["id"] for row in group])
        return [{**row, "generated": "#### 12", "eos": False,
                 "prediction": "12", "correct": True} for row in group], {}

    monkeypatch.setattr(protocol, "generate_group", generate)
    config = {"schema_version": "itm390-evaluation-protocol-v1", "batch_size": 4,
              "eos_token_id": 9, "pad_token_id": 9,
              "evaluation": {"answer_extraction": protocol.PARSER_VERSION}}
    model = SimpleNamespace(eval=lambda: None)
    tokenizer = SimpleNamespace(eos=9, pad=9)
    questions = [{"id": index, "reference": "12"} for index in range(5)]
    batches = list(protocol.evaluate_frozen(model, tokenizer, questions, config, deadline=10))
    assert seen == [[0, 1, 2, 3], [4]]
    assert all(row["prediction"] is None and not row["correct"]
               for batch, _ in batches for row in batch)
