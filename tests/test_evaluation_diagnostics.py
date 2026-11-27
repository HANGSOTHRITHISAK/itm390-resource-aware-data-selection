# Exercise the development parser on completed, ambiguous and token-limited answers.
import pytest

from itm390.evaluate_pilot import trim_completion
from itm390.evaluation_diagnostics import numeric_answer_v2


@pytest.mark.parametrize(("text", "eos", "expected"), [
    ("Working\n#### 1,234", False, "1234"),
    ("Working\nSo, the length is **34 meters**", True, "34"),
    (r"**The total came to \$1,886.**", True, "1886"),
    ("**-7/2**", True, "-7/2"),
    ("So, the length is **34 meters**", False, None),
    ("The total is 400 + 25 = 425", True, None),
    ("Therefore, the result is **4 or 6**", True, None),
    ("**The result is 1,23 dollars.**", True, None),
    ("**The result is 4 dollars.**\n####", True, None),
    ("**Step 3: Total the costs.**", True, None),
    ("**Step 3.**", True, None),
])
def test_diagnostic_numeric_answer(text, eos, expected):
    assert numeric_answer_v2(text, ended_with_eos=eos) == expected


def test_trim_completion_keeps_terminal_eos_and_drops_later_padding():
    assert trim_completion([11, 12, 99, 99, 99], 99) == [11, 12, 99]
    assert trim_completion([99, 99], 99) == [99]
    assert trim_completion([11, 12], 99) == [11, 12]
