"""The eval exit-code gate: CI must fail on a real regression.

Before --min-pass, CI ran the offline eval with continue-on-error
because the measured score was 27/28, not 28/28 — so the step stayed
green even if the eval collapsed. The gate pins a floor one below the
measured 28/28 (heading rerank, 16/12).
"""

import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "eval_script", Path(__file__).resolve().parent.parent / "scripts" / "eval.py"
)
eval_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_script)


def test_default_gate_requires_every_case():
    assert eval_script.exit_code(28, 28, None) == 0
    assert eval_script.exit_code(27, 28, None) == 1


def test_min_pass_floor_is_inclusive():
    assert eval_script.exit_code(27, 28, 27) == 0
    assert eval_script.exit_code(28, 28, 27) == 0
    assert eval_script.exit_code(26, 28, 27) == 1
    assert eval_script.exit_code(0, 28, 27) == 1


def test_parse_args_min_pass():
    assert eval_script.parse_args([]).min_pass is None
    assert eval_script.parse_args(["--min-pass", "27"]).min_pass == 27
    with pytest.raises(SystemExit):
        eval_script.parse_args(["--min-pass", "-1"])


ROOT = Path(__file__).resolve().parent.parent

ANSWER_CASE = {
    "id": "order-1002",
    "ticket": "Where is my order #1002?",
    "expected": "shipped",
    "citation": "orders/1002",
    "intent": "order_status",
    "escalated": False,
}


def _write_cases(tmp_path, cases):
    path = tmp_path / "cases.json"
    path.write_text(
        cases if isinstance(cases, str) else json.dumps(cases), encoding="utf-8"
    )
    return path


def test_load_cases_accepts_the_shipped_eval_set():
    # The multi-turn case deliberately reuses the single-turn order
    # ticket, so duplicate tickets must not be rejected — ids are
    # the unique key.
    cases = eval_script.load_cases(ROOT / "scripts" / "eval_cases.json")
    assert len(cases) == 28
    assert len({case["id"] for case in cases}) == 28


def test_load_cases_rejects_empty_and_malformed_files(tmp_path):
    # An empty list used to reach the accuracy line and divide by
    # zero; invalid JSON dumped a raw traceback.
    with pytest.raises(ValueError, match="non-empty"):
        eval_script.load_cases(_write_cases(tmp_path, []))
    with pytest.raises(ValueError, match="invalid JSON"):
        eval_script.load_cases(_write_cases(tmp_path, "[{"))


def test_load_cases_names_the_broken_case(tmp_path):
    broken = [ANSWER_CASE, dict(ANSWER_CASE, id="no-expected", expected="")]
    with pytest.raises(ValueError, match=r"case 2 \(no-expected\).*'expected'"):
        eval_script.load_cases(_write_cases(tmp_path, broken))
    # A typo'd key used to silently drop the multi-turn memory check.
    typo = [dict(ANSWER_CASE, followup="What's the tracking number?")]
    with pytest.raises(ValueError, match="unknown key"):
        eval_script.load_cases(_write_cases(tmp_path, typo))
    unpaired = [dict(ANSWER_CASE, follow_up="What's the tracking number?")]
    with pytest.raises(ValueError, match="must come as a pair"):
        eval_script.load_cases(_write_cases(tmp_path, unpaired))


def test_load_cases_rejects_duplicate_ids_and_impossible_refusals(tmp_path):
    with pytest.raises(ValueError, match="duplicate id"):
        eval_script.load_cases(_write_cases(tmp_path, [ANSWER_CASE, dict(ANSWER_CASE)]))
    # An out-of-scope case with a citation can never pass the scorer,
    # so it must fail at load time instead of reading as a regression.
    impossible = [
        dict(
            ANSWER_CASE,
            id="oos-weather",
            ticket="What's the weather in Paris tomorrow?",
            expected="don't know",
            citation="faq.md",
            intent="out_of_scope",
        )
    ]
    with pytest.raises(ValueError, match="out_of_scope cases must have citation null"):
        eval_script.load_cases(_write_cases(tmp_path, impossible))
