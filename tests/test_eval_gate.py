"""The eval exit-code gate: CI must fail on a real regression.

Before --min-pass, CI ran the offline eval with continue-on-error
because the measured score was 27/28, not 28/28 — so the step stayed
green even if the eval collapsed. The gate pins a floor one below the
measured 28/28 (heading rerank, 16/12).
"""

import importlib.util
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
