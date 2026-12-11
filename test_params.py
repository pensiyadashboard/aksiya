"""Backtest parametrlari bitta manbadan olinishini tekshiradi (python -m pytest -q)."""

import subprocess
import sys

import backtest
import scanner


def test_default_min_score_per_scoring():
    assert backtest.default_min_score("v1") == 60.0
    assert backtest.default_min_score("v2") == float(scanner.V2_MIN_SCORE)
    assert backtest.default_min_score("v5") == 65.0


def test_explicit_min_score_overrides_default():
    assert backtest.resolve_min_score("v5", None) == (65.0, "standart")
    assert backtest.resolve_min_score("v5", 72.0) == (72.0, "CLI/env")
    assert backtest.resolve_min_score("v1", 60.0) == (60.0, "CLI/env")


def test_compare_uses_central_defaults():
    pm = backtest.demo_price_map(n_days=500, n_stocks=8)
    panel = backtest.build_panel(pm)
    text = backtest.compare_report(panel, backtest.Params(capital=10_000, top_n=3))
    for name in ("v1", "v2", "v5"):
        row = next(r for r in text.splitlines() if r.startswith(name))
        assert float(row.split("|")[1]) == backtest.default_min_score(name)


def test_report_lists_effective_params():
    p = backtest.Params(scoring="v5", min_score=65.0)
    text = backtest.effective_params_text(p, "standart")
    assert "min_score=65.0" in text and "scoring=v5" in text and "commission_pct=" in text


def test_cli_v5_without_min_score_uses_65(tmp_path, monkeypatch):
    monkeypatch.delenv("BT_MIN_SCORE", raising=False)
    out = subprocess.run(
        [sys.executable, "backtest.py", "--demo", "--scoring", "v5", "--out", str(tmp_path)],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "ball >= 65" in out and "min_score manbai: standart" in out
