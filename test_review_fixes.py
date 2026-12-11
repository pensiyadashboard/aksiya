"""PR 7 review tuzatishlari uchun testlar (ChatGPT, 6 ta blocking izoh).

1) LIVE qulfi, 2) yo'qolgan holat va sxema, 3) xavfsiz migratsiya va rollback,
4) exposure yangilangandan keyin va xarajat zaxirasi, 5) append-only jurnal va PF(R)/PF($),
6) kalit yo'q yoki saqlash xatosi -> yangi signal yo'q.
"""

import json
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

import bot
import paper_journal as pj
import scanner
import state_store
import tg_send

KEY = bytes(range(32))
POS = {"shares": 2, "entry": 100.0, "stop": 95.0, "target": 110.0, "breakeven": 105.0,
       "opened_at": "2026-12-01 10:00 UTC", "chat_id": 1, "alerts": []}


def _cand(ticker, entry=100.0, stop=95.0, shares=10, close=None):
    return SimpleNamespace(
        ticker=ticker, entry_price=entry, close=close if close is not None else entry, stop_loss=stop,
        breakeven_price=entry + (entry - stop), take_profit=entry + 2 * (entry - stop), shares=shares,
        size_note="", position_value=0.0, risk_usd=0.0, sector="Tech", total_score=80, tech_score=75,
        fund_score=70, history_score=60, news_score=50, market_score=70, coverage=90,
        earnings_15d="YO'Q (30k)", earnings_known=True, signal="KUCHLI KIRISH", decision_reason="",
    )


def _bars(rows, start="2026-01-05"):
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=pd.bdate_range(start=start, periods=len(rows)))


# --------------------------------------------------------------------------- #
# 1) LIVE qulfi
# --------------------------------------------------------------------------- #
def test_live_is_locked_even_with_fresh_state():
    assert pj.LIVE_ENABLED is False
    mode, note = pj.resolve_mode("live", True, "")
    assert mode == "paper" and "qulflangan" in note


def test_scanner_context_never_live(monkeypatch, tmp_path):
    monkeypatch.setattr(scanner, "PAPER_JOURNAL_PATH", str(tmp_path / "j.enc"))
    monkeypatch.setenv("STATE_KEY", state_store.new_key())
    monkeypatch.setenv("TRADING_MODE", "live")
    monkeypatch.setenv("PAPER_JOURNAL_INIT", "true")
    monkeypatch.delenv("PAPER_JOURNAL_MIN_SEQ", raising=False)
    ctx = scanner.load_trading_context(demo=False)
    assert ctx.mode == "paper" and ctx.paper and ctx.fatal is None


def test_old_buy_callback_does_not_add_position(monkeypatch):
    sent = []
    tg = SimpleNamespace(call=lambda *a, **k: None, send=lambda cid, text, markup=None: sent.append(text))
    state = bot.empty_state()
    cq = {"id": "1", "data": "buy:NVDA:100.00:95.00:110.00:3", "from": {"id": 7},
          "message": {"chat": {"id": 7}, "message_id": 1}}
    bot.handle_callback(tg, state, cq, {"7"})
    assert state["positions"] == {} and "PAPER" in sent[0]


def test_sell_callback_still_works_for_existing_positions(monkeypatch):
    monkeypatch.setattr(bot, "fetch_prices", lambda t: {"NVDA": 101.0})
    sent = []
    tg = SimpleNamespace(call=lambda *a, **k: None, send=lambda cid, text, markup=None: sent.append(text))
    state = bot.empty_state()
    state["positions"]["NVDA"] = dict(POS)
    bot.handle_callback(tg, state, {"id": "1", "data": "sell:NVDA", "from": {"id": 7}, "message": {"chat": {"id": 7}}}, {"7"})
    assert "NVDA" not in state["positions"] and state["closed"]


# --------------------------------------------------------------------------- #
# 2) Yo'qolgan holat va sxema
# --------------------------------------------------------------------------- #
def test_missing_state_without_init_is_error(tmp_path):
    with pytest.raises(state_store.StateError, match="init"):
        bot.load_state(KEY, str(tmp_path / "s.enc"), str(tmp_path / "s.json"), init=False, min_seq=0)


def test_missing_state_with_backup_is_loss_not_init(tmp_path):
    with pytest.raises(state_store.StateError, match="zaxira"):
        bot.load_state(KEY, str(tmp_path / "s.enc"), str(tmp_path / "s.json"), init=True, min_seq=4)


def test_explicit_init_creates_empty_state(tmp_path):
    st = bot.load_state(KEY, str(tmp_path / "s.enc"), str(tmp_path / "s.json"), init=True, min_seq=0)
    assert st["positions"] == {} and st["seq"] == 0


def test_missing_journal_without_init_is_fatal(monkeypatch, tmp_path):
    monkeypatch.setattr(scanner, "PAPER_JOURNAL_PATH", str(tmp_path / "j.enc"))
    monkeypatch.setenv("STATE_KEY", state_store.new_key())
    monkeypatch.delenv("PAPER_JOURNAL_INIT", raising=False)
    monkeypatch.delenv("PAPER_JOURNAL_MIN_SEQ", raising=False)
    ctx = scanner.load_trading_context(demo=False)
    assert ctx.journal is None and "init" in ctx.fatal


def test_empty_dict_journal_is_rejected():
    with pytest.raises(state_store.StateError):
        pj.validate_journal({})


@pytest.mark.parametrize("bad", [
    {"shares": 0}, {"shares": -1}, {"shares": 1.5}, {"shares": True},
    {"entry": float("nan")}, {"entry": float("inf")}, {"entry": -5}, {"stop": "x"},
    {"stop": 120.0},  # stop >= entry
    {"target": 90.0},  # target <= entry
])
def test_invalid_position_rejected(bad):
    pos = dict(POS)
    pos.update(bad)
    with pytest.raises(state_store.StateError):
        pj.validate_bot_state({"offset": 0, "positions": {"AAPL": pos}, "closed": []})


def test_invalid_ticker_offset_and_future_timestamp_rejected():
    with pytest.raises(state_store.StateError):
        pj.validate_bot_state({"offset": 0, "positions": {"aapl; rm": dict(POS)}, "closed": []})
    with pytest.raises(state_store.StateError):
        pj.validate_bot_state({"offset": -1, "positions": {}, "closed": []})
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    with pytest.raises(state_store.StateError):
        pj.validate_bot_state({"offset": 0, "positions": {}, "closed": [], "updated_at": future})


def test_invalid_journal_entries_rejected():
    j = pj.empty_journal()
    pj.record_scan(j, "2026-01-02", "paper", "M", [_cand("A")], [], "v5")
    pj.validate_journal(j)
    for mutate in (
        lambda e: e.update(status="weird"),
        lambda e: e.update(entry=float("nan")),
        lambda e: e.update(shares=0),  # pending 0 dona bo'lmaydi
        lambda e: e.update(signal_date="kecha"),
        lambda e: e.pop("reserved_cash"),
    ):
        bad = json.loads(json.dumps(j))
        mutate(bad["entries"][0])
        with pytest.raises(state_store.StateError):
            pj.validate_journal(bad)
    dup = json.loads(json.dumps(j))
    dup["entries"].append(dict(dup["entries"][0]))
    with pytest.raises(state_store.StateError):
        pj.validate_journal(dup)


def test_bot_refuses_to_save_invalid_state(tmp_path):
    st = bot.empty_state()
    st["positions"]["AAPL"] = dict(POS, shares=0)
    with pytest.raises(state_store.StateError):
        bot.save_state(st, KEY, str(tmp_path / "s.enc"))
    assert not (tmp_path / "s.enc").exists()


# --------------------------------------------------------------------------- #
# 3) Migratsiya, zaxira, rollback
# --------------------------------------------------------------------------- #
def test_migration_invalid_legacy_schema_keeps_plaintext(tmp_path):
    plain, enc = tmp_path / "s.json", tmp_path / "s.enc"
    plain.write_text(json.dumps({"offset": 0, "positions": {"AAPL": {"shares": 2}}, "closed": []}))
    with pytest.raises(state_store.StateError):
        bot.load_state(KEY, str(enc), str(plain), init=False, min_seq=0)
    assert plain.exists() and not enc.exists()


def test_migration_with_corrupt_enc_keeps_plaintext(tmp_path):
    plain, enc = tmp_path / "s.json", tmp_path / "s.enc"
    plain.write_text(json.dumps({"offset": 0, "positions": {"AAPL": POS}, "closed": []}))
    enc.write_bytes(b"AKS1" + b"z" * 40)
    with pytest.raises(state_store.StateError):
        bot.load_state(KEY, str(enc), str(plain), init=False, min_seq=0)
    assert plain.exists()


def test_migration_with_wrong_key_enc_keeps_plaintext(tmp_path):
    plain, enc = tmp_path / "s.json", tmp_path / "s.enc"
    plain.write_text(json.dumps({"offset": 0, "positions": {"AAPL": POS}, "closed": []}))
    state_store.write(str(enc), {"offset": 0, "positions": {}, "closed": []}, bytes(32), "bot")
    with pytest.raises(state_store.StateError):
        bot.load_state(KEY, str(enc), str(plain), init=False, min_seq=0)
    assert plain.exists()


def test_migration_with_unrelated_enc_keeps_plaintext(tmp_path):
    plain, enc = tmp_path / "s.json", tmp_path / "s.enc"
    plain.write_text(json.dumps({"offset": 0, "positions": {"AAPL": POS}, "closed": []}))
    state_store.write(str(enc), {"offset": 3, "positions": {}, "closed": []}, KEY, "bot")
    with pytest.raises(state_store.StateError, match="migratsiya qilinmagan"):
        bot.load_state(KEY, str(enc), str(plain), init=False, min_seq=0)
    assert plain.exists()


def test_migration_interrupted_then_resumed_deletes_only_after_verify(tmp_path):
    plain, enc = tmp_path / "s.json", tmp_path / "s.enc"
    legacy = {"offset": 9, "positions": {"AAPL": POS}, "closed": []}
    plain.write_text(json.dumps(legacy))
    # Birinchi urinish: shifrlangan fayl yozildi, lekin ochiq fayl o'chmasdan to'xtadi (simulyatsiya)
    data = dict(legacy, legacy_hash=state_store.content_hash(legacy))
    state_store.write(str(enc), data, KEY, "bot")
    st = bot.load_state(KEY, str(enc), str(plain), init=False, min_seq=0)
    assert not plain.exists() and st["offset"] == 9


def test_seq_increments_only_on_content_change(tmp_path):
    p = str(tmp_path / "s.enc")
    r1 = state_store.write(p, {"a": 1}, KEY, "bot")
    d = state_store.read(p, KEY, "bot")
    r2 = state_store.write(p, d, KEY, "bot")
    d["a"] = 2
    r3 = state_store.write(p, d, KEY, "bot")
    assert (r1["seq"], r2["seq"], r3["seq"]) == (1, 1, 2) and r3["changed"] and not r2["changed"]


def test_rollback_detected(tmp_path):
    p = str(tmp_path / "s.enc")
    state_store.write(p, {"offset": 0, "positions": {}, "closed": []}, KEY, "bot")  # seq 1
    with pytest.raises(state_store.StateError, match="eski nusxa"):
        bot.load_state(KEY, p, str(tmp_path / "x.json"), init=False, min_seq=3)


def test_bot_run_fails_closed_on_rollback(monkeypatch, tmp_path):
    enc = tmp_path / "s.enc"
    state_store.write(str(enc), {"offset": 0, "positions": {}, "closed": []}, KEY, "bot")
    before = enc.read_bytes()
    import base64
    monkeypatch.setenv("STATE_KEY", base64.b64encode(KEY).decode())
    monkeypatch.setenv("BOT_STATE_MIN_SEQ", "5")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:x")
    monkeypatch.setattr(bot, "STATE_PATH", str(enc))
    monkeypatch.setattr(bot, "LEGACY_STATE_PATH", str(tmp_path / "s.json"))
    calls = []
    monkeypatch.setattr(bot.Telegram, "call", lambda self, m, **kw: calls.append(m))
    assert bot.run(no_prices=True) == 2 and calls == [] and enc.read_bytes() == before


def test_min_seq_env_validation(monkeypatch):
    monkeypatch.setenv("X_SEQ", "abc")
    with pytest.raises(state_store.StateError):
        state_store.min_seq_from_env("X_SEQ")
    monkeypatch.setenv("X_SEQ", "")
    assert state_store.min_seq_from_env("X_SEQ") == 0


def test_workflows_cleanup_only_after_verified_save():
    bot_wf = open(".github/workflows/telegram_bot.yml", encoding="utf-8").read()
    scan_wf = open(".github/workflows/swing_screener.yml", encoding="utf-8").read()
    assert "if: steps.save.outcome == 'success'" in bot_wf
    assert "steps.save.outcome == 'success'" in scan_wf
    assert "bot-state-backup-" in bot_wf and "paper-journal-backup-" in scan_wf
    assert "retention-days: 90" in bot_wf and "retention-days: 90" in scan_wf
    assert "BOT_STATE_MIN_SEQ" in bot_wf and "PAPER_JOURNAL_MIN_SEQ" in scan_wf
    assert "hashFiles('bot_state/state.json')" not in bot_wf  # ochiq fayl hech qachon keshga saqlanmaydi


# --------------------------------------------------------------------------- #
# 4) Exposure yangilanishdan keyin, xarajat zaxirasi
# --------------------------------------------------------------------------- #
def test_exposure_recomputed_after_outcomes(monkeypatch, tmp_path):
    """Eski virtual savdo shu skanerda yopilsa, uning puli yangi signallar uchun bo'shaydi."""
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.0)
    j = pj.empty_journal()
    pj.record_scan(j, "2026-01-02", "paper", "M", [_cand("OLD", entry=100, stop=95, shares=90)], [], "v5")
    before = pj.exposure_from_journal(j)
    pj.update_outcomes(j, {"OLD": _bars([[100, 111, 100, 110], [110, 111, 109, 110]])})
    after = pj.exposure_from_journal(j)
    assert before.value > 9000 and after.value == 0 and j["entries"][0]["status"] == "closed"


def test_pipeline_uses_post_update_exposure(monkeypatch, tmp_path):
    calls = []
    orig = pj.update_outcomes
    monkeypatch.setattr(pj, "update_outcomes", lambda j, pm: calls.append("update") or orig(j, pm))
    orig_alloc = scanner.allocate_portfolio
    monkeypatch.setattr(scanner, "allocate_portfolio", lambda *a, **k: calls.append("alloc") or orig_alloc(*a, **k))
    _run_fake_pipeline(monkeypatch, tmp_path)
    assert calls.index("update") < calls.index("alloc")


def test_reserve_includes_gap_slippage_fees():
    cash_m, risk_m = pj.order_reserve(100, 95, "market")
    cash_l, risk_l = pj.order_reserve(100, 95, "limit")
    assert cash_m > cash_l > 100 and risk_m > risk_l > 5


def test_allocation_respects_reserve_and_limits():
    c = [_cand("A", entry=100, stop=95, shares=100)]
    scanner.allocate_portfolio(c, 10_000, 1.0, max_portfolio_risk_pct=0.06, reserve=pj.order_reserve)
    cash_ps, risk_ps = pj.order_reserve(100, 95, "market")
    assert c[0].shares * cash_ps <= 10_000 and c[0].shares * risk_ps <= 600
    assert c[0].shares < 120  # zaxirasiz 600/5 = 120 bo'lardi


def test_gap_fill_beyond_reserve_reduces_shares(monkeypatch):
    j = pj.empty_journal()
    pj.record_scan(j, "2026-01-02", "paper", "M", [_cand("A", entry=100, stop=90, shares=10)], [], "v5")
    pj.update_outcomes(j, {"A": _bars([[110, 112, 108, 111]])})  # +10% gap, zaxira 2%
    e = j["entries"][0]
    assert e["status"] == "open" and e["shares"] < 10 and e["planned_shares"] == 10
    assert e["shares"] * e["fill"] * (1 + pj.COMMISSION_PCT) <= e["reserved_cash"]


def test_gap_too_large_cancels(monkeypatch):
    j = pj.empty_journal()
    pj.record_scan(j, "2026-01-02", "paper", "M", [_cand("A", entry=100, stop=95, shares=1)], [], "v5")
    pj.update_outcomes(j, {"A": _bars([[150, 151, 149, 150]])})
    assert j["entries"][0]["status"] == "cancelled"


# --------------------------------------------------------------------------- #
# 5) Append-only jurnal, PF(R) va PF($)
# --------------------------------------------------------------------------- #
def test_journal_is_append_only_over_many_scans():
    j = pj.empty_journal()
    days = pd.bdate_range("2025-01-01", periods=300)
    for d in days:
        rej = [_cand(f"R{i}") for i in range(25)]
        for r in rej:
            r.decision_reason = "test"
        pj.record_scan(j, str(d.date()), "paper", "M", [], rej, "v5")
    assert len(j["entries"]) == 300 * 25  # 7500 > eski 5000 chegarasi, hech narsa o'chmadi
    pj.validate_journal(j)
    # Dedup eng eski kunda ham ishlaydi
    c = pj.record_scan(j, str(days[0].date()), "paper", "M", [], [_cand("R0")], "v5")
    assert c["rejected"] == 0 and len(j["entries"]) == 7500


def test_pf_r_and_pf_usd_are_distinct(monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.0)
    j = pj.empty_journal()
    # Yutuq: kichik pozitsiya, +2R ($ kam). Yo'qotish: katta pozitsiya, -1R ($ ko'p).
    pj.record_scan(j, "2026-01-02", "paper", "M", [_cand("W", entry=100, stop=95, shares=1)], [], "v5")
    pj.record_scan(j, "2026-01-02", "paper", "M", [_cand("L", entry=100, stop=95, shares=10)], [], "v5")
    pj.update_outcomes(j, {"W": _bars([[100, 101, 99, 100], [100, 111, 100, 110]]),
                           "L": _bars([[100, 101, 99, 100], [100, 100, 94, 95]])})
    s = pj.summary(j)
    assert s["pf_r"] == pytest.approx(2.0) and s["pf_usd"] == pytest.approx(10 / 50)
    line = pj.summary_line(j)
    assert "PF(R)" in line and "PF($)" in line


# --------------------------------------------------------------------------- #
# 6) Kalit yo'q yoki saqlash xatosi -> yangi signal yo'q, xato
# --------------------------------------------------------------------------- #
def _run_fake_pipeline(monkeypatch, tmp_path, key=True, init=True):
    price_map, funds = scanner.generate_demo_universe()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scanner, "SCORING_MODE", "v1")
    monkeypatch.setattr(scanner, "load_universe", lambda u, s: ([t for t in price_map if t not in ("SPY", "QQQ")], "all"))
    monkeypatch.setattr(scanner, "download_prices_batched", lambda tickers, **kw: price_map)
    monkeypatch.setattr(scanner, "fetch_fundamental", lambda t: funds[t])
    monkeypatch.setattr(scanner, "enrich_with_gemini_ai", lambda *a, **k: None)
    monkeypatch.setattr(scanner, "PAPER_JOURNAL_PATH", str(tmp_path / "paper_state" / "journal.enc"))
    if key:
        monkeypatch.setenv("STATE_KEY", state_store.new_key())
    else:
        monkeypatch.delenv("STATE_KEY", raising=False)
    monkeypatch.setenv("PAPER_JOURNAL_INIT", "true" if init else "false")
    monkeypatch.delenv("PAPER_JOURNAL_MIN_SEQ", raising=False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.delenv("TARGET_CHAT_ID", raising=False)
    sent = []
    monkeypatch.setattr(tg_send, "send_message", lambda tok, cid, text, markup=None: sent.append(text) or tg_send.Delivery(sent=1))
    monkeypatch.setattr(tg_send, "send_document", lambda *a, **k: tg_send.Delivery(sent=1))
    top = scanner.run_pipeline(10_000, 0.015, "all", "all", demo=False)
    return top, sent


def test_no_key_blocks_signals_and_reports(monkeypatch, tmp_path):
    top, sent = _run_fake_pipeline(monkeypatch, tmp_path, key=False)
    assert top and all(r.shares == 0 for r in top)
    assert "XATO" in sent[0] and "STATE_KEY" in sent[0]
    assert scanner.STATE_FAILURE
    assert not (tmp_path / "paper_state" / "journal.enc").exists()


def test_persist_failure_blocks_signals(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise state_store.StateError("disk to'la")
    monkeypatch.setattr(state_store, "write", boom)
    top, sent = _run_fake_pipeline(monkeypatch, tmp_path)
    assert top and all(r.shares == 0 for r in top) and "saqlanmadi" in sent[0]
    assert scanner.STATE_FAILURE and "disk" in scanner.STATE_FAILURE


def test_main_exits_nonzero_on_state_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(scanner, "run_pipeline", lambda **k: setattr(scanner, "STATE_FAILURE", "x") or [])
    monkeypatch.setattr("sys.argv", ["scanner.py"])
    with pytest.raises(SystemExit) as ex:
        scanner.main()
    assert ex.value.code == 1


def test_happy_path_writes_seq_file(monkeypatch, tmp_path):
    top, sent = _run_fake_pipeline(monkeypatch, tmp_path)
    assert any(r.shares > 0 for r in top) and scanner.STATE_FAILURE is None
    assert (tmp_path / "paper_state" / "journal.enc.seq").read_text() == "1"
