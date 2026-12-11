"""1-bosqich testlari: shifrlangan holat, portfel nazorati, paper jurnal, Telegram xatolari, bot fail-closed.

python -m pytest -q test_stage1.py
"""

import json
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

import bot
import paper_journal as pj
import scanner
import state_store
import tg_send

KEY = bytes(range(32))
POS = {"shares": 2, "entry": 100.0, "stop": 95.0, "target": 110.0, "breakeven": 105.0, "opened_at": "2026-12-01 10:00 UTC", "chat_id": 1, "alerts": []}


# --------------------------------------------------------------------------- #
# Shifrlangan holat
# --------------------------------------------------------------------------- #
def test_roundtrip_and_no_plaintext(tmp_path):
    p = tmp_path / "s.enc"
    state_store.write(str(p), {"positions": {"NVDA": {"shares": 3}}}, KEY, "bot")
    raw = p.read_bytes()
    assert b"NVDA" not in raw and raw.startswith(b"AKS1")
    data = state_store.read(str(p), KEY, "bot")
    assert data["positions"]["NVDA"]["shares"] == 3 and "updated_at" in data


def test_wrong_key_tamper_and_wrong_name_fail(tmp_path):
    p = tmp_path / "s.enc"
    state_store.write(str(p), {"a": 1}, KEY, "bot")
    with pytest.raises(state_store.StateError):
        state_store.read(str(p), bytes(32), "bot")
    with pytest.raises(state_store.StateError):
        state_store.read(str(p), KEY, "journal")  # boshqa fayl turi sifatida o'qib bo'lmaydi
    blob = bytearray(p.read_bytes())
    blob[-1] ^= 1
    p.write_bytes(bytes(blob))
    with pytest.raises(state_store.StateError):
        state_store.read(str(p), KEY, "bot")


def test_corrupt_and_missing_file(tmp_path):
    assert state_store.read(str(tmp_path / "yoq.enc"), KEY, "bot") is None
    p = tmp_path / "s.enc"
    p.write_bytes(b"garbage")
    with pytest.raises(state_store.StateError):
        state_store.read(str(p), KEY, "bot")


def test_atomic_write_leaves_no_tmp(tmp_path):
    p = tmp_path / "d" / "s.enc"
    state_store.write(str(p), {"x": 1}, KEY, "bot")
    state_store.write(str(p), {"x": 2}, KEY, "bot")
    assert sorted(os.listdir(tmp_path / "d")) == ["s.enc"]
    assert state_store.read(str(p), KEY, "bot")["x"] == 2


def test_load_key_validation(monkeypatch):
    monkeypatch.delenv("STATE_KEY", raising=False)
    with pytest.raises(state_store.StateError):
        state_store.load_key()
    monkeypatch.setenv("STATE_KEY", "qisqa")
    with pytest.raises(state_store.StateError):
        state_store.load_key()
    monkeypatch.setenv("STATE_KEY", state_store.new_key())
    assert len(state_store.load_key()) == 32


def test_migration_encrypts_and_removes_plaintext(tmp_path):
    plain, enc = tmp_path / "state.json", tmp_path / "state.enc"
    plain.write_text(json.dumps({"offset": 7, "positions": {"AAPL": POS}, "closed": []}))
    st = bot.load_state(KEY, str(enc), str(plain), init=False, min_seq=0)
    assert not plain.exists() and enc.exists()
    assert st["offset"] == 7 and "AAPL" in st["positions"] and st["seq"] == 1
    # Ikkinchi marta: migratsiya yo'q, shifrlangan fayldan o'qiladi
    assert bot.load_state(KEY, str(enc), str(plain), init=False, min_seq=1)["offset"] == 7


def test_migration_corrupt_plaintext_is_not_overwritten(tmp_path):
    plain, enc = tmp_path / "state.json", tmp_path / "state.enc"
    plain.write_text("{buzilgan")
    with pytest.raises(state_store.StateError):
        bot.load_state(KEY, str(enc), str(plain), init=False, min_seq=0)
    assert plain.exists() and not enc.exists()


def test_stale_age():
    old = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
    assert state_store.age_hours({"updated_at": old}) > 4.9
    assert state_store.age_hours({}) is None


# --------------------------------------------------------------------------- #
# Bot fail-closed
# --------------------------------------------------------------------------- #
def test_bot_without_key_does_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.delenv("STATE_KEY", raising=False)
    calls = []
    monkeypatch.setattr(bot.Telegram, "call", lambda self, m, **kw: calls.append(m))
    assert bot.run(no_prices=True) == 2
    assert calls == []  # getUpdates chaqirilmadi, yangilanishlar yo'qolmaydi


def test_bot_with_corrupt_state_does_not_overwrite(monkeypatch, tmp_path):
    enc = tmp_path / "state.enc"
    enc.write_bytes(b"AKS1" + b"x" * 40)
    before = enc.read_bytes()
    monkeypatch.setattr(bot, "STATE_PATH", str(enc))
    monkeypatch.setattr(bot, "LEGACY_STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("STATE_KEY", state_store.new_key())
    calls = []
    monkeypatch.setattr(bot.Telegram, "call", lambda self, m, **kw: calls.append(m))
    assert bot.run(no_prices=True) == 2
    assert enc.read_bytes() == before and calls == []


def test_bot_run_saves_encrypted_state(monkeypatch, tmp_path):
    enc, plain = tmp_path / "state.enc", tmp_path / "state.json"
    plain.write_text(json.dumps({"offset": 5, "positions": {"MSFT": POS}, "closed": []}))
    monkeypatch.setattr(bot, "STATE_PATH", str(enc))
    monkeypatch.setattr(bot, "LEGACY_STATE_PATH", str(plain))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("STATE_KEY", state_store.new_key())
    monkeypatch.delenv("BOT_STATE_MIN_SEQ", raising=False)
    monkeypatch.setattr(bot.Telegram, "call", lambda self, m, **kw: [] if m == "getUpdates" else None)
    assert bot.run(no_prices=True) == 0
    assert not plain.exists() and b"MSFT" not in enc.read_bytes()
    data = state_store.read(str(enc), state_store.load_key(), "bot")
    assert data["offset"] == 5 and "MSFT" in data["positions"] and data["updated_at"]
    assert (tmp_path / "state.enc.seq").read_text() == str(data["seq"])


# --------------------------------------------------------------------------- #
# Portfel nazorati va rejim
# --------------------------------------------------------------------------- #
def _cand(ticker, entry=100.0, stop=95.0, shares=10, sector="Tech", close=None):
    return SimpleNamespace(
        ticker=ticker, entry_price=entry, close=close if close is not None else entry, stop_loss=stop,
        breakeven_price=entry + (entry - stop), take_profit=entry + 2 * (entry - stop), shares=shares,
        size_note="", position_value=0.0, risk_usd=0.0, sector=sector, total_score=80, tech_score=75,
        fund_score=70, history_score=60, news_score=50, market_score=70, coverage=90, earnings_15d="YO'Q (30k)",
        earnings_known=True, signal="KUCHLI KIRISH", decision_reason="",
    )


def test_allocate_without_existing_is_unchanged():
    a = [_cand("A"), _cand("B")]
    b = [_cand("A"), _cand("B")]
    assert scanner.allocate_portfolio(a, 10_000, 1.0) == scanner.allocate_portfolio(b, 10_000, 1.0, existing=pj.Exposure())
    assert [c.shares for c in a] == [c.shares for c in b]


def test_existing_exposure_reduces_cash_and_risk():
    # Kapital 10k, risk limiti 6% = $600. Mavjud: $9,500 pozitsiya, $550 risk.
    ex = pj.Exposure(value=9_500, risk=550, tickers={"OLD"}, source="test")
    c = [_cand("NEW", entry=100, stop=95, shares=10)]
    scanner.allocate_portfolio(c, 10_000, 1.0, max_portfolio_risk_pct=0.06, existing=ex)
    assert c[0].shares == 5  # cash $500 -> 5 dona; risk $50 -> 10 dona; kichigi 5
    assert c[0].shares * 100 <= 500 and c[0].risk_usd <= 50


def test_duplicate_ticker_gets_zero_shares():
    ex = pj.Exposure(value=1000, risk=50, tickers={"NVDA"}, source="test")
    c = [_cand("NVDA"), _cand("AMD")]
    scanner.allocate_portfolio(c, 10_000, 1.0, existing=ex)
    assert c[0].shares == 0 and "allaqachon" in c[0].size_note and c[1].shares > 0


def test_unknown_exposure_blocks_new_orders():
    ex = pj.Exposure(value=float("inf"), risk=float("inf"), source="noma'lum")
    c = [_cand("A")]
    scanner.allocate_portfolio(c, 10_000, 1.0, existing=ex)
    assert c[0].shares == 0


def test_exposure_from_bot_positions_strict():
    ex = pj.exposure_from_positions({"A": {"shares": 2, "entry": 50, "stop": 45, "target": 60}})
    assert ex.value >= 100 and ex.risk >= 10 and ex.tickers == {"A"}
    with pytest.raises(state_store.StateError):  # buzilgan pozitsiya jim o'tkazilmaydi
        pj.exposure_from_positions({"A": {"shares": 2, "entry": 50, "stop": 45, "target": 60}, "B": {"bad": 1}})


@pytest.mark.parametrize(
    "requested,ok,expected",
    [("paper", True, "paper"), ("live", False, "paper"), ("live", True, "paper"), ("", True, "paper"), ("LIVE", True, "paper")],
)
def test_resolve_mode_fail_closed(requested, ok, expected):
    assert pj.resolve_mode(requested, ok, "sabab")[0] == expected


def test_bot_state_status_cases():
    assert pj.bot_state_status(None, None, 3, None)[0] is False
    assert pj.bot_state_status({"positions": {}}, "xato", 3, 0.1)[0] is False
    assert pj.bot_state_status({"positions": {}}, None, 3, 5.0)[0] is False  # eskirgan
    assert pj.bot_state_status({"positions": {}}, None, 3, None)[0] is False
    assert pj.bot_state_status({"positions": {}}, None, 3, 0.5)[0] is True


def _ctx_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(scanner, "PAPER_JOURNAL_PATH", str(tmp_path / "j.enc"))
    for v in ("PAPER_JOURNAL_INIT", "PAPER_JOURNAL_MIN_SEQ"):
        monkeypatch.delenv(v, raising=False)


def test_context_without_key_is_fatal(monkeypatch, tmp_path):
    _ctx_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("TRADING_MODE", "live")
    monkeypatch.delenv("STATE_KEY", raising=False)
    ctx = scanner.load_trading_context(demo=False)
    assert ctx.mode == "paper" and ctx.fatal and "STATE_KEY" in ctx.fatal
    c = [_cand("A")]
    scanner.allocate_portfolio(c, 10_000, 1.0, existing=ctx.exposure)
    assert c[0].shares == 0


def test_context_corrupt_journal_blocks_paper_orders(monkeypatch, tmp_path):
    _ctx_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("STATE_KEY", state_store.new_key())
    j = tmp_path / "j.enc"
    j.write_bytes(b"buzilgan")
    ctx = scanner.load_trading_context(demo=False)
    assert ctx.journal is None and ctx.fatal and not scanner.persist_journal(ctx)
    assert j.read_bytes() == b"buzilgan"  # ustidan yozilmadi
    c = [_cand("A")]
    scanner.allocate_portfolio(c, 10_000, 1.0, existing=ctx.exposure)
    assert c[0].shares == 0


def test_paper_mode_hides_buy_buttons():
    r = _cand("A")
    r.signal = "KUCHLI KIRISH"
    kb_live = scanner.build_inline_keyboard([r], allow_buy=True)
    kb_paper = scanner.build_inline_keyboard([r], allow_buy=False)
    has_buy = lambda kb: any(b.get("callback_data", "").startswith("buy:") for row in kb["inline_keyboard"] for b in row)
    assert has_buy(kb_live) and not has_buy(kb_paper)


# --------------------------------------------------------------------------- #
# Paper jurnal
# --------------------------------------------------------------------------- #
def _bars(rows, start="2026-01-05"):
    idx = pd.bdate_range(start=start, periods=len(rows))
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)


def _journal_with(c, date="2026-01-02"):
    j = pj.empty_journal()
    pj.record_scan(j, date, "paper", "OSISHDA", [c], [c], "v5")
    return j


def test_record_dedup_same_day_and_rejects():
    sel = [_cand("A")]
    rej = _cand("R")
    rej.decision_reason = "ball yetarli emas"
    j = pj.empty_journal()
    c1 = pj.record_scan(j, "2026-01-02", "paper", "M", sel, sel + [rej], "v5")
    c2 = pj.record_scan(j, "2026-01-02", "paper", "M", sel, sel + [rej], "v5")
    assert c1["signal"] == 1 and c1["rejected"] == 1 and c2["signal"] == 0
    assert len(j["entries"]) == 2
    r = next(e for e in j["entries"] if e["ticker"] == "R")
    assert r["status"] == "rejected" and r["reason"] == "ball yetarli emas"
    assert r["earnings_as_known"] == "YO'Q (30k)"


def test_duplicate_signal_while_active():
    j = _journal_with(_cand("A"))
    c = pj.record_scan(j, "2026-01-05", "paper", "M", [_cand("A")], [], "v5")
    assert c["duplicate"] == 1
    assert [e["status"] for e in j["entries"]] == ["pending", "duplicate"]


def test_limit_fill_then_target(monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.0)
    j = _journal_with(_cand("A", entry=100, stop=95, close=103))  # limit (narx 103 > 100)
    # 1-kun limitga tushmadi, 2-kun 100 ga tushdi, 3-kun maqsad 110
    df = _bars([[104, 105, 101, 104], [102, 103, 99, 101], [104, 111, 103, 110]])
    pj.update_outcomes(j, {"A": df})
    e = j["entries"][0]
    assert e["order"] == "limit" and e["fill"] == 100 and e["status"] == "closed"
    assert e["exit_reason"] == "maqsad" and e["r_multiple"] == pytest.approx(2.0)


def test_gap_down_fill_at_open_and_stop_first(monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.0)
    j = _journal_with(_cand("A", entry=100, stop=95, close=103))
    # Ochilish 98 (limitdan past) -> fill 98; shu kuni low 94 -> stop (konservativ)
    df = _bars([[98, 112, 94, 97]])
    pj.update_outcomes(j, {"A": df})
    e = j["entries"][0]
    assert e["fill"] == 98 and e["exit_reason"] == "stop (kirish kuni)" and e["r_multiple"] < 0


def test_limit_expires_after_3_days():
    j = _journal_with(_cand("A", entry=100, stop=95, close=103))
    df = _bars([[104, 105, 101, 104]] * 3)
    pj.update_outcomes(j, {"A": df})
    assert j["entries"][0]["status"] == "expired"


def test_market_order_next_open_and_max_hold(monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.0)
    j = _journal_with(_cand("A", entry=100, stop=95, close=100))
    df = _bars([[101, 102, 100, 101]] * 20)
    pj.update_outcomes(j, {"A": df})
    e = j["entries"][0]
    assert e["order"] == "market" and e["fill"] == 101 and e["exit_reason"] == "muddat"
    assert e["exit_date"] == str(df.index[14].date())


def test_gap_below_stop_cancels():
    j = _journal_with(_cand("A", entry=100, stop=95, close=100))
    pj.update_outcomes(j, {"A": _bars([[90, 91, 89, 90]])})
    assert j["entries"][0]["status"] == "cancelled"


def test_incremental_updates_use_only_new_bars(monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.0)
    j = _journal_with(_cand("A", entry=100, stop=95, close=100))
    df = _bars([[101, 102, 100, 101], [101, 102, 100, 101]])
    assert pj.update_outcomes(j, {"A": df.iloc[:1]}) == 1
    assert pj.update_outcomes(j, {"A": df.iloc[:1]}) == 0  # yangi bar yo'q
    pj.update_outcomes(j, {"A": df})
    assert j["entries"][0]["held"] == 2


def test_costs_reduce_r(monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0005)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.001)
    j = _journal_with(_cand("A", entry=100, stop=95, close=100))
    pj.update_outcomes(j, {"A": _bars([[100, 101, 99, 100], [100, 111, 100, 110]])})
    assert 0 < j["entries"][0]["r_multiple"] < 2.0


def test_journal_exposure_and_summary(tmp_path):
    j = _journal_with(_cand("A", entry=100, stop=95, shares=4))
    ex = pj.exposure_from_journal(j)
    cash_ps, risk_ps = pj.order_reserve(100, 95, "market")
    assert ex.tickers == {"A"} and ex.value == pytest.approx(4 * cash_ps, abs=1e-3) and ex.risk == pytest.approx(4 * risk_ps, abs=1e-3)
    assert ex.value > 400 and ex.risk > 20  # gap/slippage/komissiya zaxirasi
    s = pj.summary(j)
    assert s["pending"] == 1 and s["closed"] == 0
    assert "Paper jurnal" in pj.summary_line(j)
    pj.to_csv(j, str(tmp_path / "j.csv"))
    assert "ticker" in (tmp_path / "j.csv").read_text(encoding="utf-8-sig").splitlines()[0]


def test_journal_persist_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(scanner, "PAPER_JOURNAL_PATH", str(tmp_path / "j.enc"))
    ctx = scanner.TradingContext("paper", "", pj.Exposure(), _journal_with(_cand("A")), KEY, [])
    assert scanner.persist_journal(ctx)
    assert state_store.read(str(tmp_path / "j.enc"), KEY, "journal")["entries"][0]["ticker"] == "A"


# --------------------------------------------------------------------------- #
# Telegram yetkazish
# --------------------------------------------------------------------------- #
class FakeResp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.ok = 200 <= status < 300
        self.text = json.dumps(body)

    def json(self):
        return self._body


@pytest.fixture
def fake_tg(monkeypatch):
    log = []
    script = {}

    def post(token, method, timeout, **kw):
        payload = kw.get("json") or kw.get("data") or {}
        cid = str(payload.get("chat_id"))
        log.append((method, cid, payload.get("parse_mode")))
        queue = script.get((method, cid)) or script.get(method)
        if queue:
            r = queue.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        return FakeResp(200, {"ok": True, "result": {}})

    monkeypatch.setattr(tg_send, "_post", post)
    monkeypatch.setattr(tg_send, "_sleep", lambda s: None)
    return log, script


def test_one_chat_failure_does_not_stop_others_and_csv(fake_tg, tmp_path):
    log, script = fake_tg
    script[("sendMessage", "111")] = [FakeResp(403, {"ok": False, "description": "Forbidden: bot was blocked"})]
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    d = tg_send.broadcast("TOK", ["111", "222"], ["m1", "m2"], None, [(str(csv), "c", "text/csv")])
    assert d.failed == 1 and d.sent == 5  # 111: m2 + csv; 222: m1 + m2 + csv
    assert ("sendDocument", "111", None) in log and ("sendDocument", "222", None) in log


def test_429_retry_after(fake_tg):
    log, script = fake_tg
    script["sendMessage"] = [FakeResp(429, {"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": 3}})]
    d = tg_send.send_message("TOK", "1", "salom")
    assert d.ok and len(log) == 2


def test_429_gives_up_after_bounded_retries(fake_tg):
    log, script = fake_tg
    script["sendMessage"] = [FakeResp(429, {"ok": False, "parameters": {"retry_after": 1}})] * 10
    d = tg_send.send_message("TOK", "1", "salom")
    assert not d.ok and len(log) == tg_send.MAX_RETRIES + 1


def test_html_parse_error_falls_back_to_plain(fake_tg):
    log, script = fake_tg
    script["sendMessage"] = [FakeResp(400, {"ok": False, "description": "Bad Request: can't parse entities"})]
    d = tg_send.send_message("TOK", "1", "<b>salom</b> &amp; xayr")
    assert d.ok and log[-1][2] is None


def test_other_400_is_not_retried_as_plain(fake_tg):
    log, script = fake_tg
    script["sendMessage"] = [FakeResp(400, {"ok": False, "description": "Bad Request: chat not found"})]
    d = tg_send.send_message("TOK", "1", "salom")
    assert not d.ok and len(log) == 1


def test_timeout_is_isolated_and_token_redacted(fake_tg):
    log, script = fake_tg
    token = "123456:ABCdefGhIJKlmnoPQRstuVWXyz012345"
    err = requests.ConnectionError(f"HTTPSConnectionPool url: /bot{token}/sendMessage timed out")
    script[("sendMessage", "111")] = [err] * 3
    d = tg_send.broadcast(token, ["111", "222"], ["m"], None, None)
    assert d.failed == 1 and d.sent == 1
    assert token not in d.summary() and "111" not in d.summary()


def test_redact():
    assert "SECRET" not in tg_send.redact("x botSECRET y", token="SECRET")
    assert tg_send.redact('{"chat_id": -100123}') == '{"chat_id": ***}'


def test_send_telegram_report_paper_has_no_buy_buttons(fake_tg, monkeypatch):
    log, script = fake_tg
    sent = []
    monkeypatch.setattr(tg_send, "send_message", lambda tok, cid, text, markup=None: sent.append(markup) or tg_send.Delivery(sent=1))
    r = _cand("A")
    r.signal = "KUCHLI KIRISH"
    monkeypatch.setattr(scanner, "build_telegram_messages", lambda *a, **k: ["m"])
    d = scanner.send_telegram_report("T", ["1"], [r], 1, 1, 10_000, 0.015, 1.0, "", "", "", paper=True)
    assert d.ok and not any(b.get("callback_data", "").startswith("buy:") for row in sent[-1]["inline_keyboard"] for b in row)


def test_concurrent_writes_never_leave_partial_file(tmp_path):
    """Bir vaqtda yozish/o'qish: o'quvchi har doim to'liq faylni ko'radi; yozuvchi boshqasining
    ustidan yozilganini qayta o'qishda aniqlaydi (StateError), fayl hech qachon buzilmaydi."""
    import threading

    p = str(tmp_path / "s.enc")
    state_store.write(p, {"n": 0, "pad": "x" * 50_000}, KEY, "bot")
    errors = []

    lost = []

    def writer(k):
        for i in range(30):
            try:
                state_store.write(p, {"n": k * 100 + i, "pad": "x" * 50_000}, KEY, "bot")
            except state_store.StateError as e:
                lost.append(e)  # boshqa yozuvchi ustidan yozdi: qayta o'qish buni aniqlaydi
            except Exception as e:  # noqa: BLE001
                errors.append(e)

    def reader():
        for _ in range(200):
            try:
                assert "n" in state_store.read(p, KEY, "bot")
            except Exception as e:  # noqa: BLE001
                errors.append(e)

    ts = [threading.Thread(target=writer, args=(k,)) for k in range(3)] + [threading.Thread(target=reader)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    assert [f for f in os.listdir(tmp_path) if f != "s.enc"] == []


def test_pipeline_paper_journal_end_to_end(monkeypatch, tmp_path):
    """Jonli yo'l (demo=False) soxta ma'lumot bilan: jurnal shifrlanadi, Telegram paper, tugmasiz, CSV yuboriladi."""
    price_map, funds = scanner.generate_demo_universe()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scanner, "SCORING_MODE", "v1")
    monkeypatch.setattr(scanner, "load_universe", lambda u, s: ([t for t in price_map if t not in ("SPY", "QQQ")], "all"))
    monkeypatch.setattr(scanner, "download_prices_batched", lambda tickers, **kw: price_map)
    monkeypatch.setattr(scanner, "fetch_fundamental", lambda t: funds[t])
    monkeypatch.setattr(scanner, "enrich_with_gemini_ai", lambda *a, **k: None)
    monkeypatch.setattr(scanner, "PAPER_JOURNAL_PATH", str(tmp_path / "paper_state" / "journal.enc"))
    monkeypatch.setenv("STATE_KEY", state_store.new_key())
    monkeypatch.setenv("TRADING_MODE", "live")  # qulflangan -> PAPER
    monkeypatch.setenv("PAPER_JOURNAL_INIT", "true")
    monkeypatch.delenv("PAPER_JOURNAL_MIN_SEQ", raising=False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.delenv("TARGET_CHAT_ID", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    sent = []
    monkeypatch.setattr(tg_send, "send_message", lambda tok, cid, text, markup=None: sent.append((text, markup)) or tg_send.Delivery(sent=1))
    docs = []
    monkeypatch.setattr(tg_send, "send_document", lambda tok, cid, path, cap="", mime="": docs.append(os.path.basename(path)) or tg_send.Delivery(sent=1))

    top = scanner.run_pipeline(10_000, 0.015, "all", "all", demo=False)
    assert top
    assert sent[0][0].startswith("<b>📝 PAPER") and "qulflangan" in sent[0][0]
    assert not any(b.get("callback_data", "").startswith("buy:") for row in sent[-1][1]["inline_keyboard"] for b in row)
    assert "paper_jurnal.csv" in docs
    key = state_store.load_key()
    j = state_store.read(str(tmp_path / "paper_state" / "journal.enc"), key, "journal")
    statuses = {e["status"] for e in j["entries"]}
    assert "pending" in statuses and "rejected" in statuses
    n = len(j["entries"])
    # Qayta ishga tushirish: o'sha kun takrorlanmaydi, faol tickerlar band
    monkeypatch.setenv("PAPER_JOURNAL_MIN_SEQ", (tmp_path / "paper_state" / "journal.enc.seq").read_text())
    scanner.run_pipeline(10_000, 0.015, "all", "all", demo=False)
    j2 = state_store.read(str(tmp_path / "paper_state" / "journal.enc"), key, "journal")
    assert len(j2["entries"]) == n
    assert scanner.LAST_DELIVERY.ok


def test_pending_without_data_expires_after_two_weeks():
    j = _journal_with(_cand("A"), date="2020-01-02")
    pj.update_outcomes(j, {})
    assert j["entries"][0]["status"] == "expired"
    j2 = _journal_with(_cand("B"), date=pd.Timestamp.now().strftime("%Y-%m-%d"))
    pj.update_outcomes(j2, {})
    assert j2["entries"][0]["status"] == "pending"
