"""Fail-closed barcha yo'llarda: umumiy skan va CHECK_TICKER.

STATE_KEY yo'q, noto'g'ri, jurnal buzilgan yoki eski nusxaga qaytgan bo'lsa yangi signal 0 dona,
xato Telegram'da aytiladi va run qizil tugaydi. Ball hisoblanishi o'zgarmaydi.
"""

import base64
import os

import pytest

import scanner
import state_store
import tg_send


def _setup(monkeypatch, tmp_path, key_mode="ok", journal_mode="init"):
    """key_mode: ok | missing | wrong | malformed;  journal_mode: init | corrupt | wrong_key | rollback | missing."""
    price_map, funds = scanner.generate_demo_universe()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(scanner, "SCORING_MODE", "v1")
    monkeypatch.setattr(scanner, "load_universe", lambda u, s: ([t for t in price_map if t not in ("SPY", "QQQ")], "all"))
    monkeypatch.setattr(scanner, "download_prices_batched", lambda tickers, **kw: {t: price_map[t] for t in tickers if t in price_map})
    monkeypatch.setattr(scanner, "fetch_fundamental", lambda t: funds[t])
    monkeypatch.setattr(scanner, "enrich_with_gemini_ai", lambda *a, **k: None)
    jpath = tmp_path / "paper_state" / "journal.enc"
    monkeypatch.setattr(scanner, "PAPER_JOURNAL_PATH", str(jpath))
    key = state_store.new_key()
    if key_mode == "missing":
        monkeypatch.delenv("STATE_KEY", raising=False)
    elif key_mode == "malformed":
        monkeypatch.setenv("STATE_KEY", "bu-kalit-emas")
    else:
        monkeypatch.setenv("STATE_KEY", key)
    monkeypatch.setenv("PAPER_JOURNAL_INIT", "true" if journal_mode == "init" else "false")
    monkeypatch.delenv("PAPER_JOURNAL_MIN_SEQ", raising=False)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    real_key = base64.b64decode(key)
    if journal_mode == "corrupt":
        jpath.write_bytes(b"AKS1" + os.urandom(64))
    elif journal_mode in ("wrong_key", "rollback") or key_mode == "wrong":
        enc_key = os.urandom(32) if (journal_mode == "wrong_key" or key_mode == "wrong") else real_key
        state_store.write(str(jpath), {"version": 1, "entries": []}, enc_key, "journal")
        if journal_mode == "rollback":
            monkeypatch.setenv("PAPER_JOURNAL_MIN_SEQ", "7")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.delenv("TARGET_CHAT_ID", raising=False)
    sent = []
    monkeypatch.setattr(tg_send, "send_message", lambda tok, cid, text, markup=None: sent.append((text, markup)) or tg_send.Delivery(sent=1))
    monkeypatch.setattr(tg_send, "send_document", lambda *a, **k: tg_send.Delivery(sent=1))
    return jpath, sent


def _single(ticker="VRTX"):
    return scanner.run_pipeline(10_000, 0.015, "all", "all", demo=False, check_ticker=ticker)


def _scan():
    return scanner.run_pipeline(10_000, 0.015, "all", "all", demo=False)


def _no_buy(markup):
    return not any(b.get("callback_data", "").startswith("buy:") for row in (markup or {}).get("inline_keyboard", []) for b in row)


# ---------------------------- nazorat (hammasi joyida) ---------------------------- #
def test_control_single_ticker_not_blocked_when_state_ok(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    res = _single()
    assert len(res) == 1 and res[0].shares > 0 and scanner.STATE_FAILURE is None


def test_control_scan_not_blocked_when_state_ok(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    assert any(r.shares > 0 for r in _scan()) and scanner.STATE_FAILURE is None


# ---------------------------- CHECK_TICKER yo'li ---------------------------- #
CASES = [
    ("missing", "init", "STATE_KEY"),
    ("malformed", "init", "STATE_KEY"),
    ("wrong", "missing", "kalit"),
    ("ok", "corrupt", "kalit noto'g'ri yoki fayl o'zgartirilgan"),
    ("ok", "wrong_key", "kalit"),
    ("ok", "rollback", "eski nusxa"),
    ("ok", "missing", "init"),
]


@pytest.mark.parametrize("key_mode,journal_mode,needle", CASES)
def test_check_ticker_blocked_on_state_error(monkeypatch, tmp_path, key_mode, journal_mode, needle):
    jpath, sent = _setup(monkeypatch, tmp_path, key_mode, journal_mode)
    before = jpath.read_bytes() if jpath.exists() else None
    res = _single()
    assert len(res) == 1
    r = res[0]
    assert r.shares == 0 and r.position_value == 0 and r.risk_usd == 0
    assert r.size_note.startswith("signal bekor")
    assert scanner.STATE_FAILURE and needle in scanner.STATE_FAILURE
    text, markup = sent[0]
    assert "⛔" in text and "XATO" in text and _no_buy(markup)
    # Jurnal fayli o'zgartirilmagan
    assert (jpath.read_bytes() if jpath.exists() else None) == before


@pytest.mark.parametrize("key_mode,journal_mode,needle", CASES)
def test_full_scan_blocked_on_state_error(monkeypatch, tmp_path, key_mode, journal_mode, needle):
    jpath, sent = _setup(monkeypatch, tmp_path, key_mode, journal_mode)
    before = jpath.read_bytes() if jpath.exists() else None
    res = _scan()
    assert res and all(r.shares == 0 for r in res)
    assert scanner.STATE_FAILURE and needle in scanner.STATE_FAILURE
    assert "⛔" in sent[0][0] and _no_buy(sent[-1][1])
    assert (jpath.read_bytes() if jpath.exists() else None) == before


def test_block_does_not_change_scores(monkeypatch, tmp_path):
    """Fail-closed faqat hajmni nolga tushiradi: ball, stop, maqsad bir xil."""
    _setup(monkeypatch, tmp_path)
    ok = _single()[0]
    (tmp_path / "b").mkdir()
    _setup(monkeypatch, tmp_path / "b", key_mode="missing")
    bad = _single()[0]
    for f in ("ticker", "total_score", "tech_score", "fund_score", "stop_loss", "take_profit", "entry_price", "signal"):
        assert getattr(ok, f) == getattr(bad, f), f


def test_check_ticker_main_exit_code(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, key_mode="missing")
    monkeypatch.setenv("CHECK_TICKER", "VRTX")
    monkeypatch.setattr("sys.argv", ["scanner.py"])
    with pytest.raises(SystemExit) as ex:
        scanner.main()
    assert ex.value.code == 1


@pytest.mark.parametrize("key_mode,journal_mode,needle", CASES)
def test_unknown_ticker_with_state_error_reports_xato(monkeypatch, tmp_path, key_mode, journal_mode, needle):
    """Ticker topilmasa VA holat buzilgan bo'lsa: Telegram'da aniq XATO, signal yo'q, run qizil."""
    jpath, sent = _setup(monkeypatch, tmp_path, key_mode, journal_mode)
    before = jpath.read_bytes() if jpath.exists() else None
    assert _single("ZZZZ") == []
    assert scanner.STATE_FAILURE and needle in scanner.STATE_FAILURE
    assert len(sent) == 1
    text, markup = sent[0]
    assert text.startswith("⛔ <b>XATO:") and "ZZZZ" in text and "Yangi signal berilmaydi" in text
    assert markup is None
    assert (jpath.read_bytes() if jpath.exists() else None) == before


def test_unknown_ticker_with_state_error_exit_code(monkeypatch, tmp_path):
    _, sent = _setup(monkeypatch, tmp_path, journal_mode="corrupt")
    monkeypatch.setenv("CHECK_TICKER", "ZZZZ")
    monkeypatch.setattr("sys.argv", ["scanner.py"])
    with pytest.raises(SystemExit) as ex:
        scanner.main()
    assert ex.value.code == 1 and "XATO" in sent[0][0]


def test_unknown_ticker_without_state_error_has_no_xato(monkeypatch, tmp_path):
    _, sent = _setup(monkeypatch, tmp_path)
    assert _single("ZZZZ") == [] and scanner.STATE_FAILURE is None
    assert "XATO" not in sent[0][0] and "ZZZZ" in sent[0][0]
