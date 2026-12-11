"""Faqat chiquvchi Telegram rejimi: getUpdates/setWebhook/deleteWebhook hech qachon chaqirilmaydi,
callback tugmalari yo'q, holat yo'qligi va aniq init farqlanadi, yetkazish xatosi qayta uriniladi."""
from __future__ import annotations

import base64
import json
import os

import pytest
import requests

import bot
import paper_journal as pj
import scanner
import state_store

T0 = 1_765_000_000
POS = {"entry": 100.0, "stop": 95.0, "target": 110.0, "breakeven": 105.0, "shares": 5,
       "chat_id": 1, "alerts": [], "opened_ts": T0}


class FakeTelegramAPI:
    """requests.post o'rnini bosadi. Webhook faol: getUpdates 409 Conflict qaytaradi."""

    def __init__(self, send_ok=True):
        self.methods, self.payloads, self.send_ok = [], [], send_ok

    def __call__(self, url, json=None, timeout=None, **kw):
        method = url.rsplit("/", 1)[1]
        self.methods.append(method)
        self.payloads.append(json or {})
        if method == "getUpdates":
            body = {"ok": False, "error_code": 409, "description": "Conflict: can't use getUpdates method while webhook is active"}
        elif method == "sendMessage":
            ok = self.send_ok if isinstance(self.send_ok, bool) else self.send_ok.pop(0)
            body = {"ok": True, "result": {"message_id": 1}} if ok else {"ok": False, "description": "Bad Gateway"}
        else:
            body = {"ok": True, "result": True}
        return type("R", (), {"json": lambda self: body, "status_code": 200})()


@pytest.fixture
def env(monkeypatch, tmp_path):
    key = state_store.new_key()
    monkeypatch.setenv("STATE_KEY", key)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.delenv("BOT_STATE_INIT", raising=False)
    monkeypatch.delenv("BOT_STATE_MIN_SEQ", raising=False)
    enc = tmp_path / "state.enc"
    monkeypatch.setattr(bot, "STATE_PATH", str(enc))
    monkeypatch.setattr(bot, "LEGACY_STATE_PATH", str(tmp_path / "state.json"))
    api = FakeTelegramAPI()
    monkeypatch.setattr(bot.requests, "post", api)
    return {"key": base64.b64decode(key), "enc": enc, "api": api, "tmp": tmp_path}


def _write_state(env, positions):
    state_store.write(str(env["enc"]), {"offset": 0, "positions": positions, "closed": []}, env["key"], "bot")


def _bars(monkeypatch, bars):
    monkeypatch.setattr(bot, "fetch_bars", lambda t, since: [b for b in bars if b[0] > since])
    monkeypatch.setattr(bot.time, "time", lambda: T0 + 3600)


# ------------------------------------------------------------- taqiqlangan chaqiruvlar
@pytest.mark.parametrize("method", ["getUpdates", "setWebhook", "deleteWebhook", "answerCallbackQuery", "editMessageReplyMarkup"])
def test_forbidden_methods_never_hit_network(monkeypatch, method):
    monkeypatch.setattr(bot.requests, "post", lambda *a, **k: pytest.fail("tarmoqqa so'rov ketdi"))
    assert bot.Telegram("1:x").call(method) is None


def test_set_and_delete_webhook_forbidden_even_if_inbound_enabled(monkeypatch):
    monkeypatch.setattr(bot, "INBOUND_ENABLED", True)
    monkeypatch.setattr(bot.requests, "post", lambda *a, **k: pytest.fail("tarmoqqa so'rov ketdi"))
    assert bot.Telegram("1:x").call("deleteWebhook") is None
    assert bot.Telegram("1:x").call("setWebhook", url="https://x") is None


def test_source_has_no_webhook_or_polling_calls():
    import tg_send
    for mod in (scanner, tg_send):
        src = open(mod.__file__, encoding="utf-8").read()
        assert not any(m in src for m in ("getUpdates", "setWebhook", "deleteWebhook"))
    bot_src = open(bot.__file__, encoding="utf-8").read()
    # bot.py da bu nomlar faqat taqiq ro'yxatlari va izohlarda; tg.call("getUpdates") kabi chaqiruv yo'q.
    assert 'call("getUpdates"' not in bot_src and "call(\n        \"getUpdates\"" not in bot_src
    assert not any(f'call("{m}"' in bot_src for m in ("setWebhook", "deleteWebhook"))


# ------------------------------------------------------------- holat: yo'q / init / zaxira
def test_missing_state_without_init_creates_nothing(env):
    assert bot.run() == 0
    assert not env["enc"].exists() and not (env["tmp"] / "state.enc.seq").exists()
    assert env["api"].methods == []


def test_missing_state_with_backup_fails_closed(env, monkeypatch):
    monkeypatch.setenv("BOT_STATE_MIN_SEQ", "3")
    assert bot.run() == 2
    assert not env["enc"].exists() and env["api"].methods == []


def test_explicit_init_creates_empty_state(env, monkeypatch):
    monkeypatch.setenv("BOT_STATE_INIT", "true")
    assert bot.run() == 0
    data = state_store.read(str(env["enc"]), env["key"], "bot")
    assert data["positions"] == {} and (env["tmp"] / "state.enc.seq").exists()
    assert "getUpdates" not in env["api"].methods


def test_init_never_resets_existing_state(env, monkeypatch):
    _write_state(env, {"AAA": dict(POS)})
    monkeypatch.setenv("BOT_STATE_INIT", "true")
    assert bot.run(no_prices=True) == 0
    assert "AAA" in state_store.read(str(env["enc"]), env["key"], "bot")["positions"]


def test_corrupt_state_untouched(env):
    env["enc"].write_bytes(b"AKS1" + os.urandom(48))
    before = env["enc"].read_bytes()
    assert bot.run() == 2 and env["enc"].read_bytes() == before and env["api"].methods == []


# ------------------------------------------------------------- webhook faol, ogohlantirishlar
def test_webhook_active_run_never_polls_and_alerts_outbound(env, monkeypatch):
    _write_state(env, {"AAA": dict(POS)})
    _bars(monkeypatch, [(T0 + 300, 100.0, 101.0, 94.0, 96.0)])
    assert bot.run() == 0
    assert env["api"].methods == ["sendMessage"]
    payload = env["api"].payloads[0]
    assert "reply_markup" not in payload and "Stop-Loss" in payload["text"] and "qabul qilmaydi" in payload["text"]
    data = state_store.read(str(env["enc"]), env["key"], "bot")
    assert data["positions"]["AAA"]["alerts"] == ["stop"] and data["positions"]["AAA"]["last_bar_ts"] == T0 + 300


def test_delivery_failure_not_marked_then_retried(env, monkeypatch):
    _write_state(env, {"AAA": dict(POS)})
    _bars(monkeypatch, [(T0 + 300, 100.0, 101.0, 94.0, 96.0)])
    env["api"].send_ok = [False, True]
    assert bot.run() == 0
    pos = state_store.read(str(env["enc"]), env["key"], "bot")["positions"]["AAA"]
    assert pos["alerts"] == [] and "last_bar_ts" not in pos
    assert bot.run() == 0
    pos = state_store.read(str(env["enc"]), env["key"], "bot")["positions"]["AAA"]
    assert pos["alerts"] == ["stop"] and env["api"].methods == ["sendMessage", "sendMessage"]
    assert bot.run() == 0 and env["api"].methods.count("sendMessage") == 2  # takror yuborilmaydi


def test_network_error_on_send_is_not_marked(env, monkeypatch):
    _write_state(env, {"AAA": dict(POS)})
    _bars(monkeypatch, [(T0 + 300, 100.0, 101.0, 94.0, 96.0)])
    monkeypatch.setattr(bot.requests, "post", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("x")))
    assert bot.run() == 0
    assert state_store.read(str(env["enc"]), env["key"], "bot")["positions"]["AAA"]["alerts"] == []


def test_bars_unavailable_keeps_cursor(env, monkeypatch):
    _write_state(env, {"AAA": dict(POS)})
    monkeypatch.setattr(bot, "fetch_bars", lambda t, since: None)
    assert bot.run() == 0 and env["api"].methods == []
    assert "last_bar_ts" not in state_store.read(str(env["enc"]), env["key"], "bot")["positions"]["AAA"]


# ------------------------------------------------------------- skaner hisobotlari
def _cand():
    from types import SimpleNamespace
    return SimpleNamespace(ticker="AAA", entry_price=100.0, close=100.0, stop_loss=95.0, take_profit=110.0,
                           shares=5, signal="KUCHLI KIRISH")


@pytest.mark.parametrize("paper", [True, False])
def test_report_has_no_callbacks_or_command_promises(paper):
    kb = scanner.build_inline_keyboard([_cand()], allow_buy=not paper)
    assert kb["inline_keyboard"] and not any("callback_data" in b for row in kb["inline_keyboard"] for b in row)
    import inspect
    src = inspect.getsource(scanner.build_telegram_messages)
    for promise in ("Olindi", "/portfel", "/narx", "/sotildi"):
        assert promise not in src
