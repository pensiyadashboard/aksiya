"""
Telegram'ga ishonchli yuborish.
================================
- Har bir chat va har bir xabar bo'lagi alohida: bittasidagi xato qolganlarini to'xtatmaydi.
- 429 (juda ko'p so'rov): Telegram aytgan retry_after kutiladi, ko'pi bilan MAX_RETRIES marta.
- 5xx va tarmoq xatosi: qisqa kutib qayta urinish.
- HTML parse xatosi bo'lsa, xabar teglarsiz oddiy matn sifatida qayta yuboriladi.
- Log'da token va chat ID ko'rinmaydi.
"""

from __future__ import annotations

import html
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import requests

MAX_RETRIES = 2
MAX_WAIT_S = 30.0
API = "https://api.telegram.org"

_sleep: Callable[[float], None] = time.sleep


def redact(text: str, token: Optional[str] = None) -> str:
    """Matndan bot tokeni va chat ID'larni olib tashlaydi."""
    s = str(text)
    tok = token if token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
    if tok:
        s = s.replace(tok, "***")
    s = re.sub(r"bot\d+:[A-Za-z0-9_-]{20,}", "bot***", s)
    s = re.sub(r"(chat_id['\"]?\s*[:=]\s*['\"]?)-?\d+", r"\1***", s)
    return s


def mask_chat(chat_id) -> str:
    s = str(chat_id)
    return f"…{s[-3:]}" if len(s) > 3 else "***"


def html_to_text(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s))


@dataclass
class Delivery:
    sent: int = 0
    failed: int = 0
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed == 0

    def add(self, other: "Delivery") -> None:
        self.sent += other.sent
        self.failed += other.failed
        self.errors += other.errors

    def summary(self) -> str:
        if self.failed == 0:
            return f"Telegram: {self.sent} ta xabar yuborildi"
        return f"Telegram: {self.sent} ta yuborildi, {self.failed} ta XATO ({'; '.join(self.errors[:5])})"


def _post(token: str, method: str, timeout: float, **kw) -> requests.Response:
    return requests.post(f"{API}/bot{token}/{method}", timeout=timeout, **kw)


def call(token: str, method: str, timeout: float = 20, **kw) -> Dict:
    """Bitta API chaqiruvi, 429/5xx/tarmoq xatosida chegaralangan qayta urinish.

    Qaytaradi: {"ok": bool, "description": str, "status": int}
    """
    last = {"ok": False, "description": "", "status": 0}
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = _post(token, method, timeout, **kw)
        except requests.RequestException as e:
            last = {"ok": False, "description": redact(type(e).__name__ + ": " + str(e), token), "status": 0}
            if attempt < MAX_RETRIES:
                _sleep(min(2.0 * (attempt + 1), MAX_WAIT_S))
                continue
            return last
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if resp.ok and data.get("ok", True):
            return {"ok": True, "description": "", "status": resp.status_code}
        desc = redact(str(data.get("description") or resp.text[:200]), token)
        last = {"ok": False, "description": desc, "status": resp.status_code}
        if resp.status_code == 429 and attempt < MAX_RETRIES:
            wait = float((data.get("parameters") or {}).get("retry_after", 5))
            _sleep(min(max(wait, 1.0), MAX_WAIT_S))
            continue
        if resp.status_code >= 500 and attempt < MAX_RETRIES:
            _sleep(min(2.0 * (attempt + 1), MAX_WAIT_S))
            continue
        return last
    return last


def send_message(token: str, chat_id, text: str, reply_markup: Optional[Dict] = None) -> Delivery:
    payload: Dict = {"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    res = call(token, "sendMessage", json=payload)
    if not res["ok"] and res["status"] == 400 and "parse" in res["description"].lower():
        # Faqat HTML formati xatosi bo'lsa oddiy matn bilan qayta yuboramiz.
        plain = {k: v for k, v in payload.items() if k != "parse_mode"}
        plain["text"] = html_to_text(text)
        res = call(token, "sendMessage", json=plain)
    if res["ok"]:
        return Delivery(sent=1)
    return Delivery(failed=1, errors=[f"chat {mask_chat(chat_id)}: {res['status']} {res['description'][:120]}"])


def send_document(token: str, chat_id, file_path: str, caption: str = "", mime: str = "text/csv") -> Delivery:
    try:
        with open(file_path, "rb") as fh:
            res = call(
                token, "sendDocument", timeout=60,
                data={"chat_id": chat_id, "caption": caption},
                files={"document": (os.path.basename(file_path), fh, mime)},
            )
    except OSError as e:
        res = {"ok": False, "status": 0, "description": str(e)}
    if res["ok"]:
        return Delivery(sent=1)
    return Delivery(failed=1, errors=[f"chat {mask_chat(chat_id)} fayl: {res['status']} {res['description'][:120]}"])


def broadcast(
    token: str,
    chat_ids: List,
    messages: List[str],
    reply_markup: Optional[Dict] = None,
    documents: Optional[List[tuple]] = None,
) -> Delivery:
    """Har chatga barcha bo'laklarni yuboradi. Tugmalar oxirgi bo'lakka qo'yiladi.

    documents: [(fayl_yo'li, izoh, mime), ...] — har chatga xabarlardan keyin yuboriladi.
    """
    total = Delivery()
    for cid in chat_ids:
        for idx, msg in enumerate(messages):
            markup = reply_markup if idx == len(messages) - 1 else None
            total.add(send_message(token, cid, msg, markup))
        for path, caption, mime in documents or []:
            if path and os.path.isfile(path):
                total.add(send_document(token, cid, path, caption, mime))
    return total
