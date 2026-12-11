"""
Shifrlangan holat ombori (portfel va paper jurnal uchun).
=========================================================
Holat fayllari GitHub Actions keshida saqlanadi. Public repoda kesh begonalarga
ochiq bo'lishi mumkin, shuning uchun fayl AES-256-GCM bilan shifrlanadi.
Kalit faqat GitHub Secret'da turadi: STATE_KEY (base64, 32 bayt).

Kalit yaratish:  python state_store.py --new-key

Qoidalar:
- Kalit yo'q yoki fayl buzilgan bo'lsa, StateError ko'tariladi. Chaqiruvchi
  holatni bo'sh deb hisoblab ustidan yozmasligi kerak (fail-closed).
- Yozish atomik: vaqtinchalik fayl, fsync, keyin os.replace.
- Eski ochiq matnli state.json bir marta shifrlanadi va o'chiriladi (migratsiya).
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import sys
import tempfile
from datetime import datetime, timezone
from typing import Dict, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"AKS1"
NONCE_LEN = 12


class StateError(Exception):
    """Holatni o'qib yoki yozib bo'lmadi (kalit yo'q, noto'g'ri yoki fayl buzilgan)."""


def load_key(env: str = "STATE_KEY") -> bytes:
    raw = os.getenv(env, "").strip()
    if not raw:
        raise StateError(f"{env} sozlanmagan (GitHub Secret)")
    try:
        key = base64.b64decode(raw, validate=True)
    except (ValueError, TypeError) as e:
        raise StateError(f"{env} base64 emas") from e
    if len(key) != 32:
        raise StateError(f"{env} 32 bayt bo'lishi kerak")
    return key


def new_key() -> str:
    return base64.b64encode(secrets.token_bytes(32)).decode()


def _aad(name: str) -> bytes:
    return b"aksiya-state-v1:" + name.encode()


def encrypt(data: Dict, key: bytes, name: str) -> bytes:
    nonce = secrets.token_bytes(NONCE_LEN)
    plain = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return MAGIC + nonce + AESGCM(key).encrypt(nonce, plain, _aad(name))


def decrypt(blob: bytes, key: bytes, name: str) -> Dict:
    if len(blob) < len(MAGIC) + NONCE_LEN + 16 or not blob.startswith(MAGIC):
        raise StateError("shifrlangan fayl formati noto'g'ri")
    nonce = blob[len(MAGIC): len(MAGIC) + NONCE_LEN]
    try:
        plain = AESGCM(key).decrypt(nonce, blob[len(MAGIC) + NONCE_LEN:], _aad(name))
    except InvalidTag as e:
        raise StateError("kalit noto'g'ri yoki fayl o'zgartirilgan") from e
    try:
        data = json.loads(plain.decode("utf-8"))
    except ValueError as e:
        raise StateError("ichki JSON buzilgan") from e
    if not isinstance(data, dict):
        raise StateError("holat JSON obyekt emas")
    return data


def atomic_write(path: str, blob: bytes) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read(path: str, key: bytes, name: str) -> Optional[Dict]:
    """Faylni o'qiydi. Fayl yo'q bo'lsa None; buzilgan bo'lsa StateError."""
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise StateError(f"faylni o'qib bo'lmadi: {e}") from e
    return decrypt(blob, key, name)


def write(path: str, data: Dict, key: bytes, name: str) -> None:
    data = dict(data)
    data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    atomic_write(path, encrypt(data, key, name))


def migrate_plaintext(plain_path: str, enc_path: str, key: bytes, name: str) -> bool:
    """Eski ochiq matnli JSON'ni shifrlaydi va o'chiradi. Migratsiya bo'lsa True."""
    if not os.path.exists(plain_path):
        return False
    if os.path.exists(enc_path):
        # Shifrlangani bor: eski ochiq nusxa endi kerak emas.
        os.remove(plain_path)
        return False
    try:
        with open(plain_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise StateError(f"eski state.json buzilgan, qo'lda tekshirish kerak: {e}") from e
    if not isinstance(data, dict):
        raise StateError("eski state.json obyekt emas")
    write(enc_path, data, key, name)
    os.remove(plain_path)
    return True


def age_hours(data: Dict, now: Optional[datetime] = None) -> Optional[float]:
    ts = data.get("updated_at")
    if not ts:
        return None
    try:
        t = datetime.fromisoformat(ts)
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return (now - t).total_seconds() / 3600.0


if __name__ == "__main__":
    if "--new-key" in sys.argv:
        print(new_key())
    else:
        print("Foydalanish: python state_store.py --new-key")
