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
- Eski ochiq matnli state.json shifrlanadi; ochiq fayl faqat tekshiruvdan keyin o'chiriladi.
- seq hisoblagichi: mazmun o'zgarsa oshadi. Zaxiradagi seq'dan kichik holat = rollback (xato).
- Fayl yo'qligi jim bo'sh holat emas: birinchi marta aniq init yoki zaxiradan tiklash kerak.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import secrets
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"AKS1"
META_KEYS = ("seq", "content_hash", "updated_at")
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


def content_hash(data: Dict) -> str:
    body = {k: v for k, v in data.items() if k not in META_KEYS}
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write(path: str, data: Dict, key: bytes, name: str) -> Dict:
    """Shifrlab atomik yozadi va qayta o'qib tekshiradi.

    seq: mazmun o'zgargandagina 1 ga oshadi (rollback va yo'qotishni aniqlash uchun).
    Qaytaradi: {"seq": int, "changed": bool}
    """
    data = dict(data)
    h = content_hash(data)
    changed = h != data.get("content_hash")
    data["seq"] = int(data.get("seq") or 0) + (1 if changed else 0)
    data["content_hash"] = h
    data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    atomic_write(path, encrypt(data, key, name))
    back = read(path, key, name)
    if back is None or back.get("content_hash") != h or content_hash(back) != h:
        raise StateError("yozilgan holatni qayta o'qib tasdiqlab bo'lmadi")
    return {"seq": data["seq"], "changed": changed}


def check_seq(data: Dict, min_seq: int) -> None:
    """Keshdan eski nusxa tiklanganini (rollback) aniqlaydi."""
    seq = int(data.get("seq") or 0)
    if seq < min_seq:
        raise StateError(f"holat eski nusxaga qaytgan (seq {seq} < zaxiradagi {min_seq}); zaxiradan tiklang")


def load_or_init(path: str, key: bytes, name: str, init: bool, min_seq: int, empty: Dict) -> Dict:
    """Holatni o'qiydi. Fayl yo'q bo'lsa jim bo'sh holat QAYTARMAYDI.

    - zaxira bor (min_seq > 0), fayl yo'q: holat yo'qolgan -> StateError (zaxiradan tiklash kerak);
    - zaxira ham yo'q, init so'ralmagan: StateError (birinchi marta aniq init kerak);
    - init so'ralgan va hech qanday holat/zaxira yo'q: bo'sh holat (seq 0).
    """
    data = read(path, key, name)
    if data is None:
        if min_seq > 0:
            raise StateError(f"{name} holati topilmadi, lekin zaxira bor (seq {min_seq}): yo'qolgan, zaxiradan tiklang")
        if not init:
            raise StateError(f"{name} holati topilmadi: birinchi ishga tushirish uchun aniq init kerak")
        out = dict(empty)
        out["seq"] = 0
        return out
    check_seq(data, min_seq)
    return data


def migrate_plaintext(plain_path: str, enc_path: str, key: bytes, name: str, validate=None) -> bool:
    """Eski ochiq matnli JSON'ni shifrlaydi.

    Ochiq fayl FAQAT shifrlangan nusxa qayta o'qilib, sxemadan o'tib, mazmuni manba bilan
    bir xil ekani tasdiqlangandan keyin o'chiriladi. Har qanday xatoda StateError, ochiq fayl qoladi.
    Migratsiya bo'lsa True.
    """
    if not os.path.exists(plain_path):
        return False
    try:
        with open(plain_path, "r", encoding="utf-8") as f:
            legacy = json.load(f)
    except (OSError, ValueError) as e:
        raise StateError(f"eski ochiq holat buzilgan, qo'lda tekshirish kerak: {e}") from e
    if not isinstance(legacy, dict):
        raise StateError("eski ochiq holat obyekt emas")
    if validate:
        validate(legacy)
    legacy_body = {k: v for k, v in legacy.items() if k not in META_KEYS}
    if os.path.exists(enc_path):
        # Ikkalasi ham bor. Shifrlangani ochilmasa yoki sxemadan o'tmasa: StateError, ochiq fayl qoladi.
        enc = read(enc_path, key, name)
        if validate:
            validate(enc)
        if enc.get("legacy_hash") != content_hash(legacy_body):
            raise StateError("shifrlangan holat bu eski fayldan migratsiya qilinmagan; qo'lda tekshirish kerak")
        os.remove(plain_path)
        return False
    data = dict(legacy_body)
    data["legacy_hash"] = content_hash(legacy_body)
    write(enc_path, data, key, name)
    back = read(enc_path, key, name)
    if validate:
        validate(back)
    if {k: v for k, v in back.items() if k not in META_KEYS + ("legacy_hash",)} != legacy_body:
        raise StateError("migratsiyadan keyingi mazmun manba bilan mos emas")
    os.remove(plain_path)
    return True


def parse_time(ts) -> datetime:
    try:
        t = datetime.fromisoformat(str(ts))
    except ValueError as e:
        raise StateError(f"vaqt noto'g'ri: {ts!r}") from e
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    if t - datetime.now(timezone.utc) > timedelta(minutes=10):
        raise StateError(f"vaqt kelajakda: {ts!r}")
    return t


def finite(x, what: str, positive: bool = True) -> float:
    if isinstance(x, bool):
        raise StateError(f"{what} son emas")
    try:
        v = float(x)
    except (TypeError, ValueError) as e:
        raise StateError(f"{what} son emas") from e
    if not math.isfinite(v) or (positive and v <= 0):
        raise StateError(f"{what} {'musbat ' if positive else ''}chekli son emas")
    return v


def min_seq_from_env(env: str) -> int:
    raw = os.getenv(env, "").strip()
    if not raw:
        return 0
    try:
        return max(int(raw), 0)
    except ValueError as e:
        raise StateError(f"{env} butun son emas") from e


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
