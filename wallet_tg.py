"""WalletTg (Telegram Wallet) derivation, deploy + key rotation, and toncenter client."""

import argparse
import asyncio
import base64
import hashlib
import os
import secrets
import time
from typing import Callable, Optional

import aiohttp
import pytoniq_core as pc
from pytoniq_core.crypto.keys import words as BIP39_WORDS
from pytoniq_core.crypto.signature import sign_message
from ton_core import multichain_mnemonic_is_valid, multichain_mnemonic_to_private_key

TRAMPOLINE_BOC_HEX = (
    "b5ee9c7241010101001a000030ff00209821d7498308b9f240df8085f833d0ed1e20ed53d969427e39"
)
TRAMPOLINE_CODE_HASH = bytes.fromhex(
    "9149ae51c1e4689710cebf7830297b16acfbadb363a920a537893e7ffeeca768"
)

NETWORKS = {
    "mainnet": {
        "subwallet_id": 0x7FFF7F11,
        "test_only": False,
        "endpoint": "https://toncenter.com/api/v2",
    },
    "testnet": {
        "subwallet_id": 0x7FFF7FFD,
        "test_only": True,
        "endpoint": "https://testnet.toncenter.com/api/v2",
    },
}

OP_CHANGE_KEY_E = 0xFBBA99C8
KEY_ROTATION_TAG = 0x4B45595F524F544154494F4E  # ASCII "KEY_ROTATION" (96 bits)

_trampoline_cell: Optional[pc.Cell] = None


def trampoline_code() -> pc.Cell:
    global _trampoline_cell
    if _trampoline_cell is None:
        _trampoline_cell = pc.Cell.one_from_boc(bytes.fromhex(TRAMPOLINE_BOC_HEX))
    return _trampoline_cell


def generate_signing_words() -> list[str]:
    """Generate 12 valid BIP39 words (128-bit entropy + 4-bit sha256 checksum)."""
    entropy = secrets.token_bytes(16)
    cs = hashlib.sha256(entropy).digest()[0] >> 4
    bits = (int.from_bytes(entropy, "big") << 4) | cs
    phrase = [BIP39_WORDS[(bits >> (11 * (11 - i))) & 0x7FF] for i in range(12)]
    if not multichain_mnemonic_is_valid(phrase):
        raise RuntimeError("Generated BIP39 phrase failed checksum")
    return phrase


def phrase_to_keypair(phrase_words: list[str]) -> tuple[bytes, bytes]:
    """Derive (priv64, pub32) via BIP39 + SLIP-0010 m/44'/607'/0'."""
    pub, priv = multichain_mnemonic_to_private_key(phrase_words)
    return priv, pub


def build_state_init(public_key: bytes, network: str = "mainnet") -> pc.StateInit:
    if len(public_key) != 32:
        raise ValueError("public_key must be 32 bytes")
    net = NETWORKS[network]
    data = (
        pc.begin_cell()
        .store_uint(0x00, 8)
        .store_uint(0, 32)
        .store_uint(net["subwallet_id"], 32)
        .store_bytes(public_key)
        .end_cell()
    )
    return pc.StateInit(code=trampoline_code(), data=data)


def wallet_tg_address(
    public_key: bytes, network: str = "mainnet", bounceable: bool = False
) -> str:
    net = NETWORKS[network]
    si = build_state_init(public_key, network)
    addr = pc.Address((0, si.serialize().hash))
    return addr.to_str(
        is_user_friendly=True,
        is_url_safe=True,
        is_bounceable=bounceable,
        is_test_only=net["test_only"],
    )


def build_deploy_and_rotate(
    anchor_priv: bytes,
    anchor_pub: bytes,
    new_priv: bytes,
    new_pub: bytes,
    network: str = "mainnet",
    seqno: int = 0,
    deploy: bool = True,
    valid_until: Optional[int] = None,
) -> tuple[str, str]:
    """Build external-in BOC that deploys WalletTg (if needed) and rotates key to new_pub."""
    net = NETWORKS[network]
    if valid_until is None:
        valid_until = int(time.time()) + 180

    si = build_state_init(anchor_pub, network)
    addr = pc.Address((0, si.serialize().hash))

    proof_payload = (
        pc.begin_cell()
        .store_uint(KEY_ROTATION_TAG, 96)
        .store_int(addr.wc, 8)
        .store_bytes(addr.hash_part)
        .end_cell()
    )
    rotation_sig = sign_message(proof_payload.hash, new_priv)

    request = (
        pc.begin_cell()
        .store_uint(OP_CHANGE_KEY_E, 32)
        .store_uint(net["subwallet_id"], 32)
        .store_uint(valid_until, 32)
        .store_uint(seqno, 32)
        .store_bytes(new_pub)
        .store_ref(pc.begin_cell().store_bytes(rotation_sig).end_cell())
        .store_ref(pc.begin_cell().store_bytes(b"\x00" * 32).end_cell())
        .end_cell()
    )

    signature = sign_message(request.hash, anchor_priv)
    body = (
        pc.begin_cell()
        .store_bytes(signature)
        .store_slice(request.begin_parse())
        .end_cell()
    )

    msg = pc.MessageAny(
        info=pc.ExternalMsgInfo(src=None, dest=addr, import_fee=0),
        init=si if deploy else None,
        body=body,
    )
    boc_b64 = base64.b64encode(msg.serialize().to_boc()).decode("ascii")
    addr_str = addr.to_str(
        is_user_friendly=True,
        is_url_safe=True,
        is_bounceable=False,
        is_test_only=net["test_only"],
    )
    return boc_b64, addr_str


class ToncenterClient:
    def __init__(self, network: str = "mainnet", api_key: str = "") -> None:
        self.base = NETWORKS[network]["endpoint"]
        self.api_key = api_key.strip()

    async def _call(
        self,
        session: aiohttp.ClientSession,
        path: str,
        method: str = "GET",
        payload: Optional[dict] = None,
        attempt: int = 0,
    ):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        url = self.base + path
        kwargs = {"headers": headers, "timeout": aiohttp.ClientTimeout(total=20)}
        if payload is not None:
            kwargs["json"] = payload
        async with session.request(method, url, **kwargs) as resp:
            if resp.status == 429 and attempt < 5:
                await asyncio.sleep(1.2 * (attempt + 1))
                return await self._call(session, path, method, payload, attempt + 1)
            data = await resp.json(content_type=None)
            if not data or not data.get("ok"):
                err = data.get("error") if isinstance(data, dict) else f"HTTP {resp.status}"
                raise RuntimeError(f"toncenter: {err}")
            return data["result"]

    async def get_state(self, session: aiohttp.ClientSession, address: str) -> dict:
        r = await self._call(session, f"/getAddressInformation?address={address}")
        return {"state": r["state"], "balance": int(r["balance"])}

    async def get_number(
        self, session: aiohttp.ClientSession, address: str, method: str
    ) -> int:
        r = await self._call(
            session,
            "/runGetMethod",
            method="POST",
            payload={"address": address, "method": method, "stack": []},
        )
        if r.get("exit_code") != 0:
            raise RuntimeError(f"{method}: exit code {r.get('exit_code')}")
        return int(r["stack"][0][1], 0)

    async def get_public_key_hex(
        self, session: aiohttp.ClientSession, address: str
    ) -> str:
        val = await self.get_number(session, address, "get_public_key")
        return f"{val:064x}"

    async def send_boc(self, session: aiohttp.ClientSession, boc_b64: str) -> dict:
        return await self._call(
            session, "/sendBoc", method="POST", payload={"boc": boc_b64}
        )


def format_ton(nano: int) -> str:
    s = f"{nano:010d}"
    integer = s[:-9]
    frac = s[-9:].rstrip("0")
    return f"{integer}.{frac}" if frac else integer


async def activate_and_rotate(
    anchor_words: list[str],
    signing_words: list[str],
    network: str = "mainnet",
    api_key: str = "",
    min_balance_nano: int = 10_000_000,
    timeout_s: int = 120,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict:
    """Deploy WalletTg and rotate key from anchor_words to signing_words."""
    if len(anchor_words) != 12 or len(signing_words) != 12:
        raise ValueError("Нужно 12 anchor-слов и 12 signing-слов (всего 24)")
    if not multichain_mnemonic_is_valid(anchor_words):
        raise ValueError("Первые 12 слов (anchor) невалидны")
    if not multichain_mnemonic_is_valid(signing_words):
        raise ValueError("Вторые 12 слов (signing) невалидны")

    anchor_priv, anchor_pub = phrase_to_keypair(anchor_words)
    signing_priv, signing_pub = phrase_to_keypair(signing_words)
    address = wallet_tg_address(anchor_pub, network=network, bounceable=False)

    client = ToncenterClient(network=network, api_key=api_key)
    async with aiohttp.ClientSession() as session:
        st = await client.get_state(session, address)
        if st["balance"] < min_balance_nano:
            raise RuntimeError(
                f"Недостаточно средств на {address}: баланс {format_ton(st['balance'])} TON/GRAM, "
                f"нужно минимум {format_ton(min_balance_nano)} (рекомендуется 0.1)"
            )

        seqno = 0
        deploy = True
        if st["state"] == "active":
            deploy = False
            onchain_key = await client.get_public_key_hex(session, address)
            if onchain_key == signing_pub.hex():
                return {"status": "already_switched", "address": address}
            if onchain_key != anchor_pub.hex():
                raise RuntimeError("В контракте уже установлен другой (не anchor) ключ")
            seqno = await client.get_number(session, address, "seqno")
        elif st["state"] != "uninitialized":
            raise RuntimeError(f"Неподходящее состояние контракта: {st['state']}")

        boc_b64, _ = build_deploy_and_rotate(
            anchor_priv=anchor_priv,
            anchor_pub=anchor_pub,
            new_priv=signing_priv,
            new_pub=signing_pub,
            network=network,
            seqno=seqno,
            deploy=deploy,
        )
        await client.send_boc(session, boc_b64)
        if progress_cb:
            progress_cb(f"Транзакция отправлена на {address}, жду подтверждения...")

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            await asyncio.sleep(4)
            try:
                onchain_key = await client.get_public_key_hex(session, address)
                if onchain_key == signing_pub.hex():
                    return {"status": "switched", "address": address}
            except Exception:
                pass
        raise RuntimeError("Таймаут ожидания смены ключа (проверь в эксплорере через минуту)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Telegram Wallet (WalletTg) activation & key rotation")
    parser.add_argument("--words", required=True, help="24 words (12 anchor + 12 signing) separated by spaces")
    parser.add_argument("--network", choices=["mainnet", "testnet"], default="mainnet")
    parser.add_argument("--api-key", default=os.environ.get("TONCENTER_API_KEY", ""))
    args = parser.parse_args()

    w = args.words.strip().split()
    if len(w) != 24:
        raise SystemExit(f"Expected 24 words, got {len(w)}")
    res = asyncio.run(
        activate_and_rotate(
            w[:12],
            w[12:],
            network=args.network,
            api_key=args.api_key,
            progress_cb=lambda m: print(m, flush=True),
        )
    )
    print(f"OK ({res['status']}): {res['address']}")


if __name__ == "__main__":
    main()
