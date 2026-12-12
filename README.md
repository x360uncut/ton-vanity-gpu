# ton-vanity-gpu

GPU-accelerated TON vanity wallet generator that outputs ready-to-import **12-word (BIP39 / Multichain TEP-3)** or **24-word (TON native)** seed phrases compatible with Tonkeeper (`W5 / v5r1` and `v4r2`).

## How it works

Instead of brute-forcing raw Ed25519 private keys (which cannot be converted back into a 12/24-word seed phrase), this tool runs a hybrid GPU + multi-threaded CPU pipeline:

1. **GPU (`ton_pbkdf2.cu`)** - compiled at runtime via `libnvrtc` (no `nvcc` toolkit installation required). Expands a 256-bit CSPRNG key (`secrets.token_bytes(32)`) per batch via `ChaCha12` into valid mnemonic phrases and runs `PBKDF2-HMAC-SHA512` (2048 rounds + SLIP-0010 `m/44'/607'/0'` for `bip39`, or 390 + 100,000 rounds with midstate precomputation for `ton24`).
2. **CPU (`check_cpu.c`)** - auto-compiled `libsodium` + `OpenSSL` multi-threaded checker that derives Ed25519 public keys, computes `StateInit` hashes (`W5` / `v4r2`), encodes `UQ`/`EQ` addresses with `CRC16-CCITT`, and matches the target suffix.
3. **Verification (`ton_vanity.py`)** - double-checks every match against `tonutils` before printing and saving to `found_wallets.txt`.

## Requirements

- Linux with NVIDIA GPU and driver (`libcuda.so.1`)
- `gcc`, `libsodium`, `openssl` dev headers (`sodium.h`, `openssl/sha.h`)
- Python 3.10+

On Arch Linux:
```bash
sudo pacman -S gcc libsodium openssl
```

On Ubuntu / Debian:
```bash
sudo apt install gcc libsodium-dev libssl-dev
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the GPU vs CPU self-test:
```bash
python ton_vanity.py --test
```

## Usage

Interactive mode (prompts for suffix, case sensitivity, and wallet mode):
```bash
python run.py
```

Or run via CLI - search for a 12-word BIP39 wallet ending in `osint` (case-insensitive, checks `W5` + `v4r2` and `UQ` + `EQ`):
```bash
python ton_vanity.py --suffix osint
```

Strictly match `W5 (v5r1)` non-bounceable (`UQ...`) only:
```bash
python ton_vanity.py --suffix osint --version w5 --bounceable uq
```

Use 24-word TON native mnemonic (~100x slower due to 100k PBKDF2 rounds):
```bash
python ton_vanity.py --mode ton24 --suffix osin
```

Add cooldown between GPU batches to keep temperatures/fan noise lower:
```bash
python ton_vanity.py --suffix osint --sleep 0.1
```

### CLI Options

- `--mode {bip39,ton24}` - `bip39` (12 words, default) or `ton24` (24 words)
- `--suffix STR` - target address suffix (1-48 base64url chars)
- `--case-sensitive` - match exact letter case (default: case-insensitive)
- `--version {w5,v4r2,both}` - wallet contract version (default: `both`)
- `--bounceable {uq,eq,both}` - address format `UQ`, `EQ`, or `both` (default: `both`)
- `--batch N` - GPU batch size (default: `262144` for `bip39`, `2097152` for `ton24`)
- `--threads N` - CPU checker threads (default: all CPU cores)
- `--sleep SEC` - cooldown sleep between batches (default: `0.0`)
- `--count N` - stop after finding N wallets, `0` for infinite (default: `1`)
- `--out FILE` - output file path (default: `found_wallets.txt`)
- `--test` - run GPU vs CPU self-test and exit

Note: `requirements.txt` uses `nvidia-cuda-nvrtc-cu12` (CUDA 12 runtime compiler wheel), which works with NVIDIA drivers supporting CUDA 12+ without installing the full CUDA Toolkit.

## Benchmarks (RTX 3070, 12-word `bip39` mode)

At ~200,000 mnemonics/sec (~800,000 addresses/sec across `W5+v4r2` and `UQ+EQ`), average search time for case-insensitive letters:

| Suffix length | Odds (letters, CI) | Avg time (`W5+v4r2`, `UQ+EQ`) | Avg time (`W5 UQ` only) |
| --- | --- | --- | --- |
| 1-3 chars | up to 1 in 32,768 | < 0.2s | < 0.2s |
| 4 chars | 1 in 1.05M | 1.5 - 5s | ~5s |
| 5 chars | 1 in 33.5M | ~40s | ~2.5 min |
| 6 chars | 1 in 1.07B | ~22 min | ~1.5 hours |
| 7 chars | 1 in 34.3B | ~12 hours | ~2 days |

For `ton24` mode (24-word TON native), multiply times by ~100x.

## Security

Generated seed phrases are printed to stdout and appended to `found_wallets.txt` (excluded via `.gitignore`). Never commit or share `found_wallets.txt`.
