import os
import sys
from types import SimpleNamespace

from ton_vanity import BASE64URL_CHARS, run_search


def ask_suffix() -> str:
    while True:
        raw = input("Какие символы в конце адреса нужны (например, osint): ").strip()
        if not raw or len(raw) > 48:
            print("Нужно от 1 до 48 символов.")
            continue
        bad = [c for c in raw if c not in BASE64URL_CHARS]
        if bad:
            print(f"Недопустимые символы для TON-адреса: {''.join(bad)} (разрешены A-Z, a-z, 0-9, -, _)")
            continue
        return raw


def ask_case_sensitive() -> bool:
    ans = input("Учитывать регистр букв? [y/N]: ").strip().lower()
    return ans in ("y", "yes", "д", "да")


def ask_strict_w5() -> bool:
    while True:
        ans = input("Искать во всех форматах (быстрее в ~4x) или строго W5 UQ? [1=все (Enter) / 2=строго W5 UQ]: ").strip().lower()
        if ans in ("", "1", "все", "all", "both"):
            return False
        if ans in ("2", "w5", "w5 uq", "uq", "ц5"):
            return True
        print("Введи 1 (все форматы) или 2 (строго W5 UQ).")


def estimate_odds(suffix: str, case_sensitive: bool) -> int:
    odds = 1
    for c in suffix:
        if not case_sensitive and c.isalpha():
            odds *= 32
        else:
            odds *= 64
    return odds


def main():
    print("TON Vanity Generator (12 слов для Tonkeeper, GPU)\n")
    try:
        suffix = ask_suffix()
        case_sensitive = ask_case_sensitive()
        strict_w5 = ask_strict_w5()

        odds = estimate_odds(suffix, case_sensitive)
        if not strict_w5:
            odds = max(1, odds // 4)
        print(f"\nШанс на 1 попытку: ~1 к {odds:,}. Запускаю подбор на GPU...\n", flush=True)

        args = SimpleNamespace(
            mode="bip39",
            suffix=suffix,
            case_sensitive=case_sensitive,
            version="w5" if strict_w5 else "both",
            bounceable="uq" if strict_w5 else "both",
            batch=0,
            threads=os.cpu_count() or 8,
            sleep=0.0,
            count=1,
            out=os.path.join(os.path.dirname(os.path.abspath(__file__)), "found_wallets.txt"),
            test=False,
        )
        run_search(args)
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
        sys.exit(0)


if __name__ == "__main__":
    main()
