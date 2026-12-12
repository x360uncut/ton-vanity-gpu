import argparse
import ctypes
import ctypes.util
import glob
import os
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from pytoniq_core.crypto.keys import mnemonic_is_valid, mnemonic_to_private_key, words
from ton_core import (
    MnemonicType,
    PrivateKey,
    multichain_mnemonic_is_valid,
    multichain_mnemonic_to_private_key,
    ton_mnemonic_is_valid,
)
from tonutils.contracts import WalletV4R2, WalletV5R1

BASE64URL_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


class VanityHit(ctypes.Structure):
    _fields_ = [
        ("idx", ctypes.c_int),
        ("ver", ctypes.c_int),
        ("bounce", ctypes.c_int),
    ]


def _find_nvrtc() -> ctypes.CDLL:
    candidates = glob.glob(
        os.path.join(sys.prefix, "lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*")
    )
    if not candidates:
        try:
            import nvidia.cuda_nvrtc.lib as nvrtc_lib
            candidates = glob.glob(os.path.join(list(nvrtc_lib.__path__)[0], "libnvrtc.so*"))
        except ImportError:
            pass
    if not candidates:
        sys_lib = ctypes.util.find_library("nvrtc")
        if sys_lib:
            candidates = [sys_lib]
    if not candidates:
        for name in ("libnvrtc.so.12", "libnvrtc.so"):
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        raise RuntimeError("libnvrtc.so not found. Install nvidia-cuda-nvrtc-cu12 or CUDA Toolkit.")
    return ctypes.CDLL(sorted(candidates)[0])


def compile_cuda_ptx(cu_path: str, arch: str = "compute_86") -> bytes:
    nvrtc = _find_nvrtc()
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTX.restype = ctypes.c_int
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

    with open(cu_path, "rb") as f:
        src = f.read()

    prog = ctypes.c_void_p()
    res = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"ton_pbkdf2.cu", 0, None, None)
    if res != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {res}")

    try:
        opts = [f"--gpu-architecture={arch}".encode(), b"--use_fast_math"]
        opts_arr = (ctypes.c_char_p * len(opts))(*opts)
        res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)
        if res != 0:
            log_size = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
            log_buf = ctypes.create_string_buffer(max(1, log_size.value))
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
            raise RuntimeError(f"NVRTC compile error:\n{log_buf.value.decode(errors='replace')}")

        ptx_size = ctypes.c_size_t()
        if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)) != 0:
            raise RuntimeError("nvrtcGetPTXSize failed")
        ptx_buf = ctypes.create_string_buffer(ptx_size.value)
        if nvrtc.nvrtcGetPTX(prog, ptx_buf) != 0:
            raise RuntimeError("nvrtcGetPTX failed")
        return ptx_buf.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))


class CudaRunner:
    def __init__(self, cu_path: str):
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self._init_signatures()
        self.mod = None
        self.ctx = None
        self._allocs: list[ctypes.c_uint64] = []

        self._chk(self.cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._chk(self.cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        major, minor = ctypes.c_int(), ctypes.c_int()
        self._chk(self.cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev), "cuDeviceGetAttribute(major)")
        self._chk(self.cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev), "cuDeviceGetAttribute(minor)")
        arch = f"compute_{major.value}{minor.value}"

        ctx = ctypes.c_void_p()
        self._chk(self.cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
        self.ctx = ctx

        ptx = compile_cuda_ptx(cu_path, arch=arch)
        mod = ctypes.c_void_p()
        self._chk(self.cuda.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData")
        self.mod = mod

        self.fn_find = ctypes.c_void_p()
        self.fn_derive = ctypes.c_void_p()
        self.fn_bip39 = ctypes.c_void_p()
        self._chk(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_find), mod, b"find_valid_phrases"), "get find")
        self._chk(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_derive), mod, b"derive_seeds"), "get derive")
        self._chk(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_bip39), mod, b"bip39_12_derive"), "get bip39")
        self._upload_words()

    def _init_signatures(self):
        c = self.cuda
        c.cuInit.argtypes = [ctypes.c_uint]
        c.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        c.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        c.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        c.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        c.cuCtxSynchronize.argtypes = []
        c.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        c.cuModuleUnload.argtypes = [ctypes.c_void_p]
        c.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        c.cuModuleGetGlobal_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_char_p,
        ]
        c.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        c.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        c.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        c.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        c.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]

    def _chk(self, code: int, name: str):
        if code != 0:
            raise RuntimeError(f"CUDA error {code} in {name}")

    def _upload_words(self):
        words_arr = (ctypes.c_char * (2048 * 8))()
        lens_arr = (ctypes.c_uint8 * 2048)()
        for i, w in enumerate(words):
            wb = w.encode("ascii")
            lens_arr[i] = len(wb)
            ctypes.memmove(ctypes.addressof(words_arr) + i * 8, wb, len(wb))
        for sym, buf, sz in [(b"WORDS", words_arr, 2048 * 8), (b"WORD_LENS", lens_arr, 2048)]:
            dptr = ctypes.c_uint64()
            dsz = ctypes.c_size_t()
            self._chk(self.cuda.cuModuleGetGlobal_v2(ctypes.byref(dptr), ctypes.byref(dsz), self.mod, sym), f"get {sym}")
            self._chk(self.cuda.cuMemcpyHtoD_v2(dptr, buf, sz), f"copy {sym}")

    def alloc(self, size: int) -> ctypes.c_uint64:
        ptr = ctypes.c_uint64()
        self._chk(self.cuda.cuMemAlloc_v2(ctypes.byref(ptr), size), "cuMemAlloc")
        self._allocs.append(ptr)
        return ptr

    def dtoh(self, dst, src_dev: ctypes.c_uint64, size: int):
        if size > 0:
            self._chk(self.cuda.cuMemcpyDtoH_v2(dst, src_dev, size), "cuMemcpyDtoH")

    def close(self):
        for ptr in self._allocs:
            if ptr.value:
                self.cuda.cuMemFree_v2(ptr)
        self._allocs.clear()
        if self.mod:
            self.cuda.cuModuleUnload(self.mod)
            self.mod = None
        if self.ctx:
            self.cuda.cuCtxDestroy_v2(self.ctx)
            self.ctx = None

    def launch_find(self, batch_key: bytes, total_phrases: int, max_valid: int, d_valid, d_count) -> int:
        zero = ctypes.c_int(0)
        self._chk(self.cuda.cuMemcpyHtoD_v2(d_count, ctypes.byref(zero), 4), "zero count")
        k0, k1, k2, k3 = (ctypes.c_uint64(x) for x in struct.unpack("<4Q", batch_key))
        a1, a2 = ctypes.c_int(total_phrases), ctypes.c_int(max_valid)
        a3, a4 = ctypes.c_uint64(d_valid.value), ctypes.c_uint64(d_count.value)
        params = (ctypes.c_void_p * 8)(
            ctypes.addressof(k0), ctypes.addressof(k1), ctypes.addressof(k2), ctypes.addressof(k3),
            ctypes.addressof(a1), ctypes.addressof(a2), ctypes.addressof(a3), ctypes.addressof(a4),
        )
        threads = 256
        blocks = (total_phrases + threads - 1) // threads
        self._chk(self.cuda.cuLaunchKernel(self.fn_find, blocks, 1, 1, threads, 1, 1, 0, None, params, None), "launch_find")
        self._chk(self.cuda.cuCtxSynchronize(), "sync find")
        h_count = ctypes.c_int()
        self.dtoh(ctypes.byref(h_count), d_count, 4)
        return min(h_count.value, max_valid)

    def launch_derive(self, d_valid, valid_count: int, d_seeds):
        if valid_count == 0:
            return
        a0, a1, a2 = ctypes.c_uint64(d_valid.value), ctypes.c_int(valid_count), ctypes.c_uint64(d_seeds.value)
        params = (ctypes.c_void_p * 3)(ctypes.addressof(a0), ctypes.addressof(a1), ctypes.addressof(a2))
        threads = 128
        blocks = (valid_count + threads - 1) // threads
        self._chk(self.cuda.cuLaunchKernel(self.fn_derive, blocks, 1, 1, threads, 1, 1, 0, None, params, None), "launch_derive")
        self._chk(self.cuda.cuCtxSynchronize(), "sync derive")

    def launch_bip39(self, batch_key: bytes, total_count: int, d_indices, d_keys):
        k0, k1, k2, k3 = (ctypes.c_uint64(x) for x in struct.unpack("<4Q", batch_key))
        a1 = ctypes.c_int(total_count)
        a2, a3 = ctypes.c_uint64(d_indices.value), ctypes.c_uint64(d_keys.value)
        params = (ctypes.c_void_p * 7)(
            ctypes.addressof(k0), ctypes.addressof(k1), ctypes.addressof(k2), ctypes.addressof(k3),
            ctypes.addressof(a1), ctypes.addressof(a2), ctypes.addressof(a3),
        )
        threads = 256
        blocks = (total_count + threads - 1) // threads
        self._chk(self.cuda.cuLaunchKernel(self.fn_bip39, blocks, 1, 1, threads, 1, 1, 0, None, params, None), "launch_bip39")
        self._chk(self.cuda.cuCtxSynchronize(), "sync bip39")


def load_cpu_checker():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    c_path = os.path.join(base_dir, "check_cpu.c")
    so_path = os.path.join(base_dir, "check_cpu.so")
    if not os.access(base_dir, os.W_OK):
        so_path = os.path.join(tempfile.gettempdir(), "ton_vanity_check_cpu.so")
    if not os.path.exists(so_path) or os.path.getmtime(c_path) > os.path.getmtime(so_path):
        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("C compiler (gcc or clang) not found")
        subprocess.check_call([cc, "-O3", "-shared", "-fPIC", "-pthread", c_path, "-lsodium", "-lcrypto", "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.check_batch_mt.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint16,
        ctypes.c_int, ctypes.POINTER(VanityHit), ctypes.c_int,
    ]
    lib.check_batch_mt.restype = ctypes.c_int
    return lib


_DUMMY_CLIENT = SimpleNamespace(network=-239)
_REF_PK = PrivateKey(b"\x01" * 32)
_REF_W5 = WalletV5R1.from_private_key(_DUMMY_CLIENT, _REF_PK)
_REF_W4 = WalletV4R2.from_private_key(_DUMMY_CLIENT, _REF_PK)
W5_CODE_HASH = _REF_W5.state_init.code.hash
W5_CODE_DEPTH = _REF_W5.state_init.code._depths[0]
W4_CODE_HASH = _REF_W4.state_init.code.hash
W4_CODE_DEPTH = _REF_W4.state_init.code._depths[0]


def verify_and_log(
    phrase_words: list[str], mode: str, ver_num: int, bounce: int, out_file: str, elapsed_s: float = 0.0
) -> bool:
    cls = WalletV5R1 if ver_num == 5 else WalletV4R2
    version_str = "W5" if ver_num == 5 else "v4r2"
    if mode == "bip39":
        if not multichain_mnemonic_is_valid(phrase_words) or ton_mnemonic_is_valid(phrase_words):
            return False
        wallet, _, _, _ = cls.from_mnemonic(_DUMMY_CLIENT, phrase_words, mnemonic_type=MnemonicType.MULTICHAIN)
    else:
        if not mnemonic_is_valid(phrase_words):
            return False
        wallet, _, _, _ = cls.from_mnemonic(_DUMMY_CLIENT, phrase_words)

    uq = wallet.address.to_str(is_bounceable=False)
    eq = wallet.address.to_str(is_bounceable=True)
    matched = eq if bounce else uq

    phrase = " ".join(phrase_words)
    time_line = f"TIME: {elapsed_s:.2f}s\n" if elapsed_s > 0 else ""
    msg = (
        f"\n{'='*64}\n"
        f"FOUND [{mode.upper()} | {version_str}] {matched}\n"
        f"UQ (non-bounceable): {uq}\n"
        f"EQ (bounceable):     {eq}\n"
        f"{len(phrase_words)} WORDS: {phrase}\n"
        f"{time_line}"
        f"{'='*64}\n"
    )
    print(msg, flush=True)
    with open(out_file, "a") as f:
        f.write(msg)
    return True


def run_self_test(runner: CudaRunner, cpu_lib):
    print("Running GPU vs CPU self-test (ton24 + bip39_12)...", flush=True)
    cnt = 64
    d_idx = runner.alloc(cnt * 12 * 2)
    d_keys = runner.alloc(cnt * 32)
    runner.launch_bip39(bytes.fromhex("00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"), cnt, d_idx, d_keys)
    h_idx = (ctypes.c_uint16 * (cnt * 12))()
    h_keys = (ctypes.c_uint8 * (cnt * 32))()
    runner.dtoh(h_idx, d_idx, cnt * 12 * 2)
    runner.dtoh(h_keys, d_keys, cnt * 32)
    keys_b = bytes(h_keys)
    for i in range(10):
        phrase = [words[h_idx[i * 12 + j]] for j in range(12)]
        assert multichain_mnemonic_is_valid(phrase), f"BIP39 checksum failed at {i}: {phrase}"
        _, cpu_priv = multichain_mnemonic_to_private_key(phrase)
        assert keys_b[i * 32 : (i + 1) * 32] == cpu_priv[:32], f"BIP39/SLIP-0010 key mismatch at {i}"

    w5_0 = WalletV5R1.from_mnemonic(
        _DUMMY_CLIENT, [words[h_idx[j]] for j in range(12)], mnemonic_type=MnemonicType.MULTICHAIN
    )[0].address.to_str(is_bounceable=False)
    suf = w5_0[-4:].lower().encode()
    hits = (VanityHit * 8)()
    w5h = (ctypes.c_uint8 * 32).from_buffer_copy(W5_CODE_HASH)
    w4h = (ctypes.c_uint8 * 32).from_buffer_copy(W4_CODE_HASH)
    nhits = cpu_lib.check_batch_mt(h_keys, cnt, suf, len(suf), 1 | 4, w5h, W5_CODE_DEPTH, w4h, W4_CODE_DEPTH, 4, hits, 8)
    assert nhits >= 1 and hits[0].idx == 0 and hits[0].ver == 5 and hits[0].bounce == 0, f"C checker failed: nhits={nhits}"

    cand_size = 48 + 64
    d_valid = runner.alloc(256 * cand_size)
    d_count = runner.alloc(4)
    d_seeds = runner.alloc(256 * 32)
    vcnt = runner.launch_find(bytes.fromhex("ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100"), 2048, 256, d_valid, d_count)
    runner.launch_derive(d_valid, vcnt, d_seeds)
    h_valid = (ctypes.c_uint8 * (vcnt * cand_size))()
    h_seeds = (ctypes.c_uint8 * (vcnt * 32))()
    runner.dtoh(h_valid, d_valid, vcnt * cand_size)
    runner.dtoh(h_seeds, d_seeds, vcnt * 32)
    for i in range(min(vcnt, 3)):
        idxs = struct.unpack_from("<24H", bytes(h_valid), i * cand_size)
        phrase = [words[j] for j in idxs]
        assert mnemonic_is_valid(phrase)
        _, cpu_priv = mnemonic_to_private_key(phrase)
        assert bytes(h_seeds)[i * 32 : (i + 1) * 32] == cpu_priv[:32]
    print("Self-test PASSED 100% (BIP39-12 + SLIP-0010 + TON24 + C checker + tonutils).", flush=True)


def validate_args(args):
    if not args.suffix or len(args.suffix) > 48:
        raise SystemExit("Error: --suffix length must be between 1 and 48 characters.")
    bad = [c for c in args.suffix if c not in BASE64URL_CHARS]
    if bad:
        raise SystemExit(f"Error: --suffix contains invalid base64url characters: {''.join(bad)}")
    if args.batch < 0:
        raise SystemExit("Error: --batch must be positive.")
    if args.threads <= 0:
        raise SystemExit("Error: --threads must be positive.")
    if args.sleep < 0:
        raise SystemExit("Error: --sleep must be >= 0.")
    if args.count < 0:
        raise SystemExit("Error: --count must be >= 0.")


def run_search(args):
    validate_args(args)
    cu_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ton_pbkdf2.cu")
    runner = CudaRunner(cu_path)
    try:
        cpu_lib = load_cpu_checker()
        if getattr(args, "test", False):
            run_self_test(runner, cpu_lib)
            return

        batch = args.batch if args.batch > 0 else (262144 if args.mode == "bip39" else 2097152)
        case_sensitive = getattr(args, "case_sensitive", False)
        suffix_str = args.suffix if case_sensitive else args.suffix.lower()
        target = suffix_str.encode("ascii")
        flags = (1 if args.version in ("w5", "both") else 0) | (2 if args.version in ("v4r2", "both") else 0)
        flags |= (4 if args.bounceable in ("uq", "both") else 0) | (8 if args.bounceable in ("eq", "both") else 0)
        if case_sensitive:
            flags |= 16

        w5h = (ctypes.c_uint8 * 32).from_buffer_copy(W5_CODE_HASH)
        w4h = (ctypes.c_uint8 * 32).from_buffer_copy(W4_CODE_HASH)
        max_hits = 64
        hits = (VanityHit * max_hits)()

        cs_label = "exact-case" if case_sensitive else "ignore-case"
        print(
            f"Searching '...{suffix_str}' ({cs_label}) | mode={args.mode} | version={args.version} | format={args.bounceable} | batch={batch:,}",
            flush=True,
        )

        if args.mode == "bip39":
            d_idx = runner.alloc(batch * 12 * 2)
            d_keys = runner.alloc(batch * 32)
            h_idx = (ctypes.c_uint16 * (batch * 12))()
            h_keys = (ctypes.c_uint8 * (batch * 32))()
        else:
            max_valid = max(8192, batch // 64)
            cand_size = 48 + 64
            d_valid = runner.alloc(max_valid * cand_size)
            d_count = runner.alloc(4)
            d_seeds = runner.alloc(max_valid * 32)
            h_valid = (ctypes.c_uint8 * (max_valid * cand_size))()
            h_seeds = (ctypes.c_uint8 * (max_valid * 32))()

        total_checked = 0
        found = 0
        t_start = time.time()

        while True:
            t0 = time.time()
            batch_key = secrets.token_bytes(32)

            if args.mode == "bip39":
                runner.launch_bip39(batch_key, batch, d_idx, d_keys)
                runner.dtoh(h_keys, d_keys, batch * 32)
                cnt = batch
                nhits = cpu_lib.check_batch_mt(
                    h_keys, cnt, target, len(target), flags,
                    w5h, W5_CODE_DEPTH, w4h, W4_CODE_DEPTH,
                    args.threads, hits, max_hits,
                )
                if nhits < 0:
                    raise RuntimeError(f"CPU checker error: {nhits}")
                if nhits > 0:
                    runner.dtoh(h_idx, d_idx, batch * 12 * 2)
                    for k in range(nhits):
                        h = hits[k]
                        phrase = [words[h_idx[h.idx * 12 + j]] for j in range(12)]
                        if verify_and_log(phrase, "bip39", h.ver, h.bounce, args.out, time.time() - t_start):
                            found += 1
                            if args.count > 0 and found >= args.count:
                                return
            else:
                cnt = runner.launch_find(batch_key, batch, max_valid, d_valid, d_count)
                runner.launch_derive(d_valid, cnt, d_seeds)
                runner.dtoh(h_seeds, d_seeds, cnt * 32)
                nhits = cpu_lib.check_batch_mt(
                    h_seeds, cnt, target, len(target), flags,
                    w5h, W5_CODE_DEPTH, w4h, W4_CODE_DEPTH,
                    args.threads, hits, max_hits,
                )
                if nhits < 0:
                    raise RuntimeError(f"CPU checker error: {nhits}")
                if nhits > 0:
                    runner.dtoh(h_valid, d_valid, cnt * cand_size)
                    valid_bytes = bytes(h_valid)
                    for k in range(nhits):
                        h = hits[k]
                        idxs = struct.unpack_from("<24H", valid_bytes, h.idx * cand_size)
                        if verify_and_log([words[j] for j in idxs], "ton24", h.ver, h.bounce, args.out, time.time() - t_start):
                            found += 1
                            if args.count > 0 and found >= args.count:
                                return

            total_checked += cnt
            dt = max(time.time() - t0, 1e-9)
            elapsed = time.time() - t_start
            print(
                f"[{elapsed:6.1f}s] batch={dt:.2f}s | {cnt/dt:,.0f} wallets/s | total={total_checked:,}",
                flush=True,
            )
            if args.sleep > 0:
                time.sleep(args.sleep)
    finally:
        runner.close()


def main():
    parser = argparse.ArgumentParser(description="TON GPU Vanity Wallet Generator (Tonkeeper 12-word BIP39 or 24-word)")
    parser.add_argument("--mode", choices=["bip39", "ton24"], default="bip39", help="bip39 (12 words, 100x faster) or ton24 (24 words)")
    parser.add_argument("--suffix", default="osint", help="Target address suffix")
    parser.add_argument("--case-sensitive", action="store_true", help="Match exact letter case")
    parser.add_argument("--version", choices=["w5", "v4r2", "both"], default="both", help="Wallet version")
    parser.add_argument("--bounceable", choices=["uq", "eq", "both"], default="both", help="Check UQ, EQ or both")
    parser.add_argument("--batch", type=int, default=0, help="Batch size (default: 262144 for bip39, 2097152 for ton24)")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8, help="CPU checker threads")
    parser.add_argument("--sleep", type=float, default=0.0, help="Cooldown sleep in seconds between batches")
    parser.add_argument("--count", type=int, default=1, help="Stop after finding N wallets (0 = infinite)")
    parser.add_argument("--out", default="found_wallets.txt", help="Output file")
    parser.add_argument("--test", action="store_true", help="Run GPU vs CPU self-test and exit")
    args = parser.parse_args()
    run_search(args)


if __name__ == "__main__":
    main()
