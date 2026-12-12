import argparse
import ctypes
import ctypes.util
import glob
import hashlib
import os
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from pytoniq_core.crypto.keys import mnemonic_is_valid, words
from ton_core import (
    MnemonicType,
    PrivateKey,
    multichain_mnemonic_is_valid,
    multichain_mnemonic_to_private_key,
    ton_mnemonic_is_valid,
)
from tonutils.contracts import WalletV4R2, WalletV5R1

BASE64URL_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
IS_WINDOWS = sys.platform == "win32"


class VanityHit(ctypes.Structure):
    _fields_ = [
        ("idx", ctypes.c_int),
        ("ver", ctypes.c_int),
        ("bounce", ctypes.c_int),
    ]


def _find_nvrtc() -> ctypes.CDLL:
    candidates: list[str] = []
    if IS_WINDOWS:
        patterns = [
            os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cuda_nvrtc", "bin", "nvrtc64_*.dll"),
            os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cuda_nvrtc", "lib", "nvrtc64_*.dll"),
        ]
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            patterns.append(os.path.join(cuda_path, "bin", "nvrtc64_*.dll"))
        for pat in patterns:
            candidates.extend(glob.glob(pat))
        if not candidates:
            try:
                import nvidia.cuda_nvrtc as nvrtc_pkg
                base = list(nvrtc_pkg.__path__)[0]
                candidates.extend(glob.glob(os.path.join(base, "bin", "nvrtc64_*.dll")))
            except ImportError:
                pass
        for path in sorted(candidates):
            dll_dir = os.path.dirname(path)
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(dll_dir)
            try:
                return ctypes.CDLL(path)
            except OSError:
                continue
        for name in ("nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc.dll"):
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        raise RuntimeError("nvrtc64_*.dll not found. Install nvidia-cuda-nvrtc-cu12 or CUDA Toolkit.")

    candidates.extend(
        glob.glob(os.path.join(sys.prefix, "lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*"))
    )
    if not candidates:
        try:
            import nvidia.cuda_nvrtc.lib as nvrtc_lib
            candidates.extend(glob.glob(os.path.join(list(nvrtc_lib.__path__)[0], "libnvrtc.so*")))
        except ImportError:
            pass
    if not candidates:
        sys_lib = ctypes.util.find_library("nvrtc")
        if sys_lib:
            candidates.append(sys_lib)
    for path in sorted(candidates):
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    for name in ("libnvrtc.so.12", "libnvrtc.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("libnvrtc.so not found. Install nvidia-cuda-nvrtc-cu12 or CUDA Toolkit.")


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

    arches = [arch]
    for fallback in ("compute_80", "compute_75", "compute_61", "compute_52"):
        if fallback not in arches:
            arches.append(fallback)

    last_err = ""
    for target_arch in arches:
        prog = ctypes.c_void_p()
        res = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"ton_pbkdf2.cu", 0, None, None)
        if res != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {res}")
        try:
            opts = [f"--gpu-architecture={target_arch}".encode(), b"--use_fast_math"]
            opts_arr = (ctypes.c_char_p * len(opts))(*opts)
            res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)
            if res != 0:
                log_size = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
                log_buf = ctypes.create_string_buffer(max(1, log_size.value))
                nvrtc.nvrtcGetProgramLog(prog, log_buf)
                last_err = log_buf.value.decode(errors="replace")
                continue

            ptx_size = ctypes.c_size_t()
            if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)) != 0:
                raise RuntimeError("nvrtcGetPTXSize failed")
            ptx_buf = ctypes.create_string_buffer(ptx_size.value)
            if nvrtc.nvrtcGetPTX(prog, ptx_buf) != 0:
                raise RuntimeError("nvrtcGetPTX failed")
            return ptx_buf.raw
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    raise RuntimeError(f"NVRTC compile error:\n{last_err}")


def _build_word_tables():
    words_arr = (ctypes.c_char * (2048 * 8))()
    lens_arr = (ctypes.c_uint8 * 2048)()
    for i, w in enumerate(words):
        wb = w.encode("ascii")
        lens_arr[i] = len(wb)
        ctypes.memmove(ctypes.addressof(words_arr) + i * 8, wb, len(wb))
    return words_arr, lens_arr


class CudaRunner:
    backend_name = "CUDA"

    def __init__(self, cu_path: str, device_idx: int = 0):
        lib_name = "nvcuda.dll" if IS_WINDOWS else "libcuda.so.1"
        self.cuda = ctypes.CDLL(lib_name)
        self._init_signatures()
        self.mod = None
        self.ctx = None
        self._allocs: list[ctypes.c_uint64] = []

        self._chk(self.cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._chk(self.cuda.cuDeviceGet(ctypes.byref(dev), max(0, device_idx)), "cuDeviceGet")
        name_buf = ctypes.create_string_buffer(128)
        self.device_name = "NVIDIA GPU"
        if self.cuda.cuDeviceGetName(name_buf, 128, dev) == 0:
            self.device_name = name_buf.value.decode(errors="replace")

        major, minor = ctypes.c_int(), ctypes.c_int()
        self._chk(self.cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev), "cuDeviceGetAttribute(major)")
        self._chk(self.cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev), "cuDeviceGetAttribute(minor)")
        arch = f"compute_{major.value}{minor.value}"

        ctx = ctypes.c_void_p()
        self._chk(self.cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
        self.ctx = ctx

        try:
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
        except Exception:
            self.close()
            raise

    def _init_signatures(self):
        c = self.cuda
        c.cuInit.argtypes = [ctypes.c_uint]
        c.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        c.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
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
        words_arr, lens_arr = _build_word_tables()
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


class OpenCLRunner:
    backend_name = "OpenCL"

    CL_DEVICE_TYPE_GPU = 1 << 2
    CL_DEVICE_TYPE_ALL = 0xFFFFFFFF
    CL_DEVICE_NAME = 0x102B
    CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
    CL_MEM_READ_WRITE = 1 << 0
    CL_MEM_READ_ONLY = 1 << 2
    CL_MEM_COPY_HOST_PTR = 1 << 5
    CL_PROGRAM_BUILD_LOG = 0x1183

    def __init__(self, cl_path: str, device_idx: int = -1):
        self.cl = self._load_opencl()
        self._init_signatures()
        self.ctx = None
        self.queue = None
        self.prog = None
        self.k_find = None
        self.k_derive = None
        self.k_bip39 = None
        self._mems: list[ctypes.c_void_p] = []

        dev = self._pick_device(device_idx)
        err = ctypes.c_int()
        try:
            self.ctx = self.cl.clCreateContext(None, 1, ctypes.byref(dev), None, None, ctypes.byref(err))
            self._chk(err.value, "clCreateContext")
            self.queue = self.cl.clCreateCommandQueue(self.ctx, dev, 0, ctypes.byref(err))
            self._chk(err.value, "clCreateCommandQueue")

            with open(cl_path, "rb") as f:
                src = f.read()
            src_ptr = ctypes.c_char_p(src)
            src_len = ctypes.c_size_t(len(src))
            self.prog = self.cl.clCreateProgramWithSource(self.ctx, 1, ctypes.byref(src_ptr), ctypes.byref(src_len), ctypes.byref(err))
            self._chk(err.value, "clCreateProgramWithSource")

            build_rc = self.cl.clBuildProgram(self.prog, 1, ctypes.byref(dev), b"", None, None)
            if build_rc != 0:
                log_sz = ctypes.c_size_t()
                self.cl.clGetProgramBuildInfo(self.prog, dev, self.CL_PROGRAM_BUILD_LOG, 0, None, ctypes.byref(log_sz))
                buf = ctypes.create_string_buffer(max(1, log_sz.value))
                self.cl.clGetProgramBuildInfo(self.prog, dev, self.CL_PROGRAM_BUILD_LOG, log_sz.value, buf, None)
                raise RuntimeError(f"OpenCL build error ({build_rc}):\n{buf.value.decode(errors='replace')}")

            self.k_find = self.cl.clCreateKernel(self.prog, b"find_valid_phrases", ctypes.byref(err))
            self._chk(err.value, "clCreateKernel(find_valid_phrases)")
            self.k_derive = self.cl.clCreateKernel(self.prog, b"derive_seeds", ctypes.byref(err))
            self._chk(err.value, "clCreateKernel(derive_seeds)")
            self.k_bip39 = self.cl.clCreateKernel(self.prog, b"bip39_12_derive", ctypes.byref(err))
            self._chk(err.value, "clCreateKernel(bip39_12_derive)")

            words_arr, lens_arr = _build_word_tables()
            self.d_words = self._alloc_ro(words_arr, 2048 * 8)
            self.d_lens = self._alloc_ro(lens_arr, 2048)
        except Exception:
            self.close()
            raise

    @staticmethod
    def _load_opencl() -> ctypes.CDLL:
        names = (
            ("OpenCL.dll",) if IS_WINDOWS
            else ("/System/Library/Frameworks/OpenCL.framework/OpenCL",) if sys.platform == "darwin"
            else ("libOpenCL.so.1", "libOpenCL.so")
        )
        for n in names:
            try:
                return ctypes.CDLL(n)
            except OSError:
                continue
        raise RuntimeError("OpenCL library not found (OpenCL.dll / libOpenCL.so.1).")

    def _init_signatures(self):
        c = self.cl
        c.clGetPlatformIDs.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint)]
        c.clGetDeviceIDs.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint)]
        c.clGetDeviceInfo.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        c.clCreateContext.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        c.clCreateContext.restype = ctypes.c_void_p
        c.clReleaseContext.argtypes = [ctypes.c_void_p]
        c.clCreateCommandQueue.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)]
        c.clCreateCommandQueue.restype = ctypes.c_void_p
        c.clReleaseCommandQueue.argtypes = [ctypes.c_void_p]
        c.clFinish.argtypes = [ctypes.c_void_p]
        c.clCreateProgramWithSource.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_int)]
        c.clCreateProgramWithSource.restype = ctypes.c_void_p
        c.clBuildProgram.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
        c.clGetProgramBuildInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        c.clReleaseProgram.argtypes = [ctypes.c_void_p]
        c.clCreateKernel.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        c.clCreateKernel.restype = ctypes.c_void_p
        c.clReleaseKernel.argtypes = [ctypes.c_void_p]
        c.clSetKernelArg.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
        c.clCreateBuffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        c.clCreateBuffer.restype = ctypes.c_void_p
        c.clReleaseMemObject.argtypes = [ctypes.c_void_p]
        c.clEnqueueWriteBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        c.clEnqueueReadBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        c.clEnqueueNDRangeKernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]

    def _chk(self, code: int, name: str):
        if code != 0:
            raise RuntimeError(f"OpenCL error {code} in {name}")

    def _pick_device(self, device_idx: int) -> ctypes.c_void_p:
        n_plat = ctypes.c_uint()
        rc = self.cl.clGetPlatformIDs(0, None, ctypes.byref(n_plat))
        if rc == -1001 or n_plat.value == 0:
            raise RuntimeError("No OpenCL platforms/ICD found (install GPU OpenCL driver / opencl-nvidia)")
        self._chk(rc, "clGetPlatformIDs")
        plats = (ctypes.c_void_p * n_plat.value)()
        self._chk(self.cl.clGetPlatformIDs(n_plat.value, plats, None), "clGetPlatformIDs")

        devices: list[tuple[int, str, ctypes.c_void_p]] = []
        for p in plats:
            for dtype in (self.CL_DEVICE_TYPE_GPU, self.CL_DEVICE_TYPE_ALL):
                n_dev = ctypes.c_uint()
                if self.cl.clGetDeviceIDs(p, dtype, 0, None, ctypes.byref(n_dev)) != 0 or n_dev.value == 0:
                    continue
                devs = (ctypes.c_void_p * n_dev.value)()
                if self.cl.clGetDeviceIDs(p, dtype, n_dev.value, devs, None) == 0:
                    for d in devs:
                        if any(existing[2].value == d for existing in devices):
                            continue
                        cu = ctypes.c_uint(1)
                        self.cl.clGetDeviceInfo(d, self.CL_DEVICE_MAX_COMPUTE_UNITS, ctypes.sizeof(cu), ctypes.byref(cu), None)
                        nbuf = ctypes.create_string_buffer(128)
                        self.cl.clGetDeviceInfo(d, self.CL_DEVICE_NAME, 128, nbuf, None)
                        devices.append((cu.value, nbuf.value.decode(errors="replace").strip(), ctypes.c_void_p(d)))
                if devices:
                    break

        if not devices:
            raise RuntimeError("No OpenCL GPU devices found")

        if 0 <= device_idx < len(devices):
            chosen = devices[device_idx]
        else:
            chosen = max(devices, key=lambda x: x[0])
        self.device_name = chosen[1]
        return chosen[2]

    def _alloc_ro(self, host_buf, size: int) -> ctypes.c_void_p:
        err = ctypes.c_int()
        mem = self.cl.clCreateBuffer(
            self.ctx, self.CL_MEM_READ_ONLY | self.CL_MEM_COPY_HOST_PTR, size, host_buf, ctypes.byref(err)
        )
        self._chk(err.value, "clCreateBuffer(RO)")
        self._mems.append(ctypes.c_void_p(mem))
        return ctypes.c_void_p(mem)

    def alloc(self, size: int) -> ctypes.c_void_p:
        err = ctypes.c_int()
        mem = self.cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, max(4, size), None, ctypes.byref(err))
        self._chk(err.value, "clCreateBuffer(RW)")
        m = ctypes.c_void_p(mem)
        self._mems.append(m)
        return m

    def dtoh(self, dst, src_dev: ctypes.c_void_p, size: int):
        if size > 0:
            self._chk(self.cl.clEnqueueReadBuffer(self.queue, src_dev, 1, 0, size, dst, 0, None, None), "clEnqueueReadBuffer")

    def close(self):
        for m in self._mems:
            if m.value:
                self.cl.clReleaseMemObject(m)
        self._mems.clear()
        for k in (self.k_find, self.k_derive, self.k_bip39):
            if k:
                self.cl.clReleaseKernel(k)
        self.k_find = self.k_derive = self.k_bip39 = None
        if self.prog:
            self.cl.clReleaseProgram(self.prog)
            self.prog = None
        if self.queue:
            self.cl.clReleaseCommandQueue(self.queue)
            self.queue = None
        if self.ctx:
            self.cl.clReleaseContext(self.ctx)
            self.ctx = None

    def _set_args(self, kernel, args: list):
        for i, val in enumerate(args):
            self._chk(self.cl.clSetKernelArg(kernel, i, ctypes.sizeof(val), ctypes.byref(val)), f"clSetKernelArg({i})")

    def _launch_1d(self, kernel, count: int, local_sz: int = 128):
        g = ((count + local_sz - 1) // local_sz) * local_sz
        g_sz = (ctypes.c_size_t * 1)(g)
        l_sz = (ctypes.c_size_t * 1)(local_sz)
        self._chk(self.cl.clEnqueueNDRangeKernel(self.queue, kernel, 1, None, g_sz, l_sz, 0, None, None), "clEnqueueNDRangeKernel")
        self._chk(self.cl.clFinish(self.queue), "clFinish")

    def launch_find(self, batch_key: bytes, total_phrases: int, max_valid: int, d_valid, d_count) -> int:
        zero = ctypes.c_int(0)
        self._chk(self.cl.clEnqueueWriteBuffer(self.queue, d_count, 1, 0, 4, ctypes.byref(zero), 0, None, None), "zero count")
        k0, k1, k2, k3 = (ctypes.c_uint64(x) for x in struct.unpack("<4Q", batch_key))
        self._set_args(self.k_find, [
            k0, k1, k2, k3,
            ctypes.c_int(total_phrases), ctypes.c_int(max_valid),
            d_valid, d_count, self.d_words, self.d_lens,
        ])
        self._launch_1d(self.k_find, total_phrases, 128)
        h_count = ctypes.c_int()
        self.dtoh(ctypes.byref(h_count), d_count, 4)
        return min(h_count.value, max_valid)

    def launch_derive(self, d_valid, valid_count: int, d_seeds):
        if valid_count == 0:
            return
        self._set_args(self.k_derive, [d_valid, ctypes.c_int(valid_count), d_seeds])
        self._launch_1d(self.k_derive, valid_count, 64)

    def launch_bip39(self, batch_key: bytes, total_count: int, d_indices, d_keys):
        k0, k1, k2, k3 = (ctypes.c_uint64(x) for x in struct.unpack("<4Q", batch_key))
        self._set_args(self.k_bip39, [
            k0, k1, k2, k3, ctypes.c_int(total_count), d_indices, d_keys, self.d_words, self.d_lens,
        ])
        self._launch_1d(self.k_bip39, total_count, 128)


class PythonCpuChecker:
    """Pure-Python fallback when no C compiler is available on Windows."""

    @staticmethod
    def _crc16_ccitt(data: bytes) -> int:
        crc = 0
        for byte in data:
            crc ^= byte << 8
            for _ in range(8):
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
        return crc

    @staticmethod
    def _b64url_36(raw: bytes) -> str:
        import base64
        return base64.urlsafe_b64encode(raw).decode("ascii")

    def check_batch_mt(
        self, seeds_buf, count: int, suffix: bytes, slen: int, flags: int,
        w5_hash_buf, w5_depth: int, w4_hash_buf, w4_depth: int,
        nthreads: int, out_hits, max_hits: int,
    ) -> int:
        if count == 0:
            return 0
        seeds = bytes(seeds_buf)[: count * 32]
        w5_hash = bytes(w5_hash_buf)[:32]
        w4_hash = bytes(w4_hash_buf)[:32]
        suf_str = suffix.decode("ascii")
        case_sensitive = bool(flags & 16)
        if not case_sensitive:
            suf_str = suf_str.lower()

        w5_prefix = bytes((0x00, 0x51, 0x80, 0x00, 0x00, 0x00, 0x3F, 0xFF, 0xFF, 0x88))
        w5_si_hdr = bytes((0x02, 0x01, 0x34, w5_depth >> 8, w5_depth & 0xFF, 0, 0)) + w5_hash
        w4_prefix = bytes((0x00, 0x51, 0x00, 0x00, 0x00, 0x00, 0x29, 0xA9, 0xA3, 0x17))
        w4_si_hdr = bytes((0x02, 0x01, 0x34, w4_depth >> 8, w4_depth & 0xFF, 0, 0)) + w4_hash

        hits: list[tuple[int, int, int]] = []

        def worker(rng: range):
            local_hits = []
            for idx in rng:
                pk = PrivateKey(seeds[idx * 32 : (idx + 1) * 32]).public_key.as_bytes
                if flags & 1:
                    b10 = bytes([0x80 | (pk[0] >> 1)]) + bytes(
                        ((pk[i - 1] & 1) << 7) | (pk[i] >> 1) for i in range(1, 32)
                    ) + bytes([((pk[31] & 1) << 7) | 0x20])
                    dhash = hashlib.sha256(w5_prefix + b10).digest()
                    acc = hashlib.sha256(w5_si_hdr + dhash).digest()
                    for b in (0, 1):
                        if (b == 0 and (flags & 4)) or (b == 1 and (flags & 8)):
                            raw = bytes((0x11 if b else 0x51, 0x00)) + acc
                            crc = self._crc16_ccitt(raw)
                            addr = self._b64url_36(raw + crc.to_bytes(2, "big"))
                            tail = addr[-slen:] if case_sensitive else addr[-slen:].lower()
                            if tail == suf_str:
                                local_hits.append((idx, 5, b))
                if flags & 2:
                    dhash = hashlib.sha256(w4_prefix + pk + b"\x40").digest()
                    acc = hashlib.sha256(w4_si_hdr + dhash).digest()
                    for b in (0, 1):
                        if (b == 0 and (flags & 4)) or (b == 1 and (flags & 8)):
                            raw = bytes((0x11 if b else 0x51, 0x00)) + acc
                            crc = self._crc16_ccitt(raw)
                            addr = self._b64url_36(raw + crc.to_bytes(2, "big"))
                            tail = addr[-slen:] if case_sensitive else addr[-slen:].lower()
                            if tail == suf_str:
                                local_hits.append((idx, 4, b))
            return local_hits

        workers = max(1, min(nthreads, count))
        chunk = (count + workers - 1) // workers
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(worker, [range(i, min(i + chunk, count)) for i in range(0, count, chunk)]):
                hits.extend(part)
                if len(hits) >= max_hits:
                    break

        n = min(len(hits), max_hits)
        for i in range(n):
            out_hits[i].idx, out_hits[i].ver, out_hits[i].bounce = hits[i]
        return n


def load_cpu_checker():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    c_path = os.path.join(base_dir, "check_cpu.c")
    ext = ".dll" if IS_WINDOWS else ".so"
    lib_path = os.path.join(base_dir, f"check_cpu{ext}")
    if not os.access(base_dir, os.W_OK):
        lib_path = os.path.join(tempfile.gettempdir(), f"ton_vanity_check_cpu{ext}")

    need_build = not os.path.exists(lib_path) or (
        os.path.exists(c_path) and os.path.getmtime(c_path) > os.path.getmtime(lib_path)
    )
    if need_build:
        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
        cl = shutil.which("cl") if IS_WINDOWS else None
        if cc:
            cmd = [cc, "-O3", "-shared"]
            if not IS_WINDOWS:
                cmd.extend(["-fPIC", "-pthread"])
            cmd.extend([c_path, "-o", lib_path])
            subprocess.check_call(cmd)
        elif cl:
            tmp_dir = tempfile.gettempdir()
            obj_path = os.path.join(tmp_dir, "ton_vanity_check_cpu.obj")
            subprocess.check_call(
                [cl, "/O2", "/LD", c_path, f"/Fo:{obj_path}", f"/Fe:{lib_path}"],
                cwd=tmp_dir,
            )
        elif not os.path.exists(lib_path):
            print("WARNING: C compiler not found; using slower pure-Python CPU checker.", flush=True)
            return PythonCpuChecker()

    lib = ctypes.CDLL(lib_path)
    lib.check_batch_mt.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint16,
        ctypes.c_int, ctypes.POINTER(VanityHit), ctypes.c_int,
    ]
    lib.check_batch_mt.restype = ctypes.c_int
    return lib


def create_gpu_runner(backend: str, device_idx: int):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cu_path = os.path.join(base_dir, "ton_pbkdf2.cu")
    cl_path = os.path.join(base_dir, "ton_pbkdf2.cl")

    if backend == "cuda":
        return CudaRunner(cu_path, device_idx=max(0, device_idx))
    if backend == "opencl":
        return OpenCLRunner(cl_path, device_idx=device_idx)

    # auto: try CUDA first (fastest on NVIDIA), fallback to OpenCL (AMD / Intel / NVIDIA without nvrtc)
    try:
        return CudaRunner(cu_path, device_idx=max(0, device_idx))
    except Exception as cuda_err:
        try:
            return OpenCLRunner(cl_path, device_idx=device_idx)
        except Exception as cl_err:
            raise RuntimeError(
                f"No supported GPU backend available.\nCUDA: {cuda_err}\nOpenCL: {cl_err}"
            )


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
    with open(out_file, "a", encoding="utf-8") as f:
        f.write(msg)
    return True


def run_self_test(runner, cpu_lib):
    print(f"Running {runner.backend_name} ({runner.device_name}) vs CPU self-test (ton24 + bip39_12)...", flush=True)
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
    d_valid = runner.alloc(1024 * cand_size)
    d_count = runner.alloc(4)
    d_seeds = runner.alloc(1024 * 32)
    vcnt = runner.launch_find(bytes(32), 65536, 1024, d_valid, d_count)
    assert vcnt > 50, f"Expected >50 valid ton24 candidates, got {vcnt}"
    runner.launch_derive(d_valid, min(vcnt, 8), d_seeds)
    h_valid = (ctypes.c_uint8 * (min(vcnt, 8) * cand_size))()
    h_seeds = (ctypes.c_uint8 * (min(vcnt, 8) * 32))()
    runner.dtoh(h_valid, d_valid, len(h_valid))
    runner.dtoh(h_seeds, d_seeds, len(h_seeds))
    from pytoniq_core.crypto.keys import mnemonic_to_private_key
    for i in range(min(vcnt, 8)):
        idxs = struct.unpack_from("<24H", bytes(h_valid), i * cand_size)
        phrase = [words[j] for j in idxs]
        assert mnemonic_is_valid(phrase), f"TON24 invalid phrase at {i}"
        _, cpu_priv = mnemonic_to_private_key(phrase)
        assert bytes(h_seeds[i * 32 : (i + 1) * 32]) == cpu_priv[:32], f"TON24 seed mismatch at {i}"
    print(f"Self-test PASSED 100% ({runner.backend_name} + BIP39-12 + SLIP-0010 + TON24 + checker + tonutils).", flush=True)


def run_search(args):
    if not args.test:
        bad = [c for c in args.suffix if c not in BASE64URL_CHARS]
        if bad:
            raise ValueError(f"Suffix contains invalid base64url chars: {bad}")
        if not args.suffix or len(args.suffix) > 48:
            raise ValueError("Suffix length must be 1..48")

    cpu_lib = load_cpu_checker()
    runner = create_gpu_runner(args.backend, args.device)

    try:
        if args.test:
            run_self_test(runner, cpu_lib)
            return

        flags = 0
        if args.version in ("w5", "both"):
            flags |= 1
        if args.version in ("v4r2", "both"):
            flags |= 2
        if args.bounceable in ("uq", "both"):
            flags |= 4
        if args.bounceable in ("eq", "both"):
            flags |= 8
        if args.case_sensitive:
            flags |= 16

        target = args.suffix.encode("ascii") if args.case_sensitive else args.suffix.lower().encode("ascii")
        w5h = (ctypes.c_uint8 * 32).from_buffer_copy(W5_CODE_HASH)
        w4h = (ctypes.c_uint8 * 32).from_buffer_copy(W4_CODE_HASH)

        batch = args.batch
        if batch <= 0:
            batch = 262144 if args.mode == "bip39" else 2097152

        max_hits = 64
        hits = (VanityHit * max_hits)()

        if args.mode == "bip39":
            d_idx = runner.alloc(batch * 12 * 2)
            d_keys = runner.alloc(batch * 32)
            h_idx = (ctypes.c_uint16 * (batch * 12))()
            h_keys = (ctypes.c_uint8 * (batch * 32))()
        else:
            cand_size = 48 + 64
            max_valid = max(4096, batch // 128)
            d_valid = runner.alloc(max_valid * cand_size)
            d_count = runner.alloc(4)
            d_seeds = runner.alloc(max_valid * 32)
            h_valid = (ctypes.c_uint8 * (max_valid * cand_size))()
            h_seeds = (ctypes.c_uint8 * (max_valid * 32))()

        print(
            f"Searching suffix='{args.suffix}' mode={args.mode} version={args.version} "
            f"bounce={args.bounceable} case={args.case_sensitive} backend={runner.backend_name} ({runner.device_name}) "
            f"batch={batch} threads={args.threads}",
            flush=True,
        )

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
    parser = argparse.ArgumentParser(description="TON GPU Vanity Wallet Generator (Linux/Windows, NVIDIA CUDA + OpenCL for AMD/Intel/NVIDIA)")
    parser.add_argument("--backend", choices=["auto", "cuda", "opencl"], default="auto", help="GPU backend (auto tries CUDA then OpenCL)")
    parser.add_argument("--device", type=int, default=-1, help="GPU device index (-1 = auto)")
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
