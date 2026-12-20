"""Stateless isolated inference subprocess with shared_memory zero-copy IPC and import sandboxing."""

from __future__ import annotations

import builtins
import importlib.abc
import importlib.util
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .anti_cheat import audit_weights
from .memory_arena import (
    cleanup_shm,
    load_batch_from_shm,
    load_weights_from_shm,
    pack_batch_to_shm,
    pack_weights_to_shm,
)
from .protocol import (
    MAX_PARAMS,
    MAX_WEIGHT_BYTES,
    CheatViolation,
    MemoryLimitExceeded,
    PackedByteBatch,
    ParameterLimitExceeded,
    TimeLimitExceeded,
)

FORBIDDEN_MODULES = frozenset(
    {
        "re",
        "json",
        "ast",
        "subprocess",
        "socket",
        "ctypes",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "sqlite3",
        "shutil",
        "pickle",
        "marshal",
    }
)


class _SandboxImportBlocker(importlib.abc.MetaPathFinder):
    """Block parsing/system/network imports during isolated inference."""

    def __init__(self, forbidden: frozenset[str]) -> None:
        self._forbidden = forbidden

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> None:
        root = fullname.split(".", 1)[0]
        if root in self._forbidden:
            raise ImportError(f"Module '{fullname}' is forbidden inside LeetArch inference sandbox")
        return None


def _install_inference_sandbox() -> tuple[_SandboxImportBlocker, dict[str, Any]]:
    """Install import hook and disable eval/exec/compile in builtins for inference."""
    blocker = _SandboxImportBlocker(FORBIDDEN_MODULES)
    sys.meta_path.insert(0, blocker)

    orig_builtins = {
        "eval": builtins.eval,
        "exec": builtins.exec,
        "compile": builtins.compile,
        "__import__": builtins.__import__,
    }

    orig_import = builtins.__import__

    def _blocked_builtin(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("Dynamic code execution (eval/exec/compile) is forbidden in inference sandbox")

    def _guarded_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        root = name.split(".", 1)[0]
        if level == 0 and root in FORBIDDEN_MODULES:
            raise ImportError(f"Module '{name}' is forbidden inside LeetArch inference sandbox")
        return orig_import(name, globals, locals, fromlist, level)

    builtins.eval = _blocked_builtin  # type: ignore[assignment]
    builtins.exec = _blocked_builtin  # type: ignore[assignment]
    builtins.compile = _blocked_builtin  # type: ignore[assignment]
    builtins.__import__ = _guarded_import  # type: ignore[assignment]
    return blocker, orig_builtins


def _restore_inference_sandbox(blocker: _SandboxImportBlocker, orig_builtins: dict[str, Any]) -> None:
    if blocker in sys.meta_path:
        sys.meta_path.remove(blocker)
    for k, fn in orig_builtins.items():
        setattr(builtins, k, fn)


def load_solution_class(solution_path: str | Path):
    """Dynamically load the `Solution` class from a Python file path."""
    path = Path(solution_path).resolve()
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    mod_name = f"leetarch_sol_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load solution module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "Solution"):
        raise AttributeError(f"Solution file {path} must define a `Solution` class")
    return module.Solution


def _infer_worker(
    solution_path: str,
    weight_meta: list[dict],
    prompt_meta: dict,
    max_new_bytes: int,
    max_rss_mb: int,
    result_queue: mp.Queue,
    use_sandbox: bool = True,
) -> None:
    """Fresh stateless subprocess: reconstruct Solution solely from shared_memory weights and run inference."""
    out_handles = []
    try:
        # Pin BLAS threads consistently with standardized 4-vCPU CI runner
        threads = os.environ.get("OMP_NUM_THREADS", "4")
        os.environ["OMP_NUM_THREADS"] = threads
        os.environ["OPENBLAS_NUM_THREADS"] = threads
        os.environ["MKL_NUM_THREADS"] = threads

        # Load solution class and numeric tensors BEFORE tightening builtins (so imports like numpy work)
        sol_cls = load_solution_class(solution_path)
        weights = load_weights_from_shm(weight_meta, copy=True)
        prompts = load_batch_from_shm(prompt_meta, copy=True)

        blocker = None
        orig_builtins = None
        if use_sandbox:
            blocker, orig_builtins = _install_inference_sandbox()

        t0 = time.process_time()
        try:
            sol = sol_cls()
            sol.load_weights(weights)
            preds = sol.predict_packed(prompts, max_new_bytes=max_new_bytes)
        finally:
            if use_sandbox and blocker is not None and orig_builtins is not None:
                _restore_inference_sandbox(blocker, orig_builtins)
        cpu_sec = time.process_time() - t0

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mb = rss_kb / 1024.0
        if max_rss_mb > 0 and rss_mb > max_rss_mb:
            result_queue.put({"ok": False, "status": "MLE", "error": f"RSS {rss_mb:.1f} MB > {max_rss_mb} MB"})
            return

        if not isinstance(preds, PackedByteBatch):
            result_queue.put(
                {
                    "ok": False,
                    "status": "RE",
                    "error": f"predict_packed must return PackedByteBatch, got {type(preds).__name__}",
                }
            )
            return
        if preds.batch_size != prompts.batch_size:
            result_queue.put(
                {
                    "ok": False,
                    "status": "RE",
                    "error": f"Batch size mismatch: expected {prompts.batch_size}, got {preds.batch_size}",
                }
            )
            return

        out_meta, out_handles = pack_batch_to_shm(preds)
        result_queue.put(
            {
                "ok": True,
                "out_meta": out_meta,
                "cpu_sec": cpu_sec,
                "rss_mb": rss_mb,
            }
        )
        # Keep shm alive until parent acknowledges via exit? Wait briefly or pass ownership:
        # On Linux, POSIX shm persists until unlink() is called by parent!
        # So we must NOT unlink here on success.
        for h in out_handles:
            h.close()
    except PermissionError as exc:
        cleanup_shm(out_handles)
        result_queue.put({"ok": False, "status": "CLE", "error": str(exc)})
    except ImportError as exc:
        cleanup_shm(out_handles)
        status = "CLE" if "forbidden inside LeetArch" in str(exc) else "RE"
        result_queue.put({"ok": False, "status": status, "error": str(exc)})
    except Exception as exc:
        cleanup_shm(out_handles)
        result_queue.put(
            {
                "ok": False,
                "status": "RE",
                "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}",
            }
        )


def run_isolated_inference(
    solution_path: str | Path,
    weights: dict[str, np.ndarray],
    prompts: PackedByteBatch,
    max_new_bytes: int,
    infer_cpu_limit: float = 20.0,
    max_rss_mb: int = 2048,
    max_params: int = MAX_PARAMS,
    max_weight_bytes: int = MAX_WEIGHT_BYTES,
    use_sandbox: bool = True,
) -> tuple[PackedByteBatch, dict[str, float]]:
    """
    Validate weights, serialize both weights and prompts into shared_memory,
    run inference in a brand-new stateless subprocess, and return (preds, stats).
    """
    total_params, total_bytes = audit_weights(weights, max_params=max_params, max_weight_bytes=max_weight_bytes)

    ctx = mp.get_context("spawn")
    w_meta, w_handles = pack_weights_to_shm(weights)
    p_meta, p_handles = pack_batch_to_shm(prompts)
    result_queue: mp.Queue = ctx.Queue()

    proc = ctx.Process(
        target=_infer_worker,
        args=(
            str(Path(solution_path).resolve()),
            w_meta,
            p_meta,
            int(max_new_bytes),
            int(max_rss_mb),
            result_queue,
            bool(use_sandbox),
        ),
    )

    out_meta = None
    try:
        wall_t0 = time.perf_counter()
        proc.start()
        proc.join(timeout=max(5.0, infer_cpu_limit * 2.5))
        wall_sec = time.perf_counter() - wall_t0

        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
            raise TimeLimitExceeded(f"Inference exceeded wall timeout ({wall_sec:.2f}s)")

        if result_queue.empty():
            raise RuntimeError(f"Inference subprocess exited with code {proc.exitcode} without returning a result")

        res = result_queue.get()
        if not res.get("ok", False):
            status = res.get("status", "RE")
            err = res.get("error", "Unknown error")
            if status == "CLE":
                raise CheatViolation(err)
            if status == "MLE":
                raise MemoryLimitExceeded(err)
            if status == "TLE":
                raise TimeLimitExceeded(err)
            if status == "PLE":
                raise ParameterLimitExceeded(err)
            raise RuntimeError(err)

        cpu_sec = float(res["cpu_sec"])
        if infer_cpu_limit > 0 and cpu_sec > infer_cpu_limit:
            raise TimeLimitExceeded(f"Inference CPU time {cpu_sec:.2f}s > {infer_cpu_limit:.2f}s")

        out_meta = res["out_meta"]
        preds = load_batch_from_shm(out_meta, copy=True)
        # Unlink output shared memory now that we copied it
        _unlink_batch_meta(out_meta)
        return preds, {
            "cpu_sec": cpu_sec,
            "wall_sec": wall_sec,
            "rss_mb": float(res["rss_mb"]),
            "params_used": float(total_params),
            "weight_bytes": float(total_bytes),
        }
    finally:
        cleanup_shm(w_handles)
        cleanup_shm(p_handles)
        if out_meta is not None:
            _unlink_batch_meta(out_meta)


def _unlink_batch_meta(meta: dict) -> None:
    from multiprocessing import shared_memory

    for key in ("data_shm", "off_shm"):
        name = meta.get(key)
        if not name:
            continue
        try:
            shm = shared_memory.SharedMemory(name=name)
            shm.close()
            shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass
