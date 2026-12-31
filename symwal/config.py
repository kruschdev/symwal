"""SymWAL Layer 0 workspace discovery, store directory validation, model profiles, and git helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".venv",
    "venv",
    "build",
    "dist",
    "node_modules",
}
_EXTRA_SKIP_DIRS = frozenset(
    {"vendor", "third_party", "site-packages", "coverage", "archive_scratch", "scratch", "benchmark", "benchmarks"}
)


def _is_excluded_subdir(parent: Path, dirname: str) -> bool:
    """Skip standard caches, hidden dirs, vendored packages, and nested third-party git clones."""
    if dirname in SKIP_DIRS or dirname in _EXTRA_SKIP_DIRS or dirname.startswith("."):
        return True
    try:
        return (parent / dirname / ".git").exists()
    except OSError:
        return True


def _adopt_store_file_owner(target_path: Path, store_dir: Path, *, is_dir: bool = False) -> None:
    """When Docker root creates SQLite files in a host-owned store, adopt store_dir's UID/GID so host compaction stays writable."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return
    try:
        st = store_dir.lstat()
    except OSError:
        return
    if stat.S_ISLNK(st.st_mode) or (st.st_uid == 0 and st.st_gid == 0):
        return
    candidates = [target_path] if is_dir else [target_path, Path(f"{target_path}-wal"), Path(f"{target_path}-shm")]
    mode = 0o700 if is_dir else 0o660
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    if is_dir:
        flags |= getattr(os, "O_DIRECTORY", 0)
    for p in candidates:
        with contextlib.suppress(OSError):
            fd = os.open(p, flags)
            try:
                fst = os.fstat(fd)
                if (is_dir and stat.S_ISDIR(fst.st_mode)) or (
                    not is_dir and stat.S_ISREG(fst.st_mode) and fst.st_nlink == 1
                ):
                    os.fchown(fd, st.st_uid, st.st_gid)
                    os.fchmod(fd, mode)
            finally:
                os.close(fd)


def _repo_has_package_dir(repo_root: Path) -> bool:
    non_pkg_top = {"tests", "test", "docs", "docs_src", "scripts", "examples", "benchmarks"}
    try:
        for child in repo_root.iterdir():
            if child.is_dir() and child.name not in SKIP_DIRS and not child.name.startswith("."):
                if (child / "__init__.py").is_file():
                    return True
                if child.name == "src" and any(p.is_dir() and (p / "__init__.py").is_file() for p in child.iterdir()):
                    return True
                if child.name not in non_pkg_top and any(
                    sub.is_dir() and any(f.is_file() and f.name.endswith(".py") for f in sub.iterdir())
                    for sub in child.iterdir()
                    if sub.name not in SKIP_DIRS and not sub.name.startswith(".")
                ):
                    return True
    except OSError:
        pass
    return False


def discover_repo_root() -> Path:
    frame = sys._getframe()
    while frame is not None:
        orig = frame.f_locals.get("_orig_cwd")
        if isinstance(orig, str) and os.path.isdir(orig):
            return Path(orig).resolve()
        frame = frame.f_back
    ws_env = os.environ.get("SWE_WORKSPACE")
    if ws_env and os.path.isdir(ws_env):
        return Path(ws_env).resolve()
    if os.path.isdir("/workspace"):
        return Path("/workspace").resolve()
    return Path.cwd().resolve()


def workspace_hash(repo_root: Path) -> str:
    return hashlib.sha256(os.fsencode(Path(repo_root).resolve())).hexdigest()[:12]


def _baseline_ref(repo_root: Path) -> str:
    """Match swegemma's exact `_swegemma_baseline` grading ref (`BUG-SW-14`), falling back to `HEAD`."""
    ok, _ = _run_git(["rev-parse", "--verify", "--quiet", "_swegemma_baseline"], repo_root, timeout=5.0)
    return "_swegemma_baseline" if ok else "HEAD"


def _run_git(args: list[str], cwd: Path, *, timeout: float = 5.0) -> tuple[bool, str]:
    """Run a bounded git subprocess safely without raising on missing binary or timeout."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return False, ""
    return proc.returncode == 0, proc.stdout


def _run_git_bytes(args: list[str], cwd: Path, *, timeout: float = 5.0) -> tuple[bool, bytes]:
    """Run a bounded git subprocess returning raw stdout bytes without raising on missing binary or timeout."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return False, b""
    return proc.returncode == 0, proc.stdout


DEFAULT_MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "gemma4:e2b": {
        "node": "local",
        "context_tokens": 16384,
        "role": "Fast Edge Triage & Compact Context Coder",
        "seed_guardrails": [
            (
                "surgical_hunk_bound",
                "edit_truncation",
                "Keep every edit_file hunk <= 18 lines with 4-6 verbatim context lines.",
            ),
            (
                "avoid_duplicate_plan_commands",
                "phase_budget",
                "Never emit the same tool call twice inside one plan; issue distinct read, symbol, or search calls per slot.",
            ),
        ],
    },
    "gemma4:e4b": {
        "node": "local",
        "context_tokens": 16384,
        "role": "Fast Edge Executor & Bugfix Coder",
        "seed_guardrails": [
            (
                "docstring_edit_hazard",
                "docstring_hazard",
                "Never include triple-quoted docstrings or Annotated[..., Doc(...)] blocks inside edit_file old_string; start edits on executable body lines below closing quotes.",
            ),
            (
                "surgical_hunk_bound",
                "edit_truncation",
                "Keep every edit_file hunk <= 18 lines with 4-6 verbatim context lines so 16k output/tool arguments never truncate.",
            ),
            (
                "test_immutability",
                "test_mutation",
                "Do not weaken or rewrite existing assertions under tests/ to force green runs; repair implementation source files instead.",
            ),
            (
                "unbounded_read_file_guard",
                "edit_truncation",
                "Never call read_file without explicit start_line and end_line (<= 60 lines) on files > 300 lines; use docstring-folded peek first, and switch to replace_span after 1 edit_file error.",
            ),
        ],
    },
    "qwen2.5-coder:7b": {
        "node": "local",
        "context_tokens": 16384,
        "role": "Compact Local Coder",
        "seed_guardrails": [
            (
                "sibling_self_consumer_check",
                "sibling_consumer",
                "Before changing a class helper or signature, inspect sibling methods consuming self.<symbol> and inbound_callers so return shapes stay consistent.",
            ),
            (
                "explicit_import_verify",
                "missing_import",
                "Verify every newly referenced symbol or typing construct is imported at the top of the module via symwal_audit before finishing.",
            ),
        ],
    },
    "qwen3-coder:30b": {
        "node": "local",
        "context_tokens": 32768,
        "role": "Heavy Local Coder & Code Auditor",
        "seed_guardrails": [
            (
                "certified_span_lock",
                "certified_span_clobber",
                "Certify verified spans via symwal_ticket(action='certify') during multi-file repairs so follow-up passes do not regress earlier hunks.",
            ),
            (
                "counterfactual_head_gate",
                "baseline_regression",
                "Treat any test that passed at HEAD/baseline and fails after edits as a blocker caused by the current diff.",
            ),
            (
                "avoid_repeat_phase_commands",
                "phase_budget",
                "Never re-propose identical symbol, dependency, grep, or manifest read calls already executed in earlier phases or Deduplicated Spans; target uninspected files or line spans.",
            ),
            (
                "phase1_dispatch_and_repro_integrity",
                "phase_budget",
                "Cap Phase-1 exploration to <= 4 calls (batching multi-pattern greps via pat1|pat2), and never delete a failing reproduction check without superseding the active ticket and repairing the implementation.",
            ),
        ],
    },
}

_MODEL_ALIASES: dict[str, str] = {
    "e2b": "gemma4:e2b",
    "gemma4-e2b": "gemma4:e2b",
    "gemma-4-e2b": "gemma4:e2b",
    "e4b": "gemma4:e4b",
    "gemma4": "gemma4:e4b",
    "gemma4-e4b": "gemma4:e4b",
    "gemma-4-e4b": "gemma4:e4b",
    "7b": "qwen2.5-coder:7b",
    "qwen7b": "qwen2.5-coder:7b",
    "qwen2.5-coder": "qwen2.5-coder:7b",
    "30b": "qwen3-coder:30b",
    "qwen30b": "qwen3-coder:30b",
    "qwen3-coder-30b": "qwen3-coder:30b",
}

_PLACEHOLDER_MODEL_TOKENS = {"", "<nil>", "nil", "null", "none", "undefined", "default"}
_PROFILES_FILE_CACHE: tuple[tuple[str, int, int] | None, dict[str, dict[str, Any]], dict[str, str]] = (
    None,
    DEFAULT_MODEL_PROFILES,
    _MODEL_ALIASES,
)


def get_active_model_profiles_and_aliases() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Return `DEFAULT_MODEL_PROFILES` and `_MODEL_ALIASES` merged with optional `$SYMWAL_PROFILES_FILE` JSON."""
    global _PROFILES_FILE_CACHE
    raw_env = (os.environ.get("SYMWAL_PROFILES_FILE") or "").strip()
    if not raw_env:
        return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES
    p = Path(raw_env).expanduser()
    try:
        st = p.lstat()
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size > 524_288:
            return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES
        sig = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES

    if _PROFILES_FILE_CACHE[0] == sig:
        return _PROFILES_FILE_CACHE[1], _PROFILES_FILE_CACHE[2]

    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES
    if not isinstance(payload, dict):
        return DEFAULT_MODEL_PROFILES, _MODEL_ALIASES

    merged_profiles: dict[str, dict[str, Any]] = {
        k: {**v, "seed_guardrails": list(v.get("seed_guardrails", ()))}
        for k, v in DEFAULT_MODEL_PROFILES.items()
    }
    raw_models = payload.get("models")
    if isinstance(raw_models, dict):
        for mod_id, spec in raw_models.items():
            key = str(mod_id or "").strip()
            if not key or not isinstance(spec, dict):
                continue
            base = merged_profiles.get(key, {})
            existing_seeds: list[tuple[str, str, str]] = list(base.get("seed_guardrails", ()))
            seen_pks = {pk for pk, _, _ in existing_seeds}
            raw_seeds = spec.get("seed_guardrails")
            if isinstance(raw_seeds, list):
                for item in raw_seeds:
                    if isinstance(item, (list, tuple)) and len(item) == 3:
                        pk, cat, rule = str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip()
                        if pk and rule:
                            if pk in seen_pks:
                                existing_seeds = [
                                    (pk, cat or "custom", rule) if epk == pk else (epk, ecat, erule)
                                    for epk, ecat, erule in existing_seeds
                                ]
                            else:
                                existing_seeds.append((pk, cat or "custom", rule))
                                seen_pks.add(pk)
            ctx_tok = spec.get("context_tokens", base.get("context_tokens", 16384))
            ctx_int = (
                int(ctx_tok)
                if isinstance(ctx_tok, int) and not isinstance(ctx_tok, bool) and ctx_tok > 0
                else 16384
            )
            merged_profiles[key] = {
                "node": str(spec.get("node") or base.get("node") or "local"),
                "context_tokens": ctx_int,
                "role": str(spec.get("role") or base.get("role") or "Custom Local Coder"),
                "seed_guardrails": existing_seeds,
            }

    merged_aliases = dict(_MODEL_ALIASES)
    raw_aliases = payload.get("aliases")
    if isinstance(raw_aliases, dict):
        for al, target in raw_aliases.items():
            al_k = str(al or "").strip().lower()
            tgt_v = str(target or "").strip()
            if al_k and tgt_v:
                merged_aliases[al_k] = tgt_v

    _PROFILES_FILE_CACHE = (sig, merged_profiles, merged_aliases)
    return merged_profiles, merged_aliases


def normalize_model_id(model_id: str | None = None) -> str:
    profiles, aliases = get_active_model_profiles_and_aliases()
    cleaned = (model_id or "").strip()
    if cleaned.lower() in _PLACEHOLDER_MODEL_TOKENS:
        cleaned = ""
    raw = (cleaned or os.environ.get("SYMWAL_DEFAULT_MODEL") or "gemma4:e4b").strip()
    if not raw or raw.lower() in _PLACEHOLDER_MODEL_TOKENS:
        return "gemma4:e4b"
    low = raw.lower()
    if low in aliases:
        return aliases[low]
    if raw in profiles:
        return raw
    ci_matches = [k for k in profiles if k.lower() == low]
    if len(ci_matches) > 1:
        raise ValueError(
            f"Ambiguous case-insensitive model ID {raw!r}; matches multiple configured profiles: {', '.join(sorted(ci_matches))}"
        )
    if len(ci_matches) == 1:
        return ci_matches[0]
    return raw


def _base_profile_slug(model_key: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_key.replace(":", "_").replace("/", "_")).strip("._-")
    return slug[:80] or "default_model"


def sanitize_model_slug(model_id: str) -> str:
    profiles, _ = get_active_model_profiles_and_aliases()
    canonical = normalize_model_id(model_id)
    if canonical in profiles:
        base_slug = _base_profile_slug(canonical)
        low_base = base_slug.lower()
        collides = sum(1 for k in profiles if _base_profile_slug(k).lower() == low_base) > 1
        if collides:
            suffix = hashlib.blake2b(canonical.encode("utf-8"), digest_size=4).hexdigest()
            return f"{base_slug[:64]}_{suffix}"
        return base_slug
    low_slug = (
        re.sub(r"[^a-z0-9._-]+", "_", canonical.lower().replace(":", "_").replace("/", "_")).strip("._-") or "model"
    )
    suffix = hashlib.blake2b(canonical.encode("utf-8"), digest_size=4).hexdigest()
    return f"{low_slug[:64]}_{suffix}"


_FORBIDDEN_STORE_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/private/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/boot",
    "/proc",
    "/sys",
    "/root",
    "/run",
    "/var/run",
    "/private/var/run",
)


def _validate_store_dir_override(raw_dir: str | Path, source_label: str) -> Path:
    """Validate explicit/env store-dir overrides for path safety and writability (`SEC-01`)."""
    raw_str = str(raw_dir).strip()
    if not raw_str or "\x00" in raw_str:
        raise ValueError(f"Invalid {source_label}: path must be a non-empty string without null bytes")
    expanded = Path(raw_str).expanduser()
    if expanded.is_symlink():
        raise ValueError(f"Invalid {source_label} '{expanded}': refusing symlink store directory")
    unresolved_posix = Path(os.path.abspath(str(expanded))).as_posix()
    target = expanded.resolve()
    posix_target = target.as_posix()
    for candidate_posix in (unresolved_posix, posix_target):
        if candidate_posix == "/" or len(Path(candidate_posix).parts) <= 1:
            raise ValueError(f"Invalid {source_label} '{candidate_posix}': refusing filesystem root")
        if candidate_posix == "/dev" or (
            candidate_posix.startswith("/dev/") and not candidate_posix.startswith("/dev/shm/")
        ):
            raise ValueError(f"Invalid {source_label} '{candidate_posix}': refusing device path outside /dev/shm")
        for bad_prefix in _FORBIDDEN_STORE_PREFIXES:
            if candidate_posix == bad_prefix or candidate_posix.startswith(bad_prefix + "/"):
                raise ValueError(
                    f"Invalid {source_label} '{candidate_posix}': protected system directory '{bad_prefix}' is forbidden"
                )
    if target.exists() and not target.is_dir():
        raise ValueError(f"Invalid {source_label} '{posix_target}': target exists and is not a directory")
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not os.access(probe, os.W_OK | os.X_OK):
        raise ValueError(
            f"Invalid {source_label} '{posix_target}': nearest existing directory '{probe}' is not writable"
        )
    return target


def resolve_store_dir(explicit_dir: str | Path | None = None) -> Path:
    """Resolve persistent storage directory (`explicit_dir` -> `$SYMWAL_STORE_DIR` -> `$XDG_DATA_HOME/symwal` -> `~/.local/share/symwal`)."""
    if explicit_dir is not None and str(explicit_dir).strip() != "":
        target = _validate_store_dir_override(explicit_dir, "explicit_dir")
    elif os.environ.get("SYMWAL_STORE_DIR", "").strip():
        target = _validate_store_dir_override(os.environ["SYMWAL_STORE_DIR"], "SYMWAL_STORE_DIR")
    elif os.environ.get("XDG_DATA_HOME", "").strip():
        target = _validate_store_dir_override(Path(os.environ["XDG_DATA_HOME"]) / "symwal", "XDG_DATA_HOME")
    else:
        target = Path.home() / ".local" / "share" / "symwal"

    if target.is_symlink():
        raise ValueError(f"Invalid store_dir '{target}': refusing symlink directory")
    target.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(target, 0o700)
    for sub in ("models", "repos"):
        sd = target / sub
        if sd.is_symlink():
            raise ValueError(f"Invalid store_dir subdirectory '{sd}': refusing symlink directory")
        sd.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(sd, 0o700)
        _adopt_store_file_owner(sd, target, is_dir=True)
    return target
