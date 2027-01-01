from __future__ import annotations

import ast
import contextlib
import importlib.util
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from symwal.config import SCRATCH_NAME_RE
except ImportError:  # pragma: no cover
    from symwal.text import SCRATCH_NAME_RE  # type: ignore[no-redef]

try:
    from symwal.config import _repo_has_package_dir
except ImportError:  # pragma: no cover
    try:
        from symwal.graph.spans import _repo_has_package_dir  # type: ignore[no-redef]
    except ImportError:
        try:
            from symwal.text import _repo_has_package_dir  # type: ignore[no-redef]
        except ImportError:
            from symwal.db import _repo_has_package_dir  # type: ignore[no-redef]

_EXT_MOD_SPEC_CACHE: dict[str, bool] = {}


def _test_file_has_missing_external_deps(
    repo_root: Path, rel_test: str, _seen: set[str] | None = None
) -> bool:
    """Return True iff top-level unconditional imports in `rel_test` (or 1-hop `tests/` helpers like `from .utils import ...`) require an uninstalled third-party package (`BUG-SW-133`, `BUG-SW-160a`)."""
    norm_rel = rel_test.strip().lstrip("/")
    if _seen is None:
        _seen = set()
    if norm_rel in _seen or len(_seen) >= 4:
        return False
    _seen.add(norm_rel)

    p = (repo_root / norm_rel).resolve()
    try:
        p.relative_to(repo_root.resolve())
    except ValueError:
        return False
    if not p.is_file():
        return False
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=norm_rel)
    except Exception:
        return False

    local_test_helpers: list[str] = []
    for node in tree.body:
        mod_roots: list[str] = []
        if isinstance(node, ast.Import):
            for al in node.names:
                full_nm = al.name.strip()
                root_nm = full_nm.split(".", 1)[0]
                if root_nm:
                    mod_roots.append(root_nm)
                if root_nm in {"tests", "test"} and "." in full_nm:
                    cand_h = repo_root / (full_nm.replace(".", "/") + ".py")
                    if cand_h.is_file():
                        local_test_helpers.append(cand_h.relative_to(repo_root).as_posix())
        elif isinstance(node, ast.ImportFrom):
            if node.level >= 1:
                base_dir = p.parent
                for _ in range(node.level - 1):
                    base_dir = base_dir.parent
                if node.module:
                    rel_mod_p = base_dir / Path(*node.module.split("."))
                    for cand_h in (rel_mod_p.with_suffix(".py"), rel_mod_p / "__init__.py"):
                        try:
                            h_rel = cand_h.resolve().relative_to(repo_root.resolve()).as_posix()
                        except ValueError:
                            continue
                        if cand_h.is_file() and (h_rel.startswith(("tests/", "test/")) or "/tests/" in h_rel):
                            local_test_helpers.append(h_rel)
                for al in node.names:
                    if al.name and al.name != "*":
                        sub_base = (base_dir / Path(*node.module.split("."))) if node.module else base_dir
                        cand_sub = sub_base / f"{al.name}.py"
                        try:
                            hs_rel = cand_sub.resolve().relative_to(repo_root.resolve()).as_posix()
                        except ValueError:
                            continue
                        if cand_sub.is_file() and (hs_rel.startswith(("tests/", "test/")) or "/tests/" in hs_rel):
                            local_test_helpers.append(hs_rel)
                continue
            if node.module:
                root_nm = node.module.split(".", 1)[0]
                if root_nm:
                    mod_roots.append(root_nm)
                if root_nm in {"tests", "test"}:
                    cand_m = repo_root / (node.module.replace(".", "/") + ".py")
                    if cand_m.is_file():
                        local_test_helpers.append(cand_m.relative_to(repo_root).as_posix())
                    for al in node.names:
                        cand_s = repo_root / node.module.replace(".", "/") / f"{al.name}.py"
                        if cand_s.is_file():
                            local_test_helpers.append(cand_s.relative_to(repo_root).as_posix())
        for pkg in mod_roots:
            sib_helper = p.parent / f"{pkg}.py"
            tests_helper = repo_root / "tests" / f"{pkg}.py"
            if sib_helper.is_file():
                with contextlib.suppress(ValueError):
                    local_test_helpers.append(sib_helper.resolve().relative_to(repo_root.resolve()).as_posix())
                continue
            if tests_helper.is_file():
                local_test_helpers.append(f"tests/{pkg}.py")
                continue
            if (
                pkg in sys.builtin_module_names
                or (repo_root / pkg).exists()
                or (repo_root / f"{pkg}.py").exists()
                or (repo_root / "src" / pkg).exists()
                or (repo_root / "src" / f"{pkg}.py").exists()
                or (repo_root / "lib" / pkg).exists()
                or (repo_root / "lib" / f"{pkg}.py").exists()
                or (repo_root / "docs_src" / pkg).exists()
                or (repo_root / "docs_src" / f"{pkg}.py").exists()
                or (repo_root / "tests" / pkg).exists()
            ):
                continue
            present = _EXT_MOD_SPEC_CACHE.get(pkg)
            if present is not True:
                try:
                    present = importlib.util.find_spec(pkg) is not None
                except (ImportError, ValueError):
                    present = False
                if present:
                    _EXT_MOD_SPEC_CACHE[pkg] = True
            if not present:
                return True

    for h_rel in dict.fromkeys(local_test_helpers):
        if _test_file_has_missing_external_deps(repo_root, h_rel, _seen):
            return True
    return False


def _is_scratch_untracked_path(rel: str, has_pkg_dir: bool = False) -> bool:
    """Only auto-clean scratch/temp artifacts, untracked tests, or loose root `.py` scripts in package repos (`BUG-SW-02`, `BUG-SW-12`, `BUG-SW-109`)."""
    fname = Path(rel).name
    if rel.startswith(("tests/", "test/")) or "/tests/" in rel or "/test/" in rel:
        return True
    if "__pycache__" in Path(rel).parts:
        return True
    if has_pkg_dir and "/" not in rel and rel.endswith(".py") and fname not in {"setup.py", "conftest.py"}:
        return True
    return bool(SCRATCH_NAME_RE.match(fname))


def sweep_scratch_files(repo_root: Path) -> list[str]:
    """Proactively unlink untracked scratch scripts (`BUG-SW-16`) so timeouts never leave `reproducer.py` in `/workspace`."""
    cleaned: list[str] = []
    if not (repo_root / ".git").exists():
        return cleaned
    try:
        if (
            subprocess.run(
                ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
                cwd=repo_root,
                capture_output=True,
                timeout=15,
            ).returncode
            != 0
        ):
            return cleaned
        resolved_root = repo_root.resolve()
        has_pkg_dir = _repo_has_package_dir(resolved_root)
        st = subprocess.run(
            ["git", "status", "--porcelain", "-z", "-uall"],
            cwd=resolved_root,
            capture_output=True,
            timeout=15,
        )
    except (subprocess.TimeoutExpired, OSError):
        return cleaned
    if st.returncode != 0:
        return cleaned
    raw_entries = st.stdout.split(b"\x00")
    idx = 0
    while idx < len(raw_entries):
        raw_entry = raw_entries[idx]
        idx += 1
        if len(raw_entry) < 4:
            continue
        code = raw_entry[:2]
        if code[:1] in (b"R", b"C") and idx < len(raw_entries):
            idx += 1
        if code != b"??":
            continue
        rel = os.fsdecode(raw_entry[3:])
        if not _is_scratch_untracked_path(rel, has_pkg_dir=has_pkg_dir):
            continue
        raw_p = resolved_root / rel
        try:
            parent_res = raw_p.parent.resolve()
            if not parent_res.is_relative_to(resolved_root):
                continue
            if raw_p.is_symlink():
                raw_p.unlink()
                cleaned.append(rel)
            else:
                p = raw_p.resolve()
                if not p.is_relative_to(resolved_root):
                    continue
                if p.is_file():
                    p.unlink()
                    cleaned.append(rel)
                    if (
                        parent_res != resolved_root
                        and parent_res.name.startswith(".adk_exec_")
                        and parent_res.is_relative_to(resolved_root)
                    ):
                        with contextlib.suppress(OSError):
                            parent_res.rmdir()
                elif p.is_dir() and p != resolved_root and p.name.startswith(".adk_exec_"):
                    shutil.rmtree(p)
                    cleaned.append(rel)
        except (ValueError, OSError):
            pass
    return cleaned


def _find_unedited_sibling_variants(repo_root: Path, modified_py: list[str]) -> list[str]:
    """Detect unedited Python-version tutorial/compat sibling files like `tutorial004_py310.py` (`ARCH-SW-20`)."""
    mod_set = set(modified_py)
    siblings: list[str] = []
    for rel in modified_py:
        p = repo_root / rel
        stem = re.sub(r"(_an)?(_py3\d+)?$", "", p.stem)
        if len(stem) < 5 or not p.parent.is_dir():
            continue
        for cand in sorted(p.parent.glob(f"{stem}*.py")):
            c_rel = cand.relative_to(repo_root).as_posix()
            if c_rel not in mod_set and c_rel not in siblings:
                siblings.append(c_rel)
    return siblings[:10]


def _map_test_paths_to_source_hints(repo_root: Path, paths: list[str]) -> list[str]:
    """Map reverted `tests/test_tutorial/test_<topic>/test_<stem>.py` -> `docs_src/<topic>/<stem>*.py` (`BUG-SW-74`)."""
    hints: list[str] = []
    for rel in paths:
        m = re.match(r"tests/test_tutorial/test_([A-Za-z0-9_]+)/test_([A-Za-z0-9_]+)\.py$", rel)
        if m:
            topic, stem = m.group(1), re.sub(r"(_an)?(_py3\d+)?$", "", m.group(2))
            d_dir = repo_root / "docs_src" / topic
            if d_dir.is_dir():
                for cand in sorted(d_dir.glob(f"{stem}*.py"))[:6]:
                    c_rel = cand.relative_to(repo_root).as_posix()
                    if c_rel not in hints:
                        hints.append(c_rel)
    return hints


_COUPLED_STOP = {
    "self", "cls", "none", "true", "false", "return", "def", "class", "async", "await",
    "import", "from", "else", "elif", "with", "pass", "break", "continue", "assert",
    "isinstance", "getattr", "setattr", "hasattr", "bool", "dict", "list", "tuple",
    "type", "typing", "optional", "union", "annotated", "any", "test", "tests",
    "in", "on", "to", "of", "by", "or", "is", "as", "at", "no", "if", "do", "an",
    "be", "it", "so", "up", "py", "fn", "ok", "id", "not", "for", "and", "the",
    "get", "set", "use", "add", "new", "all", "one", "str", "int", "err", "msg",
    "val", "obj", "arg", "res", "out", "sub", "old", "max", "min",
}


def _tok_set_for_test_coupling(s: str) -> set[str]:
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()
    words = {w for w in re.findall(r"[a-z][a-z0-9]{1,}", parts)} - _COUPLED_STOP
    out = set(words)
    for w in words:
        if w.startswith("unwrap"):
            out.update({"wrap", "wrapped"})
        if w.endswith("ies") and len(w) >= 6:
            out.add(w[:-3] + "y")
        elif w.endswith("s") and not w.endswith("ss") and len(w) >= 5:
            out.add(w[:-1])
    return out - _COUPLED_STOP


def _discover_coupled_regression_tests(
    repo_root: Path,
    modified_py: list[str],
    raw_full_diff: str,
    max_files: int = 5,
) -> list[str]:
    """Rank up to `max_files` fast existing unit test files across `tests/`, `testing/`, and in-package `<pkg>/tests/` layouts (`ARCH-SW-82`, `BUG-SW-163`)."""
    if not modified_py:
        return []

    resolved_root = repo_root.resolve()

    def _is_contained_test_file(cand: Path) -> bool:
        try:
            res = cand.resolve()
            return res.is_relative_to(resolved_root) and res.is_file()
        except OSError:
            return False

    has_django_runner = (repo_root / "tests" / "runtests.py").is_file()
    search_roots: list[Path] = []
    for root_cand in (repo_root / "tests", repo_root / "testing"):
        try:
            if root_cand.is_dir() and root_cand.resolve().is_relative_to(resolved_root) and root_cand not in search_roots:
                search_roots.append(root_cand)
        except OSError:
            continue

    selected: list[str] = []
    for m_rel in modified_py:
        m_path = Path(m_rel)
        stem = m_path.stem
        clean_stem = stem.lstrip("_")
        # Collect adjacent in-package `tests/` directories (`sympy/*/tests`, `sklearn/*/tests`, `lib/matplotlib/tests`, `xarray/tests`)
        cur_p = (repo_root / m_rel).parent
        for _up in range(3):
            if cur_p == repo_root or not cur_p.is_relative_to(repo_root):
                break
            adj_t = cur_p / "tests"
            try:
                if adj_t.is_dir() and adj_t.resolve().is_relative_to(resolved_root) and adj_t not in search_roots:
                    search_roots.append(adj_t)
            except OSError:
                pass
            cur_p = cur_p.parent

        if stem and stem != "__init__":
            direct_cands: list[str] = []
            for st_v in dict.fromkeys((stem, clean_stem)):
                if not st_v:
                    continue
                direct_cands.extend([f"tests/test_{st_v}.py", f"testing/test_{st_v}.py"])
                mp_dir = m_path.parent
                for _up2 in range(3):
                    if str(mp_dir) in ("", "."):
                        break
                    direct_cands.append((mp_dir / "tests" / f"test_{st_v}.py").as_posix())
                    mp_dir = mp_dir.parent
            if has_django_runner:
                for dj_lbl in dict.fromkeys((clean_stem, m_path.parent.name)):
                    if dj_lbl and dj_lbl not in {"django", "db", "contrib", "core"}:
                        direct_cands.append(f"tests/{dj_lbl}/tests.py")
            for direct_tf in direct_cands:
                if (
                    _is_contained_test_file(repo_root / direct_tf)
                    and not _test_file_has_missing_external_deps(repo_root, direct_tf)
                    and direct_tf not in selected
                ):
                    selected.append(direct_tf)
                    if len(selected) >= max_files:
                        return selected

    if not search_roots:
        return selected

    diff_toks = _tok_set_for_test_coupling(
        "\n".join(
            ln
            for ln in raw_full_diff.splitlines()
            if ln.startswith(("+", "-", "@@")) and not ln.startswith(("+++", "---"))
        )
    )
    ctx_toks = set(diff_toks)
    hunk_lines = [int(x) for x in re.findall(r"^@@ -\d+(?:,\d+)? \+(\d+)", raw_full_diff, flags=re.M)]
    for mf in modified_py:
        ctx_toks |= _tok_set_for_test_coupling(mf)
        mp = repo_root / mf
        if mp.is_file() and hunk_lines:
            try:
                lines = mp.read_text(encoding="utf-8", errors="replace").splitlines()
                for hl in hunk_lines[:8]:
                    ctx_toks |= _tok_set_for_test_coupling(
                        "\n".join(lines[max(0, hl - 14) : min(len(lines), hl + 14)])
                    )
            except OSError:
                pass

    if not ctx_toks:
        return selected

    has_docs_edit = any(x.startswith("docs_src/") for x in modified_py)
    test_candidates: list[tuple[str, set[str]]] = []
    df: Counter[str] = Counter()
    seen_t_rels: set[str] = set()
    scanned_cnt = 0
    for s_root in search_roots:
        for p in s_root.rglob("test_*.py"):
            if scanned_cnt >= 600:
                break
            if not _is_contained_test_file(p):
                continue
            try:
                if p.stat().st_size > 60000:
                    continue
            except OSError:
                continue
            scanned_cnt += 1
            rel_nm = p.relative_to(repo_root).as_posix()
            if rel_nm in seen_t_rels:
                continue
            seen_t_rels.add(rel_nm)
            if "test_tutorial/" in rel_nm and not has_docs_edit:
                continue
            if _test_file_has_missing_external_deps(repo_root, rel_nm):
                continue
            ft = _tok_set_for_test_coupling(p.stem)
            if ft:
                test_candidates.append((rel_nm, ft))
                for t in ft:
                    df[t] += 1

    n_docs = max(len(test_candidates), 1)
    max_idf = max(math.log((n_docs + 2.0) / 2.0), 0.4)
    scored: list[tuple[int, int, float, str]] = []
    for rel_nm, ft in test_candidates:
        if rel_nm in selected:
            continue
        hit = ft & ctx_toks
        if not hit:
            continue
        direct_hit = ft & diff_toks
        idf_sum = sum(
            max(0.25, math.log((n_docs + 2.0) / (df[t] + 1.0)) / max_idf) * (2.2 if t in direct_hit else 1.0)
            for t in hit
        )
        cov = len(hit) / len(ft)
        score = idf_sum * (0.3 + cov)
        if (cov >= 0.5 and score >= 1.5) or score >= 2.3:
            full_direct = 1 if (cov >= 0.99 and len(direct_hit) >= 1) else 0
            any_direct = 1 if len(direct_hit) >= 1 else 0
            scored.append((full_direct, any_direct, score, rel_nm))

    scored.sort(reverse=True)
    for _, _, _, rel_nm in scored:
        if rel_nm not in selected:
            selected.append(rel_nm)
            if len(selected) >= max_files:
                break
    return selected


def _find_same_file_twin_unedited_lines(
    repo_root: Path, modified_py: list[str], base_ref: str
) -> list[str]:
    """Detect twin functions in the same modified `.py` file that share an exact replaced line OR an unguarded anchor line immediately following an inserted block (`BUG-SW-110`)."""
    warnings: list[str] = []
    if not modified_py:
        return warnings
    skip_prefixes = ("#", '"""', "'''", "import ", "from ", "def ", "async def ", "class ", "@")
    trivial_lines = {"return", "return None", "return True", "return False", "pass", "continue", "break", "else:", "try:"}
    for rel in modified_py[:4]:
        if rel.startswith("docs_src/"):
            continue
        p = repo_root / rel
        if not p.is_file():
            continue
        try:
            diff_res = subprocess.run(
                ["git", "diff", "-U1", base_ref, "--", rel],
                cwd=repo_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
        except (subprocess.TimeoutExpired, OSError):
            continue
        if diff_res.returncode != 0 or not diff_res.stdout:
            continue
        removed_stripped: list[str] = []
        added_stripped: set[str] = set()
        post_insert_anchors: list[str] = []
        edited_new_lines: list[int] = []
        cur_new_ln = 0
        prev_was_plus = False
        for dl in diff_res.stdout.splitlines():
            if dl.startswith(("---", "+++")):
                prev_was_plus = False
                continue
            m_hk = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", dl)
            if m_hk:
                cur_new_ln = int(m_hk.group(1))
                prev_was_plus = False
                continue
            if dl.startswith("-"):
                s = dl[1:].strip()
                if len(s) >= 22 and not s.startswith(skip_prefixes) and s not in trivial_lines and s not in removed_stripped:
                    removed_stripped.append(s)
                prev_was_plus = False
            elif dl.startswith("+"):
                s_add = dl[1:].strip()
                if s_add:
                    added_stripped.add(s_add)
                    edited_new_lines.append(cur_new_ln)
                cur_new_ln += 1
                prev_was_plus = True
            elif dl.startswith(" "):
                s_ctx = dl[1:].strip()
                if prev_was_plus and s_ctx:
                    if len(s_ctx) >= 22 and not s_ctx.startswith(skip_prefixes) and s_ctx not in trivial_lines and s_ctx not in post_insert_anchors:
                        post_insert_anchors.append(s_ctx)
                    prev_was_plus = False
                cur_new_ln += 1
        cand_patterns = [s for s in removed_stripped if s not in added_stripped] + [
            a for a in post_insert_anchors if a not in removed_stripped
        ]
        if not cand_patterns:
            continue
        try:
            cur_src = p.read_text(encoding="utf-8", errors="replace")
            cur_lines = cur_src.splitlines()
            tree = ast.parse(cur_src, filename=rel)
        except Exception:
            continue
        fn_spans: list[tuple[int, int, str]] = []
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sl = int(getattr(n, "lineno", 0) or 0)
                el = int(getattr(n, "end_lineno", sl) or sl)
                if sl > 0:
                    fn_spans.append((sl, el, n.name))
        fn_spans.sort(key=lambda x: (x[1] - x[0], x[0]))
        edited_fn_spans = {
            (sl, el, fn_nm)
            for eln in edited_new_lines
            for sl, el, fn_nm in fn_spans
            if sl <= eln <= el
        }
        for pat_s in cand_patterns[:5]:
            matches = [
                idx + 1
                for idx, ln in enumerate(cur_lines)
                if ln.strip() == pat_s
            ]
            unedited_matches = []
            for lno in matches:
                enc_span = next(
                    ((sl, el, fn_nm) for sl, el, fn_nm in fn_spans if sl <= lno <= el),
                    (0, 0, "module"),
                )
                if enc_span not in edited_fn_spans:
                    unedited_matches.append((lno, enc_span[2]))
            if 1 <= len(unedited_matches) <= 5:
                for lno, enc in unedited_matches[:2]:
                    msg = f"{rel}:{lno} (in {enc}): unedited twin helper still has `{pat_s[:95]}` — check if {enc} needs the same fix!"
                    if msg not in warnings:
                        warnings.append(msg)
                        if len(warnings) >= 4:
                            return warnings
    return warnings


def _safe_contained_worktree_path(root_resolved: Path, rel: str) -> Path | None:
    """Validate `rel` is strictly contained within `root_resolved` without following symlinks outside."""
    if not rel or os.path.isabs(rel):
        return None
    raw_p = root_resolved / rel
    norm_s = os.path.normpath(str(raw_p))
    root_s = str(root_resolved)
    root_prefix = root_s if root_s.endswith(os.sep) else root_s + os.sep
    if not norm_s.startswith(root_prefix):
        return None
    anc = raw_p.parent
    while not anc.exists() and anc != anc.parent:
        anc = anc.parent
    try:
        if not anc.resolve().is_relative_to(root_resolved):
            return None
        if raw_p.exists() and not raw_p.is_symlink() and not raw_p.resolve().is_relative_to(root_resolved):
            return None
    except OSError:
        return None
    return raw_p


def _is_git_path_absent_error(repo_root: Path, base_ref: str, rel: str, stderr_bytes: bytes) -> bool:
    """Return True iff `git show base_ref:rel` failed solely because `rel` is absent at `base_ref`."""
    err_low = stderr_bytes.decode("utf-8", errors="replace").lower()
    if "exists on disk, but not in" in err_low or "does not exist in" in err_low:
        return True
    try:
        ref_ok = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}"],
            cwd=repo_root,
            capture_output=True,
            timeout=5,
        )
        if ref_ok.returncode != 0:
            return False
        ls_res = subprocess.run(
            ["git", "ls-tree", "--name-only", base_ref, "--", rel],
            cwd=repo_root,
            capture_output=True,
            timeout=5,
        )
        return ls_res.returncode == 0 and ls_res.stdout.strip() == b""
    except (subprocess.TimeoutExpired, OSError):
        return False


def _atomic_write_bytes(path: Path, data: bytes, mode: int | None = None) -> None:
    """Write `data` to `path` via a same-directory temp file + atomic `os.replace` so partial writes never corrupt `path`."""
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".symwal_tmp_", delete=False) as tf:
            tmp_name = tf.name
            tf.write(data)
            tf.flush()
        if mode is not None:
            os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)


def _atomic_replace_symlink(p: Path, link_target: str) -> None:
    """Atomically create or replace a symlink at `p` via a same-directory temp symlink + `os.replace`."""
    tmp_link = p.parent / f".symwal_lnk_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    try:
        os.symlink(link_target, tmp_link)
        os.replace(tmp_link, p)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_link.unlink(missing_ok=True)
        raise


def _snapshot_and_swap_to_baseline(
    repo_root: Path,
    base_ref: str,
    modified_py: list[str],
    kept_new_source_files: list[str],
) -> tuple[
    bool,
    Path,
    dict[str, tuple[str, bytes | str, int]],
    set[str],
    dict[str, tuple[str, bytes | str | None]],
]:
    """Snapshot touched files (preserving type/mode/symlink target) and materialize `base_ref`.

    Returns `(ok, root_resolved, saved_entries, deleted_touched, swapped_state)`.
    If `ok` is False, the caller MUST still invoke `_restore_worktree_snapshot` in `finally:`.
    """
    root_resolved = repo_root.resolve()
    root_s = str(root_resolved)
    root_prefix = root_s if root_s.endswith(os.sep) else root_s + os.sep
    saved_entries: dict[str, tuple[str, bytes | str, int]] = {}
    deleted_touched: set[str] = set()
    swapped_state: dict[str, tuple[str, bytes | str | None]] = {}
    new_set = set(kept_new_source_files)
    all_touched = list(dict.fromkeys([*modified_py, *kept_new_source_files]))

    # 1. Validate containment and snapshot current working-tree state for every touched path
    validated_paths: dict[str, Path] = {}
    for rel in all_touched:
        p = _safe_contained_worktree_path(root_resolved, rel)
        if p is None:
            return False, root_resolved, saved_entries, deleted_touched, swapped_state
        validated_paths[rel] = p
        try:
            if p.is_symlink():
                saved_entries[rel] = ("symlink", os.readlink(p), 0)
            elif p.is_file():
                st_cur = p.stat()
                saved_entries[rel] = ("file", p.read_bytes(), stat.S_IMODE(st_cur.st_mode))
            elif not p.exists():
                deleted_touched.add(rel)
            else:
                return False, root_resolved, saved_entries, deleted_touched, swapped_state
        except OSError:
            return False, root_resolved, saved_entries, deleted_touched, swapped_state

    # 2. Fetch all required baseline contents and git tree modes BEFORE mutating disk so partial git failures never create a hybrid tree
    baseline_writes: dict[str, tuple[bytes, int]] = {}
    baseline_symlinks: dict[str, str] = {}
    baseline_unlinks: set[str] = set()
    for rel in all_touched:
        if rel in new_set:
            baseline_unlinks.add(rel)
            continue
        try:
            show = subprocess.run(
                ["git", "show", f"{base_ref}:{rel}"],
                cwd=root_resolved,
                capture_output=True,
                timeout=15,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False, root_resolved, saved_entries, deleted_touched, swapped_state
        if show.returncode == 0:
            try:
                ls_res = subprocess.run(
                    ["git", "ls-tree", "-z", base_ref, "--", rel],
                    cwd=root_resolved,
                    capture_output=True,
                    timeout=15,
                )
            except (subprocess.TimeoutExpired, OSError):
                return False, root_resolved, saved_entries, deleted_touched, swapped_state
            if ls_res.returncode != 0:
                return False, root_resolved, saved_entries, deleted_touched, swapped_state
            mode_str = "100644"
            if ls_res.stdout:
                first_entry = ls_res.stdout.split(b"\x00", 1)[0]
                meta = first_entry.split(b"\t", 1)[0]
                meta_parts = meta.split(b" ", 2)
                if meta_parts:
                    mode_str = meta_parts[0].decode("ascii", errors="replace")
            if mode_str == "120000":
                link_target = os.fsdecode(show.stdout)
                p = validated_paths[rel]
                if not link_target or os.path.isabs(link_target):
                    return False, root_resolved, saved_entries, deleted_touched, swapped_state
                norm_tgt = os.path.normpath(os.path.join(str(p.parent), link_target))
                if norm_tgt != root_s and not norm_tgt.startswith(root_prefix):
                    return False, root_resolved, saved_entries, deleted_touched, swapped_state
                try:
                    tgt_anc = Path(norm_tgt)
                    while not tgt_anc.exists() and tgt_anc != tgt_anc.parent:
                        tgt_anc = tgt_anc.parent
                    if not tgt_anc.resolve().is_relative_to(root_resolved):
                        return False, root_resolved, saved_entries, deleted_touched, swapped_state
                except OSError:
                    return False, root_resolved, saved_entries, deleted_touched, swapped_state
                baseline_symlinks[rel] = link_target
            elif mode_str == "100755":
                baseline_writes[rel] = (show.stdout, 0o755)
            else:
                baseline_writes[rel] = (show.stdout, 0o644)
        elif _is_git_path_absent_error(root_resolved, base_ref, rel, show.stderr):
            baseline_unlinks.add(rel)
        else:
            return False, root_resolved, saved_entries, deleted_touched, swapped_state

    # 3. Apply baseline swap safely (record pre-mutation ownership before touching disk; atomic writes never follow symlinks)
    try:
        for rel in baseline_unlinks:
            p = validated_paths[rel]
            swapped_state[rel] = ("absent", None)
            if p.is_symlink() or p.exists():
                p.unlink(missing_ok=True)
        for rel, (base_bytes, base_mode) in baseline_writes.items():
            p = validated_paths[rel]
            p.parent.mkdir(parents=True, exist_ok=True)
            swapped_state[rel] = ("bytes", None)
            _atomic_write_bytes(p, base_bytes, mode=base_mode)
            swapped_state[rel] = ("bytes", base_bytes)
        for rel, link_target in baseline_symlinks.items():
            p = validated_paths[rel]
            p.parent.mkdir(parents=True, exist_ok=True)
            swapped_state[rel] = ("symlink", None)
            _atomic_replace_symlink(p, link_target)
            swapped_state[rel] = ("symlink", link_target)
    except OSError:
        return False, root_resolved, saved_entries, deleted_touched, swapped_state
    except BaseException:
        _restore_worktree_snapshot(root_resolved, saved_entries, deleted_touched, swapped_state)
        raise

    return True, root_resolved, saved_entries, deleted_touched, swapped_state


def _restore_worktree_snapshot_inner(
    root_resolved: Path,
    saved_entries: dict[str, tuple[str, bytes | str, int]],
    deleted_touched: set[str],
    swapped_state: dict[str, tuple[str, bytes | str | None]],
) -> tuple[tuple[int, object] | None, Any, BaseException | None, list[tuple[str, OSError]]]:
    """Run guarded snapshot restoration and return deferred signal/error state without raising."""
    restore_errors: list[tuple[str, OSError]] = []
    pending_interrupt: BaseException | None = None
    deferred_sigint_box: list[tuple[int, object]] = []
    prev_sigint: Any = None
    installed_sigint = False

    def _defer_sigint(signum: int, frame: object) -> None:
        if not deferred_sigint_box:
            deferred_sigint_box.append((signum, frame))

    def _restore_one(rel: str, swap_kind: str, expected_val: bytes | str | None) -> None:
        p = _safe_contained_worktree_path(root_resolved, rel)
        if p is None:
            return
        # Detect concurrent external edits made while baseline pytest ran
        if swap_kind == "absent":
            if p.exists() or p.is_symlink():
                return
        elif swap_kind == "bytes":
            if expected_val is not None:
                if p.is_symlink():
                    return
                if p.exists() and p.read_bytes() != expected_val:
                    return
        elif swap_kind == "symlink" and expected_val is not None:
            if not p.is_symlink() and p.exists():
                return
            if p.is_symlink() and os.readlink(p) != expected_val:
                return
        if rel in deleted_touched:
            if p.is_symlink() or p.exists():
                p.unlink(missing_ok=True)
            return
        entry = saved_entries.get(rel)
        if entry is None:
            return
        kind, payload, mode = entry
        p.parent.mkdir(parents=True, exist_ok=True)
        if kind == "symlink":
            _atomic_replace_symlink(p, str(payload))
        elif kind == "file":
            assert isinstance(payload, bytes)
            _atomic_write_bytes(p, payload, mode=mode)

    items: list[tuple[str, tuple[str, bytes | str | None]]] | None = None
    idx = 0
    last_interrupted_idx = -1
    entry_retries = 0
    setup_retries = 0
    try_install_sigint: bool | None = None
    in_restore_entry = False
    done = False
    try:
        while not done:
            try:
                if try_install_sigint is None:
                    try_install_sigint = threading.current_thread() is threading.main_thread()
                if try_install_sigint and not installed_sigint:
                    try:
                        current_sigint = signal.getsignal(signal.SIGINT)
                        if current_sigint is _defer_sigint:
                            installed_sigint = True
                        elif current_sigint in (None, signal.SIG_IGN):
                            try_install_sigint = False
                        else:
                            prev_sigint = current_sigint
                            signal.signal(signal.SIGINT, _defer_sigint)
                            installed_sigint = True
                    except (OSError, ValueError):
                        installed_sigint = False
                        try_install_sigint = False
                if items is None:
                    items = list(swapped_state.items())
                while idx < len(items):
                    rel, (swap_kind, expected_val) = items[idx]
                    in_restore_entry = True
                    try:
                        _restore_one(rel, swap_kind, expected_val)
                    except OSError as exc:
                        restore_errors.append((rel, exc))
                    idx += 1
                    entry_retries = 0
                    in_restore_entry = False
                done = True
            except (KeyboardInterrupt, SystemExit) as ki:
                was_in_entry = in_restore_entry
                in_restore_entry = False
                if pending_interrupt is None:
                    pending_interrupt = ki
                if was_in_entry:
                    if idx == last_interrupted_idx:
                        entry_retries += 1
                    else:
                        last_interrupted_idx = idx
                        entry_retries = 1
                    if entry_retries >= 2:
                        idx += 1
                        entry_retries = 0
                else:
                    setup_retries += 1
                    if setup_retries >= 2:
                        try_install_sigint = False
    finally:
        if prev_sigint is not None and (
            installed_sigint or signal.getsignal(signal.SIGINT) is _defer_sigint
        ):
            signal.signal(signal.SIGINT, prev_sigint)

    return (
        deferred_sigint_box[0] if deferred_sigint_box else None,
        prev_sigint,
        pending_interrupt,
        restore_errors,
    )


def _restore_worktree_snapshot(
    root_resolved: Path,
    saved_entries: dict[str, tuple[str, bytes | str, int]],
    deleted_touched: set[str],
    swapped_state: dict[str, tuple[str, bytes | str | None]],
) -> None:
    """Restore each swapped file independently while avoiding clobbering detectable concurrent external edits.

    Defers `SIGINT` / `KeyboardInterrupt` / `SystemExit` until every swapped path has been restored/attempted,
    retrying an interrupted entry once before replaying the original interrupt or handler.
    Raises `OSError` if any swapped path failed to restore after attempting all remaining paths.
    """
    try:
        deferred_sigint_args, prev_sigint, pending_interrupt, restore_errors = (
            _restore_worktree_snapshot_inner(
                root_resolved, saved_entries, deleted_touched, swapped_state
            )
        )
    except (KeyboardInterrupt, SystemExit) as outer_ki:
        deferred_sigint_args, prev_sigint, pending_interrupt, restore_errors = (
            _restore_worktree_snapshot_inner(
                root_resolved, saved_entries, deleted_touched, swapped_state
            )
        )
        if pending_interrupt is None:
            pending_interrupt = outer_ki

    if deferred_sigint_args is not None:
        if callable(prev_sigint):
            prev_sigint(deferred_sigint_args[0], deferred_sigint_args[1])
        elif prev_sigint == signal.SIG_DFL:
            signal.raise_signal(signal.SIGINT)
        else:
            raise KeyboardInterrupt()
    if pending_interrupt is not None:
        raise pending_interrupt
    if restore_errors:
        details = "; ".join(f"{rel}: {exc}" for rel, exc in restore_errors)
        raise OSError(f"Failed to restore baseline worktree snapshot: {details}") from restore_errors[0][1]


_PYTEST_PASSED_RE = re.compile(r"\b[1-9]\d*\s+passed\b")


def _extract_pytest_fail_node_id(line: str) -> str | None:
    """Parse a pytest `FAILED`/`ERROR` summary line, matching balanced `[...]` brackets before stripping ` - <reason>`."""
    stripped = line.strip()
    if not stripped or stripped.startswith("ERROR collecting "):
        return None
    m = re.match(r"^(?:FAILED|ERROR)\s+(.+)$", stripped)
    if not m:
        return None
    rest = m.group(1).strip()
    if not rest:
        return None
    bracket_depth = 0
    end_idx = len(rest)
    for idx, ch in enumerate(rest):
        if ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif bracket_depth == 0 and (rest[idx : idx + 3] == " - " or rest[idx:] == " -"):
            end_idx = idx
            break
    node_id = rest[:end_idx].strip()
    return node_id or None


def _did_pytest_pass_at_baseline_detailed(
    repo_root: Path,
    base_ref: str,
    modified_py: list[str],
    kept_new_source_files: list[str],
    targets: list[str],
    pt_env: dict[str, str],
    pt_cache: str,
    clean_scratch: bool = True,
) -> str:
    """Counterfactual `HEAD` oracle returning `'passed'`, `'failed'`, or `'inconclusive'`."""
    if not targets or (not modified_py and not kept_new_source_files):
        return "inconclusive"
    ok_swap, root_resolved, saved_entries, deleted_touched, swapped_state = _snapshot_and_swap_to_baseline(
        repo_root, base_ref, modified_py, kept_new_source_files
    )
    try:
        if not ok_swap:
            return "inconclusive"
        base_proc = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={pt_cache}", *targets, "--maxfail=1", "-q"],
            cwd=root_resolved,
            env=pt_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=14,
        )
        base_comb = (base_proc.stdout or "") + "\n" + (base_proc.stderr or "")
        if base_proc.returncode == 0:
            return "passed" if _PYTEST_PASSED_RE.search(base_comb) else "inconclusive"
        if base_proc.returncode == 1:
            if "No module named pytest" in base_comb:
                return "inconclusive"
            if not re.search(r"\b[1-9]\d*\s+(?:failed|error|errors)\b", base_comb) and not re.search(
                r"^(?:FAILED|ERROR)\s+", base_comb, re.M
            ):
                return "inconclusive"
            return "failed"
        return "inconclusive"
    except (subprocess.TimeoutExpired, OSError):
        return "inconclusive"
    finally:
        try:
            _restore_worktree_snapshot(root_resolved, saved_entries, deleted_touched, swapped_state)
        finally:
            if clean_scratch:
                sweep_scratch_files(repo_root)


def _did_pytest_pass_at_baseline(
    repo_root: Path,
    base_ref: str,
    modified_py: list[str],
    kept_new_source_files: list[str],
    targets: list[str],
    pt_env: dict[str, str],
    pt_cache: str,
    clean_scratch: bool = True,
) -> bool:
    """Counterfactual `HEAD` oracle (`BUG-SW-81`): return True iff `targets` genuinely PASSED before agent edits."""
    return (
        _did_pytest_pass_at_baseline_detailed(
            repo_root,
            base_ref,
            modified_py,
            kept_new_source_files,
            targets,
            pt_env,
            pt_cache,
            clean_scratch=clean_scratch,
        )
        == "passed"
    )


def _find_baseline_regression_nodes_detailed(
    repo_root: Path,
    base_ref: str,
    modified_py: list[str],
    kept_new_source_files: list[str],
    fail_nodes: list[str],
    pt_env: dict[str, str],
    pt_cache: str,
    clean_scratch: bool = True,
) -> tuple[list[str], bool]:
    """Batched counterfactual `HEAD` oracle returning `(confirmed_regression_nodes, inconclusive)`."""
    if not fail_nodes or (not modified_py and not kept_new_source_files):
        return [], False
    probe = list(fail_nodes[:12])
    ok_swap, root_resolved, saved_entries, deleted_touched, swapped_state = _snapshot_and_swap_to_baseline(
        repo_root, base_ref, modified_py, kept_new_source_files
    )
    try:
        if not ok_swap:
            return [], True
        base_proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-o",
                f"cache_dir={pt_cache}",
                *probe,
                "--maxfail=18",
                "-v",
                "--tb=no",
            ],
            cwd=root_resolved,
            env=pt_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=16,
        )
        base_comb = (base_proc.stdout or "") + "\n" + (base_proc.stderr or "")
        # Exit codes 2 (interrupted/collection error), 3 (internal error), 4 (usage/not found), 5 (no tests collected) are inconclusive
        if base_proc.returncode not in (0, 1) or "No module named pytest" in base_comb:
            return [], True

        base_passed: set[str] = set()
        base_fails: set[str] = set()
        base_verbose_fails: set[str] = set()
        base_other_nonpass: set[str] = set()
        verbose_line_re = re.compile(
            r"^([^\s].*?)\s+(PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)(?:\s+\(.*\))?(?:\s+\[\s*\d+%\])?$"
        )
        for raw_line in base_comb.splitlines():
            cand_nd = _extract_pytest_fail_node_id(raw_line)
            if cand_nd:
                base_fails.add(cand_nd)
            raw_s = raw_line.strip()
            if not raw_s or raw_s.startswith(
                ("FAILED ", "ERROR ", "PASSED ", "SKIPPED ", "XFAIL ", "XPASS ", "=", "-", "_")
            ):
                continue
            vm = verbose_line_re.match(raw_s)
            if vm:
                v_node, v_status = vm.group(1).strip(), vm.group(2)
                if v_status == "PASSED":
                    base_passed.add(v_node)
                elif v_status in ("FAILED", "ERROR"):
                    base_fails.add(v_node)
                    base_verbose_fails.add(v_node)
                else:
                    base_other_nonpass.add(v_node)

        passed_n = sum(int(m) for m in re.findall(r"\b(\d+)\s+passed\b", base_comb))
        skipped_n = sum(int(m) for m in re.findall(r"\b(\d+)\s+(?:skipped|xfailed|xpassed|deselected)\b", base_comb))

        def _node_matches(nd: str, pool: set[str]) -> bool:
            return (
                nd in pool
                or nd.split("::", 1)[0] in pool
                or any(p.startswith((f"{nd}::", f"{nd}[")) for p in pool)
            )

        if base_passed or base_other_nonpass or base_verbose_fails:
            regs = [
                nd
                for nd in probe
                if _node_matches(nd, base_passed)
                and not _node_matches(nd, base_fails)
                and not _node_matches(nd, base_other_nonpass)
            ]
            inconclusive = bool(
                skipped_n > 0
                or any((not _node_matches(nd, base_passed) and not _node_matches(nd, base_fails)) for nd in probe)
            )
            return regs, inconclusive

        if base_proc.returncode == 0:
            if passed_n >= len(probe) and skipped_n == 0:
                return list(probe), False
            return [], True

        if not base_fails:
            return [], True
        non_failed = [nd for nd in probe if not _node_matches(nd, base_fails)]
        if not non_failed:
            return [], skipped_n > 0
        if passed_n == 0 or skipped_n > 0 or passed_n < len(non_failed):
            return [], True
        return non_failed, False
    except (subprocess.TimeoutExpired, OSError):
        return [], True
    finally:
        try:
            _restore_worktree_snapshot(root_resolved, saved_entries, deleted_touched, swapped_state)
        finally:
            if clean_scratch:
                sweep_scratch_files(repo_root)


def _find_baseline_regression_nodes(
    repo_root: Path,
    base_ref: str,
    modified_py: list[str],
    kept_new_source_files: list[str],
    fail_nodes: list[str],
    pt_env: dict[str, str],
    pt_cache: str,
    clean_scratch: bool = True,
) -> list[str]:
    """Batched counterfactual `HEAD` oracle (`BUG-SW-194`): run all `fail_nodes` in 1 call at `base_ref` and return nodes NOT confirmed failing at baseline."""
    if not fail_nodes or (not modified_py and not kept_new_source_files):
        return []
    regs, inconclusive = _find_baseline_regression_nodes_detailed(
        repo_root,
        base_ref,
        modified_py,
        kept_new_source_files,
        fail_nodes,
        pt_env,
        pt_cache,
        clean_scratch=clean_scratch,
    )
    if inconclusive:
        return list(fail_nodes[:12])
    return regs


_DC_RUNTIME_ANNS = {"ClassVar", "InitVar", "KW_ONLY"}
_DC_RUNTIME_ANN_STR_RE = re.compile(r"\b(?:ClassVar|InitVar|KW_ONLY)\b")


def _classify_runtime_noop_py_edit(base_src: str, cur_src: str, rel: str) -> str:
    """Detect 100% runtime-no-op Python edits (`BUG-SW-153`: duplicate/unused-import-only diffs & `@dataclass` annotation-only edits)."""
    if Path(rel).name == "__init__.py" or "__all__" in cur_src or "__all__" in base_src:
        return ""
    try:
        base_tree = ast.parse(base_src, filename=rel)
        cur_tree = ast.parse(cur_src, filename=rel)
        if ast.dump(base_tree) == ast.dump(cur_tree):
            return ""
    except (SyntaxError, RecursionError):
        return ""

    def _import_segments(mod: ast.Module) -> list[dict[str, list[tuple[str, str, int]]]]:
        segs: list[dict[str, list[tuple[str, str, int]]]] = [{}]
        for st in mod.body:
            if isinstance(st, ast.Import):
                cur_seg = segs[-1]
                for al in st.names:
                    nm = al.asname or al.name.split(".", 1)[0]
                    cur_seg.setdefault(nm, []).append(("", al.name, 0))
            elif isinstance(st, ast.ImportFrom):
                cur_seg = segs[-1]
                for al in st.names:
                    nm = "*" if al.name == "*" else (al.asname or al.name)
                    cur_seg.setdefault(nm, []).append((st.module or "", al.name, st.level))
            else:
                segs.append({})
        return segs

    base_no_imp = ast.Module(
        body=[s for s in base_tree.body if not isinstance(s, (ast.Import, ast.ImportFrom))],
        type_ignores=[],
    )
    cur_no_imp = ast.Module(
        body=[s for s in cur_tree.body if not isinstance(s, (ast.Import, ast.ImportFrom))],
        type_ignores=[],
    )
    try:
        same_body = ast.dump(base_no_imp) == ast.dump(cur_no_imp)
    except RecursionError:
        return ""
    if same_body:
        b_segs = _import_segments(base_tree)
        c_segs = _import_segments(cur_tree)
        b_future = {src for seg in b_segs for srcs in seg.values() for src in srcs if src[0] == "__future__"}
        c_future = {src for seg in c_segs for srcs in seg.values() for src in srcs if src[0] == "__future__"}
        if b_future != c_future:
            return ""
        body_refs = {n.id for n in ast.walk(cur_no_imp) if isinstance(n, ast.Name)}
        str_refs = {n.value for n in ast.walk(cur_no_imp) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        # Compare import bindings per contiguous import block separated by non-import executable statements
        # so moving/reordering duplicate-alias imports relative to executable uses is NOT classified as a no-op!
        for b_seg, c_seg in zip(b_segs, c_segs, strict=True):
            b_s_imps = set(b_seg)
            c_s_imps = set(c_seg)
            if "*" in (c_s_imps ^ b_s_imps) or (b_s_imps - c_s_imps):
                return ""
            rebound_existing = any(
                set(b_seg[nm]) != set(c_seg[nm]) or b_seg[nm][-1] != c_seg[nm][-1]
                for nm in (b_s_imps & c_s_imps)
            )
            added_used = any(nm in body_refs or nm in str_refs for nm in (c_s_imps - b_s_imps))
            if rebound_existing or added_used:
                return ""
        return (
            f"ImportOnlyNoOpWarning: Only duplicate or unreferenced import statement(s) changed in {rel} with zero executable code edits! "
            "Implement the actual function/method fix before submitting (or re-run ['audit'] once if only re-exporting a symbol)."
        )

    def _erase_dataclass_field_annotations(mod_src: str) -> tuple[ast.Module, bool]:
        tree = ast.parse(mod_src, filename=rel)
        schema_bases = {"BaseModel", "TypedDict", "NamedTuple", "GenericModel", "RootModel"}
        touched = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            has_dc = any(
                (isinstance(d, ast.Name) and d.id == "dataclass")
                or (isinstance(d, ast.Attribute) and d.attr == "dataclass")
                or (
                    isinstance(d, ast.Call)
                    and (
                        (isinstance(d.func, ast.Name) and d.func.id == "dataclass")
                        or (isinstance(d.func, ast.Attribute) and d.func.attr == "dataclass")
                    )
                )
                for d in node.decorator_list
            )
            base_names = {
                b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else "")
                for b in node.bases
            }
            if not has_dc or (base_names & schema_bases):
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and stmt.simple == 1:
                    ann_names = {n.id for n in ast.walk(stmt.annotation) if isinstance(n, ast.Name)} | {
                        n.attr for n in ast.walk(stmt.annotation) if isinstance(n, ast.Attribute)
                    }
                    has_str_runtime_ann = any(
                        isinstance(n, ast.Constant)
                        and isinstance(n.value, str)
                        and bool(_DC_RUNTIME_ANN_STR_RE.search(n.value))
                        for n in ast.walk(stmt.annotation)
                    )
                    if not (ann_names & _DC_RUNTIME_ANNS) and not has_str_runtime_ann:
                        stmt.annotation = ast.Constant(value=None)
                        touched = True
        return tree, touched

    try:
        base_dc, b_t = _erase_dataclass_field_annotations(base_src)
        cur_dc, c_t = _erase_dataclass_field_annotations(cur_src)
        same_dc = (b_t or c_t) and ast.dump(base_dc) == ast.dump(cur_dc)
    except (SyntaxError, RecursionError):
        return ""
    if same_dc:
        return (
            f"DataclassAnnotationNoOpWarning: Only field type annotation(s) changed on @dataclass in {rel} — "
            "Python @dataclass does NOT convert values at runtime from type annotations AND sets __hash__ = None unless frozen=True / unsafe_hash=True / def __hash__ is defined! "
            "Add __post_init__ conversion (and frozen=True / unsafe_hash=True / def __hash__ if instances must be hashable), or re-run ['audit'] once if this issue strictly tests static annotations."
        )
    return ""
