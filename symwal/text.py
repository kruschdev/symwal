"""SymWAL Layer 0 text, identifier tokenization, code unescaping, and span hashing utilities."""

from __future__ import annotations

import builtins
import hashlib
import re
from pathlib import Path

BUILTIN_NAMES = set(dir(builtins)) | {
    "__file__",
    "__name__",
    "__doc__",
    "__package__",
    "__spec__",
    "__all__",
    "__annotations__",
    "__class__",
    "TYPE_CHECKING",
}
SCRATCH_NAME_RE = re.compile(
    r"^(\.adk_exec_|repro|reproduce|scratch|tmp|temp|debug|_tmp|verify|check|poc|issue_|bug_|demo_|sample_|test_repro|pinpoint|bisect|stall_|bench_|profile_).*|.*\.(pyc|pyo|bak|orig|rej|swp|coverage|log|out|tmp)$",
    re.IGNORECASE,
)
IDENT_SPLIT_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z]|\b)")

_SWEEP_SECONDARY_PREFIXES = ("benchmark/", "benchmarks/", "examples/", "fixtures/", "docs/")


def split_identifier_tokens(text: str) -> str:
    parts = [m.group(0).lower() for m in IDENT_SPLIT_RE.finditer(text)]
    raw = re.sub(r"[^a-zA-Z0-9]+", " ", text).lower()
    stems: list[str] = []
    for tok in raw.split() + parts:
        if tok.endswith("ies") and len(tok) >= 6:
            stems.append(tok[:-3] + "y")
        elif tok.endswith("s") and not tok.endswith("ss") and len(tok) >= 5:
            stems.append(tok[:-1])
    return f"{raw} {' '.join(parts)} {' '.join(stems)}".strip()


def _strip_gutter_line_numbers(text: str, target_start_line: int = 0) -> str:
    """Strip copied `197 | ` or sequential `197: ` read_file/peek gutters without corrupting numeric dict keys (`BUG-SW-95`)."""
    if not text:
        return text
    lines = text.splitlines(keepends=True)
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return text
    if all(re.match(r"^[ \t]*\d{1,5}[ \t]*\| ?", ln) for ln in non_empty):
        return "".join(re.sub(r"^[ \t]*\d{1,5}[ \t]*\| ?", "", ln, count=1) for ln in lines)
    colon_nums: list[int] = []
    for ln in non_empty:
        m = re.match(r"^[ \t]*(\d{1,5}):(?: |$)", ln)
        if not m:
            colon_nums = []
            break
        colon_nums.append(int(m.group(1)))
    if len(colon_nums) >= 2 and all(colon_nums[i] == colon_nums[i - 1] + 1 for i in range(1, len(colon_nums))):
        return "".join(re.sub(r"^[ \t]*\d{1,5}: ?", "", ln, count=1) for ln in lines)
    if (
        len(colon_nums) == 1
        and target_start_line > 0
        and colon_nums[0] == target_start_line
        and re.match(
            r"^[ \t]*\d{1,5}:[ \t]+(?:def |async def |class |return\b|raise\b|if |elif |else:|for |while |with |try:|except\b|import |from |@)",
            non_empty[0],
        )
    ):
        return "".join(re.sub(r"^[ \t]*\d{1,5}: ?", "", ln, count=1) for ln in lines)
    return text


def _unescape_llm_code_candidates(text: str) -> list[str]:
    """Generate deterministic unescaped variants for LLM tool-arg over-escaping (`BUG-SW-119`, `BUG-SW-122`, `BUG-SW-225`)."""
    out: list[str] = [text]
    stripped_trail = text.rstrip("\r\n")
    # BUG-SW-225: Handle double-escaped `\\\\n` + `\"` as well as single-line `\\n` (even when `new_block` has a trailing `\n`)
    if "\\\\n" in stripped_trail:
        v_dbl = (
            text.replace("\\\\r\\\\n", "\n")
            .replace("\\\\n", "\n")
            .replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\\\t", "\t")
            .replace("\\t", "\t")
            .replace('\\\\"', '"')
            .replace('\\"""', '"""')
            .replace('\\"', '"')
            .replace("\\'", "'")
        )
        if v_dbl not in out:
            out.append(v_dbl)
    if "\\n" in stripped_trail and "\n" not in stripped_trail:
        v_nl = (
            text.replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace('\\"""', '"""')
            .replace('\\"', '"')
            .replace("\\'", "'")
        )
        if v_nl not in out:
            out.append(v_nl)
    if '\\"' in text or "\\'" in text or "\\\\\n" in text:
        v_q = text.replace("\\\\\n", "\\\n").replace('\\"""', '"""').replace('\\"', '"').replace("\\'", "'")
        if v_q not in out:
            out.append(v_q)
    # BUG-SW-219: Mixed real `\n` + literal `\\n` inside the same tool-call string
    if "\\n" in stripped_trail and "\n" in stripped_trail:
        v_mix = (
            text.replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace('\\"""', '"""')
            .replace('\\"', '"')
            .replace("\\'", "'")
        )
        if v_mix not in out:
            out.append(v_mix)
    return out


def _compute_span_sha256(repo_root: Path, rel_path: str, start_line: int, end_line: int) -> str:
    if not rel_path or start_line <= 0:
        return ""
    p = (repo_root / rel_path).resolve()
    try:
        if not p.is_relative_to(repo_root.resolve()) or not p.is_file():
            return ""
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        if start_line > len(lines):
            return "OUT_OF_RANGE"
        sl = max(1, start_line)
        el = min(len(lines), max(sl, end_line))
        chunk = "\n".join(lines[sl - 1 : el])
        return hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16]
    except Exception:
        return ""


def _parse_anchor_spec(repo_root: Path, anchor_spec: str) -> tuple[str, int, int, str]:
    raw = (anchor_spec or "").strip()
    if not raw:
        return ("", 0, 0, "")
    m = re.match(r"^([^:#]+?)(?:[:#]L?(\d+)(?:-L?(\d+))?)?$", raw)
    if not m:
        return ("", 0, 0, "")
    rel_p = m.group(1).strip().lstrip("/")
    if rel_p.startswith("workspace/"):
        rel_p = rel_p[len("workspace/") :]
    s_ln = int(m.group(2)) if m.group(2) else 0
    e_ln = int(m.group(3)) if m.group(3) else s_ln
    if s_ln > 0 and e_ln < s_ln:
        e_ln = s_ln
    sh = _compute_span_sha256(repo_root, rel_p, s_ln, e_ln) if s_ln > 0 else ""
    return (rel_p, s_ln, e_ln, sh)


def _hash_file_span(repo_root: Path, rel: str, s_ln: int, e_ln: int) -> str:
    root_resolved = repo_root.resolve()
    p = (root_resolved / rel).resolve()
    if not p.is_relative_to(root_resolved):
        return ""
    if not p.is_file():
        return ""
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    s_idx = max(0, s_ln - 1)
    e_idx = min(len(lines), e_ln) if e_ln > 0 else len(lines)
    chunk = "\n".join(lines[s_idx:e_idx])
    return hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16]


def _is_secondary_sweep_entry(entry: str) -> bool:
    rel = str(entry or "").partition(":")[0].strip().lstrip("./")
    return rel.startswith(_SWEEP_SECONDARY_PREFIXES)


def _strip_span_key(entry: str) -> str:
    return str(entry or "").partition(" | ")[0].strip().split(" ", 1)[0]


def _is_test_filepath(rel: str) -> bool:
    rel_low = str(rel or "").replace("\\", "/").lstrip("./").lower()
    fname = Path(rel_low).name
    return (
        rel_low.startswith(("test/", "tests/", "__tests__/"))
        or "/test/" in rel_low
        or "/tests/" in rel_low
        or "/__tests__/" in rel_low
        or ".test." in fname
        or ".spec." in fname
        or fname.startswith(("test_", "test-"))
        or fname.endswith("_test.py")
        or fname in {"test.js", "test.mjs", "test.cjs", "test.ts", "conftest.py"}
    )
