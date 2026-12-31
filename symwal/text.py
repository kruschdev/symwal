"""SymWAL Layer 0 text, identifier tokenization, code unescaping, and span hashing utilities."""

from __future__ import annotations

import ast
import builtins
import hashlib
import os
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
}
SCRATCH_NAME_RE = re.compile(
    r"^(?:(?:\.adk_exec_|issue_|bug_|demo_|sample_|stall_|bench_|profile_).*|(?:repro|reproduce|scratch|tmp|temp|debug|_tmp|verify|check|poc|test_repro|pinpoint|bisect)(?:[._\d-].*|$))|.*\.(?:pyc|pyo|bak|orig|rej|swp|coverage|log|out|tmp)$",
    re.IGNORECASE,
)
IDENT_SPLIT_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z]|\b)")

_SWEEP_SECONDARY_PREFIXES = ("benchmark/", "benchmarks/", "examples/", "fixtures/", "docs/")
_SURR_PREFIX = "__symwal_surr__/"
_GUTTER_STMT_RE = re.compile(
    r"^(?:def |async def |class |return\b|raise\b|if |elif |else:|for |async for |while |with |async with |try:|except\b|finally:|match |case |import |from |@|pass\b|break\b|continue\b|assert\b|del\b|yield\b|global\b|nonlocal\b)"
)


def _split_physical_lines(text: str) -> list[str]:
    """Split text strictly on CRLF/LF/CR (preserving `\\x0c`/`\\u2028` inside lines so indices match Python AST lineno)."""
    if not text:
        return []
    if text.endswith("\r\n"):
        text = text[:-2]
    elif text.endswith(("\n", "\r")):
        text = text[:-1]
    return re.split(r"\r\n|\n|\r", text)


def _starts_with_int_bitor(node: ast.expr) -> bool:
    """Return True when an expression starts with an integer bitwise-OR chain (including inside ternary/compare/boolop)."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return (
            isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, int)
            and not isinstance(node.left.value, bool)
        ) or _starts_with_int_bitor(node.left)
    if isinstance(node, ast.IfExp):
        return _starts_with_int_bitor(node.body)
    if isinstance(node, ast.BoolOp) and node.values:
        return _starts_with_int_bitor(node.values[0])
    if isinstance(node, ast.Compare):
        return _starts_with_int_bitor(node.left)
    return False


def _looks_like_dict_literal_slice(text: str, non_empty: list[str], target_start_line: int, first_num: int) -> bool:
    """Return True when sequential `N: ...` lines parse as valid dict entries rather than code gutter lines."""
    # Flush-left gutter with indented code block matching target_start_line is genuine code gutter
    if target_start_line > 0 and first_num == target_start_line and all(
        re.match(r"^\d{1,5}:[ ]{2,}", ln) for ln in non_empty
    ):
        return False
    for candidate in (f"{{\n{text}\n}}", f"{{\n{text}\n"):
        try:
            tree = ast.parse(candidate)
        except SyntaxError:
            continue
        if (
            len(tree.body) == 1
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Dict)
            and tree.body[0].value.keys
        ):
            return True
    return False


def _looks_like_bitwise_expr_slice(text: str, non_empty: list[str], target_start_line: int, first_num: int) -> bool:
    """Return True when sequential `N | ...` lines parse as bitwise OR expressions rather than pipe gutter lines."""
    if target_start_line > 0 and first_num == target_start_line and all(
        re.match(r"^\d{1,5}[ \t]*\|[ ]{2,}", ln) for ln in non_empty
    ):
        return False
    for candidate in (f"[\n{text}\n]", f"(\n{text}\n)"):
        try:
            tree = ast.parse(candidate)
        except SyntaxError:
            continue
        if (
            len(tree.body) == 1
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, (ast.List, ast.Tuple))
            and tree.body[0].value.elts
            and all(_starts_with_int_bitor(el) for el in tree.body[0].value.elts)
        ):
            return True
    return False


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
    pipe_nums: list[int] = []
    for ln in non_empty:
        mp = re.match(r"^[ \t]*(\d{1,5})[ \t]*\|(?:[ \t]|$)", ln.rstrip("\r\n"))
        if not mp:
            pipe_nums = []
            break
        pipe_nums.append(int(mp.group(1)))
    if len(pipe_nums) >= 2 and all(pipe_nums[i] == pipe_nums[i - 1] + 1 for i in range(1, len(pipe_nums))):
        if not _looks_like_bitwise_expr_slice(text, non_empty, target_start_line, pipe_nums[0]):
            return "".join(re.sub(r"^[ \t]*\d{1,5}[ \t]*\| ?", "", ln, count=1) for ln in lines)
        return text
    if len(pipe_nums) == 1 and target_start_line > 0 and pipe_nums[0] == target_start_line:
        body0 = re.sub(r"^[ \t]*\d{1,5}[ \t]*\| ?", "", non_empty[0].rstrip("\r\n"), count=1).lstrip()
        if _GUTTER_STMT_RE.match(body0) and not _looks_like_bitwise_expr_slice(
            text, non_empty, target_start_line, pipe_nums[0]
        ):
            return "".join(re.sub(r"^[ \t]*\d{1,5}[ \t]*\| ?", "", ln, count=1) for ln in lines)
        return text

    colon_nums: list[int] = []
    for ln in non_empty:
        m = re.match(r"^[ \t]*(\d{1,5}):(?: |$)", ln.rstrip("\r\n"))
        if not m:
            colon_nums = []
            break
        colon_nums.append(int(m.group(1)))
    if len(colon_nums) >= 2 and all(colon_nums[i] == colon_nums[i - 1] + 1 for i in range(1, len(colon_nums))):
        if not _looks_like_dict_literal_slice(text, non_empty, target_start_line, colon_nums[0]):
            return "".join(re.sub(r"^[ \t]*\d{1,5}: ?", "", ln, count=1) for ln in lines)
        return text
    if len(colon_nums) == 1 and target_start_line > 0 and colon_nums[0] == target_start_line:
        body0 = re.sub(r"^[ \t]*\d{1,5}: ?", "", non_empty[0].rstrip("\r\n"), count=1).lstrip()
        if _GUTTER_STMT_RE.match(body0) and not _looks_like_dict_literal_slice(
            text, non_empty, target_start_line, colon_nums[0]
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


def _resolve_repo_path(root_resolved: Path, rel_path: str) -> tuple[str, Path] | None:
    """Resolve a repo-relative (possibly `_SURR_PREFIX`-encoded) path safely inside `root_resolved`."""
    rel_clean = rel_path.strip()
    if not rel_clean or "\x00" in rel_clean or Path(rel_clean).is_absolute():
        return None
    try:
        if rel_clean.startswith(_SURR_PREFIX):
            decoded = decode_sqlite_safe_text(rel_clean)
            if decoded != rel_clean:
                if not decoded or "\x00" in decoded or Path(decoded).is_absolute():
                    return None
                dec_target = (root_resolved / decoded).resolve()
                if not dec_target.is_relative_to(root_resolved):
                    return None
                if dec_target.exists():
                    return decoded, dec_target
        target = (root_resolved / rel_clean).resolve()
        if not target.is_relative_to(root_resolved):
            return None
        return rel_clean, target
    except (OSError, ValueError):
        return None


def _compute_span_sha256(repo_root: Path, rel_path: str, start_line: int, end_line: int) -> str:
    if not rel_path or start_line <= 0:
        return ""
    try:
        root_resolved = Path(repo_root).resolve()
        resolved = _resolve_repo_path(root_resolved, rel_path)
        if resolved is None:
            return ""
        _, p = resolved
        if not p.is_file():
            return ""
        lines = _split_physical_lines(p.read_text(encoding="utf-8", errors="replace"))
        if start_line > len(lines):
            return "OUT_OF_RANGE"
        sl = max(1, start_line)
        el = min(len(lines), max(sl, end_line))
        chunk = "\n".join(lines[sl - 1 : el])
        return hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16]
    except (OSError, ValueError):
        return ""


def _parse_anchor_spec(repo_root: Path, anchor_spec: str) -> tuple[str, int, int, str]:
    raw = (anchor_spec or "").strip()
    if not raw:
        return ("", 0, 0, "")
    m = re.match(r"^([^:#]+?)(?:[:#]L?(\d+)(?:-L?(\d+))?)?$", raw)
    if not m:
        return ("", 0, 0, "")
    rel_p = m.group(1).strip().lstrip("/")
    if not rel_p or "\x00" in rel_p:
        return ("", 0, 0, "")
    try:
        root_resolved = Path(repo_root).resolve()
        if rel_p.startswith(_SURR_PREFIX):
            dec_p = decode_sqlite_safe_text(rel_p)
            if dec_p != rel_p:
                if not dec_p or "\x00" in dec_p or Path(dec_p).is_absolute():
                    return ("", 0, 0, "")
                dec_resolved = (root_resolved / dec_p).resolve()
                if not dec_resolved.is_relative_to(root_resolved):
                    return ("", 0, 0, "")
                if dec_resolved.exists() or not (root_resolved / rel_p).exists():
                    rel_p = dec_resolved.relative_to(root_resolved).as_posix()
                else:
                    lit_resolved = (root_resolved / rel_p).resolve()
                    if not lit_resolved.is_relative_to(root_resolved):
                        return ("", 0, 0, "")
                    rel_p = lit_resolved.relative_to(root_resolved).as_posix()
            else:
                resolved = (root_resolved / rel_p).resolve()
                if not resolved.is_relative_to(root_resolved):
                    return ("", 0, 0, "")
                rel_p = resolved.relative_to(root_resolved).as_posix()
        else:
            cand = root_resolved / rel_p
            if rel_p.startswith("workspace/") and not cand.exists():
                rel_p = rel_p[len("workspace/") :]
                cand = root_resolved / rel_p
            resolved = cand.resolve()
            if not resolved.is_relative_to(root_resolved):
                return ("", 0, 0, "")
            rel_p = resolved.relative_to(root_resolved).as_posix()
    except (OSError, ValueError):
        return ("", 0, 0, "")
    if not rel_p or rel_p == ".":
        return ("", 0, 0, "")
    db_rel_p = sqlite_safe_text(rel_p)
    s_ln = int(m.group(2)) if m.group(2) else 0
    e_ln = int(m.group(3)) if m.group(3) else s_ln
    if s_ln > 0 and e_ln < s_ln:
        e_ln = s_ln
    sh = _compute_span_sha256(root_resolved, db_rel_p, s_ln, e_ln) if s_ln > 0 else ""
    return (db_rel_p, s_ln, e_ln, sh)


def _hash_file_span(repo_root: Path, rel: str, s_ln: int, e_ln: int) -> str:
    if not rel:
        return ""
    try:
        root_resolved = Path(repo_root).resolve()
        resolved = _resolve_repo_path(root_resolved, rel)
        if resolved is None:
            return ""
        _, p = resolved
        if not p.is_file():
            return ""
        lines = _split_physical_lines(p.read_text(encoding="utf-8", errors="replace"))
        s_idx = max(0, s_ln - 1)
        e_idx = min(len(lines), e_ln) if e_ln > 0 else len(lines)
        chunk = "\n".join(lines[s_idx:e_idx])
        return hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16]
    except (OSError, ValueError):
        return ""


def _is_secondary_sweep_entry(entry: str) -> bool:
    rel = str(entry or "").partition(":")[0].strip().lstrip("./")
    return rel.startswith(_SWEEP_SECONDARY_PREFIXES)


def _strip_span_key(entry: str) -> str:
    head = str(entry or "").partition(" | ")[0].strip()
    m = re.match(r"^(.+?:\d+(?:-\d+)?)(?=\s|$)", head)
    if m:
        return m.group(1).strip()
    return head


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


def span_key_filepath(span_key: str) -> str:
    """Extract the filepath prefix from `<filepath>[:<start>[-<end>]]`, preserving colons inside filenames."""
    s = str(span_key or "").strip()
    m = re.match(r"^(.*):\d+(?:-\d+)?$", s)
    return m.group(1) if m else s


def sqlite_safe_text(s: str) -> str:
    """Return `s` unchanged if valid UTF-8 and not prefixed with `_SURR_PREFIX`; otherwise injectively encode raw OS bytes into colon-free reversible ASCII-safe text."""
    if not s.startswith(_SURR_PREFIX):
        try:
            s.encode("utf-8")
            return s
        except UnicodeEncodeError:
            pass
    raw = os.fsencode(s)
    parts: list[str] = []
    for b in raw:
        if 0x20 <= b <= 0x7E and b not in (0x25, 0x3A):
            parts.append(chr(b))
        else:
            parts.append(f"%{b:02X}")
    return _SURR_PREFIX + "".join(parts)


def decode_sqlite_safe_text(s: str) -> str:
    """Reverse `sqlite_safe_text` encoding back to OS path text; fall back to `s` if malformed."""
    if not s.startswith(_SURR_PREFIX):
        return s
    body = s[len(_SURR_PREFIX) :]
    buf = bytearray()
    i = 0
    n = len(body)
    try:
        while i < n:
            ch = body[i]
            if ch == "%":
                if i + 2 >= n:
                    return s
                hex2 = body[i + 1 : i + 3]
                if not all(c in "0123456789abcdefABCDEF" for c in hex2):
                    return s
                buf.append(int(hex2, 16))
                i += 3
            else:
                buf.extend(ch.encode("utf-8"))
                i += 1
        return os.fsdecode(bytes(buf))
    except (ValueError, UnicodeEncodeError):
        return s
