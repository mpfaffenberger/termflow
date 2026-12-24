"""Keyboard input for TUI components.

Keys are plain strings: printable characters come through as themselves
(``"a"``, ``"?"``, ``" "``), everything else as a named constant from
:class:`Key` (``Key.UP``, ``Key.ENTER``, ``"ctrl-c"``...).

The escape-sequence parsing (:func:`parse_key`) is pure and testable;
:func:`read_key` layers blocking I/O on top (POSIX ``select``-based
escape disambiguation, ``msvcrt`` on Windows).
"""

from __future__ import annotations

import os
import re
import sys
import time
from typing import IO

try:  # POSIX
    import select

    _HAS_SELECT = True
except ImportError:  # pragma: no cover - unlikely
    _HAS_SELECT = False

try:  # Windows
    import msvcrt  # type: ignore[import-not-found]

    _HAS_MSVCRT = True
except ImportError:
    _HAS_MSVCRT = False


class Key:
    """Named keys returned by :func:`read_key` / :func:`parse_key`."""

    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    ENTER = "enter"
    ESCAPE = "escape"
    BACKSPACE = "backspace"
    DELETE = "delete"
    TAB = "tab"
    HOME = "home"
    END = "end"
    PAGE_UP = "page-up"
    PAGE_DOWN = "page-down"


#: CSI / SS3 escape-sequence tails -> key names.
_ESCAPE_SEQUENCES: dict[str, str] = {
    "[A": Key.UP,
    "[B": Key.DOWN,
    "[C": Key.RIGHT,
    "[D": Key.LEFT,
    "[H": Key.HOME,
    "[F": Key.END,
    "[1~": Key.HOME,
    "[3~": Key.DELETE,
    "[4~": Key.END,
    "[5~": Key.PAGE_UP,
    "[6~": Key.PAGE_DOWN,
    "OA": Key.UP,
    "OB": Key.DOWN,
    "OC": Key.RIGHT,
    "OD": Key.LEFT,
    "OH": Key.HOME,
    "OF": Key.END,
}

#: Windows ``msvcrt`` two-byte scan codes -> key names.
_WINDOWS_SCAN_CODES: dict[str, str] = {
    "H": Key.UP,
    "P": Key.DOWN,
    "K": Key.LEFT,
    "M": Key.RIGHT,
    "G": Key.HOME,
    "O": Key.END,
    "I": Key.PAGE_UP,
    "Q": Key.PAGE_DOWN,
    "S": Key.DELETE,
}

#: A whole CSI, SS3, scan-code or Alt+key tail, including any extra leading ESCs.
_COMPLETE_ESCAPE_TAIL = re.compile(
    r"\x1b*(?:\[[^@-~]*[@-~]|[O\x00\xe0].|[^\x1b\[O\x00\xe0])", re.DOTALL
)
_MAX_WINDOWS_ESCAPE_TAIL = 32


def parse_key(char: str, escape_tail: str = "") -> str | None:
    """Translate a raw character (plus any escape tail) into a key name.

    Args:
        char: The first character read.
        escape_tail: Characters read after a leading ESC.

    Returns:
        A key name, a printable character, or None for unrecognized
        escape sequences (which callers should swallow).
    """
    if char == "\x1b":
        if not escape_tail:
            return Key.ESCAPE
        return _ESCAPE_SEQUENCES.get(escape_tail)
    if char in ("\r", "\n"):
        return Key.ENTER
    if char in ("\x7f", "\x08"):
        return Key.BACKSPACE
    if char == "\t":
        return Key.TAB
    if char < " ":
        # Remaining C0 control chars: ctrl-a .. ctrl-z and friends.
        code = ord(char)
        if 1 <= code <= 26:
            return f"ctrl-{chr(code + 96)}"
        return None
    return char


def _fileno(stream: IO[str]) -> int | None:
    try:
        return stream.fileno()
    except Exception:
        return None


def _utf8_expected_len(first: int) -> int:
    if first >> 5 == 0b110:
        return 2
    if first >> 4 == 0b1110:
        return 3
    if first >> 3 == 0b11110:
        return 4
    return 1


def _read_char_fd(fd: int, timeout: float | None = None) -> str | None:
    """Read one character (possibly multibyte UTF-8) straight from the fd.

    Returns ``None`` when ``timeout`` elapses with no input, and ``""``
    on EOF -- callers need to tell those apart (a timeout means "poll
    again", EOF means "the terminal went away").

    Bypasses Python's buffered text stream entirely: mixing
    ``stream.read(1)`` with ``select()`` on the fd is a trap, because the
    TextIOWrapper slurps a whole escape-sequence burst into its internal
    buffer while returning a single char -- after which ``select`` swears
    nothing is pending and an arrow key looks like a lone ESC.
    """
    if timeout is not None and not select.select([fd], [], [], timeout)[0]:
        return None
    data = os.read(fd, 1)
    if not data:
        return ""
    need = _utf8_expected_len(data[0])
    while len(data) < need and select.select([fd], [], [], 0.01)[0]:
        more = os.read(fd, 1)
        if not more:
            break
        data += more
    return data.decode("utf-8", errors="replace")


def _read_escape_tail_fd(fd: int, timeout: float) -> str:
    """Read the remainder of an escape sequence, if any bytes are pending.

    Escape sequences arrive as a burst; a lone ESC keypress does not.
    """
    tail = ""
    while True:
        ch = _read_char_fd(fd, timeout)
        if not ch:
            break
        tail += ch
        # CSI sequences end with an alphabetic char or '~'.
        if tail[-1].isalpha() or tail[-1] == "~":
            break
        if len(tail) > 8:  # Defensive: never loop on garbage.
            break
    return tail


def _wait_for_key_windows(timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not msvcrt.kbhit():  # type: ignore[attr-defined]
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def _read_escape_tail_windows(timeout: float) -> str:
    """Read the rest of a VT sequence, which consoles with VT input enabled send for keys."""
    tail = ""
    while (
        len(tail) < _MAX_WINDOWS_ESCAPE_TAIL
        and not _COMPLETE_ESCAPE_TAIL.fullmatch(tail)
        and _wait_for_key_windows(timeout)
    ):
        tail += msvcrt.getwch()  # type: ignore[attr-defined]
    return tail


def _read_key_windows(escape_timeout: float, timeout: float | None = None) -> str | None:
    if timeout is not None and not _wait_for_key_windows(timeout):
        return ""
    ch = msvcrt.getwch()  # type: ignore[attr-defined]
    if ch in ("\x00", "\xe0"):
        return _WINDOWS_SCAN_CODES.get(msvcrt.getwch())  # type: ignore[attr-defined]
    tail = _read_escape_tail_windows(escape_timeout) if ch == "\x1b" else ""
    if not tail.strip("\x1b"):  # Only queued Escape presses, no sequence.
        tail = ""
    return parse_key(ch, tail)


def read_key(
    stream: IO[str] | None = None,
    escape_timeout: float = 0.02,
    timeout: float | None = None,
) -> str:
    """Block until a key is pressed and return its name.

    Unrecognized escape sequences are swallowed and the read retries,
    so callers always get something meaningful back.

    When ``timeout`` is given and no key arrives in time, returns ``""``
    so callers can interleave polling work (terminal-resize detection)
    with key waits. EOF still reads as :data:`Key.ESCAPE`.
    """
    stream = stream if stream is not None else sys.stdin
    fd = _fileno(stream) if _HAS_SELECT else None
    while True:
        if _HAS_MSVCRT and stream is sys.stdin:
            key = _read_key_windows(escape_timeout, timeout)
            if key == "" and timeout is not None:
                return ""
        elif fd is not None:
            char = _read_char_fd(fd, timeout)
            if char is None:
                return ""  # timed out; caller may poll and retry
            if not char:
                return Key.ESCAPE  # EOF: treat as cancel.
            tail = _read_escape_tail_fd(fd, escape_timeout) if char == "\x1b" else ""
            key = parse_key(char, tail)
        else:
            # Buffered fallback (StringIO and friends): no fd to select on,
            # so a bare ESC is taken at face value.
            char = stream.read(1)
            if not char:
                return Key.ESCAPE  # EOF: treat as cancel.
            key = parse_key(char)
        if key is not None:
            return key
