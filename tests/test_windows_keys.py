"""Windows console key reading, driven by a scripted ``msvcrt``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from termflow.tui import Key, MenuBuilder, MenuItem, keys, read_key

if TYPE_CHECKING:
    from collections.abc import Callable


class FakeConsole:
    """Console input where each character arrives at a scripted time."""

    def __init__(self, chars: str, arrivals: dict[int, float]) -> None:
        self._pending = [(arrivals.get(i, 0.0), char) for i, char in enumerate(chars)]
        self.now = 0.0

    @property
    def leftover(self) -> str:
        return "".join(char for _, char in self._pending)

    def kbhit(self) -> bool:
        return bool(self._pending) and self.now >= self._pending[0][0]

    def getwch(self) -> str:
        assert self._pending, "getwch would block forever"
        arrival, char = self._pending.pop(0)
        self.now = max(self.now, arrival)
        return char

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def console(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FakeConsole]:
    def install(chars: str, arrivals: dict[int, float] | None = None) -> FakeConsole:
        fake = FakeConsole(chars, arrivals or {})
        monkeypatch.setattr(keys, "_HAS_MSVCRT", True)
        monkeypatch.setattr(
            keys, "msvcrt", SimpleNamespace(kbhit=fake.kbhit, getwch=fake.getwch), raising=False
        )
        monkeypatch.setattr(
            keys, "time", SimpleNamespace(monotonic=fake.monotonic, sleep=fake.sleep)
        )
        return fake

    return install


@pytest.mark.parametrize(
    ("chars", "expected"),
    [
        ("\xe0P", Key.DOWN),
        ("\x00G", Key.HOME),
        ("\x1b[B", Key.DOWN),
        ("\x1b[3~", Key.DELETE),
        ("\x1bOA", Key.UP),
        ("\x1b", Key.ESCAPE),
        ("\x1b\x1b", Key.ESCAPE),
        ("\r", Key.ENTER),
        ("a", "a"),
    ],
)
def test_decodes_one_key(console: Callable[..., FakeConsole], chars: str, expected: str) -> None:
    fake = console(chars)
    assert read_key() == expected
    assert fake.leftover == ""


@pytest.mark.parametrize(
    "ignored",
    [
        "\x1b[I",  # focus in
        "\x1b[<0;12;34M",  # SGR mouse
        "\x1bx",  # Alt+x
        "\x1b\x1b[B",  # Alt+Down
        "\x1b\x1bOB",
        "\xe0\x01",
        "\x1b\xe0P",  # ESC-prefixed scan codes
        "\x1b\x00G",
        "\x1b[" + "1" * (keys._MAX_WINDOWS_ESCAPE_TAIL - 1),  # length cap
    ],
)
def test_swallows_unknown_sequence_whole(console: Callable[..., FakeConsole], ignored: str) -> None:
    fake = console(ignored + "q")
    assert read_key() == "q"
    assert fake.leftover == ""


def test_truncated_sequence_is_swallowed(console: Callable[..., FakeConsole]) -> None:
    console("\x1b[")
    assert read_key(timeout=0.05) == ""


def test_escape_timeout_joins_split_sequence(console: Callable[..., FakeConsole]) -> None:
    fake = console("\x1b[B", {1: 0.03, 2: 0.06})
    assert read_key(escape_timeout=0.05) == Key.DOWN
    assert fake.leftover == ""


def test_key_after_escape_timeout_is_separate(console: Callable[..., FakeConsole]) -> None:
    console("\x1bq", {1: 0.5})
    assert [read_key(), read_key()] == [Key.ESCAPE, "q"]


def test_timeout_without_input(console: Callable[..., FakeConsole]) -> None:
    fake = console("a", {0: 1.0})
    assert read_key(timeout=0.05) == ""
    assert fake.leftover == "a"


def test_vt_arrow_moves_menu_selection(console: Callable[..., FakeConsole]) -> None:
    fake = console("\x1b[B\r")
    result = MenuBuilder("Pick").items([MenuItem("First"), MenuItem("Second")]).build().run()
    assert not result.cancelled
    assert result.item is not None
    assert result.item.label == "Second"
    assert fake.leftover == ""
