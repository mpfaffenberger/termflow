# Changelog

All notable changes to termflow will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Colors no longer garble terminals without truecolor support, such as macOS
  Terminal.app. Those terminals read each number of `ESC[38;2;R;G;Bm` as its
  own SGR code, so RGB components like 104 or 106 painted bright blue or cyan
  backgrounds behind code blocks. `fg_color` / `bg_color` now emit the nearest
  256-color code unless the terminal advertises truecolor, and `Highlighter`
  picks its Pygments formatter the same way.
- `read_key` decodes VT escape sequences on Windows consoles with VT input
  enabled. An arrow key such as `ESC[B` used to read as Escape, closing menus
  and leaving `[B` in the input. `escape_timeout` now applies on Windows too.

### Added

- `detect_color_mode`, `get_color_mode` and `set_color_mode` in
  `termflow.ansi`. Detection follows Rich's rule for the common cases:
  truecolor when `COLORTERM` is `truecolor` or `24bit`, or on Windows;
  256 colors otherwise. Terminals with fewer than 256 colors or `TERM=dumb`
  are not distinguished (termflow has no plain-text mode yet).
  `set_color_mode` lets applications that already know the terminal's
  capabilities pass them on.
- `rgb_to_ansi256` for mapping an RGB color to the nearest xterm 256-color
  index.

### Changed

- `Highlighter`'s `true_color` argument now defaults to `None`, meaning follow
  the detected color mode; highlighters created that way pick up later
  `set_color_mode` calls. Passing `True` or `False` behaves as before.

## [1.1.0] - 2026-12-15

### Added

- `pi_light` palette, close to the light theme of the `pi` coding agent.

### Fixed

- `ScreenBuffer` measures grapheme clusters, so a ZWJ emoji sequence, a flag or
  a base letter with combining marks fills the cells terminals draw it in.
  Requires `wcwidth>=0.3`.

## [1.0.0] - 2026-10-02

### Added

- **Live mode** (`termflow.live`): a real-time, multi-window terminal app
  framework. `LiveApp` runs a fixed-rate frame loop with `Window`s, Tab focus
  cycling, `hsplit` / `vsplit` layouts, and a status bar.
- `ScreenBuffer` / `Region`: a truecolor cell grid with clipped drawing,
  boxes, wide-character handling, and ANSI ingest (SGR 16/256/truecolor; OSC
  hyperlinks skipped), so termflow-rendered markdown can be drawn into windows.
- `render_diff`: sends only changed cells (one cursor move per dirty row span,
  minimal SGR deltas), wrapped in synchronized output (DEC 2026). Pixel spans
  get a specialized encoder that picks `▀`, `▄`, or a space for whichever
  needs the fewest color changes. Uniform text runs are written as whole slices.
- `PixelSurface` / `PixelWidget`: RGB framebuffers drawn as `▀` half-blocks,
  with two pixels per cell. `FramebufferView` scales frames pushed by external
  engines.
- `MarkdownView` (scrollable, can stream in at a set rate) and `TextLog`
  (thread-safe and file-like, so `Renderer(output=log)` works).
- Real-time input with key press/release events and held-key state
  (`KeyEvent`, `KeyState`). Windows reads native console records
  (`ReadConsoleInputW`), which carry true key-up in Windows Terminal and
  conhost. POSIX negotiates the kitty keyboard protocol and falls back to
  autorepeat-based holds elsewhere.
- `tf --doom` / `python -m termflow.live.demos.doom`: a pure-Python textured
  raycaster with demons, shooting, and a minimap. It runs next to a streaming
  markdown briefing and an event log, at about 30 fps in Windows Terminal.
- `tf --doom-shareware` / `python -m termflow.live.demos.doom_wasm [--wad ...]`:
  the real DOOM via [doom.wasm](https://github.com/jacobenget/doom.wasm) on
  wasmtime (new optional extra: `termflow-md[doom]`). The GPL-2.0 engine is not
  bundled. It is downloaded on first use, verified against a pinned SHA-256,
  and cached per user. Custom WADs are supported.
- DOOM sound on Windows, even though doom.wasm has no audio output. Effect
  starts are read from Doom's `S_sfx` table in linear memory, polled from the
  `timeInMilliseconds` import that runs right after each tic. The current song
  is read from `S_music`. Samples come from the WAD: DMX PCM is mixed into
  `waveOut`, and MUS is converted to MIDI for the system synth
  (`termflow.live._winmm`, ctypes only). Use `--no-sound` to disable it.
- `FramebufferView(aspect=...)` letterboxes frames to a display aspect ratio.
  `PixelSurface.blit_scaled` accepts a destination rectangle and ignores the
  high byte, so ARGB sources work unchanged.
- `KeyState.held` / `KeyState.pressed` for widgets that forward key state to
  an engine (taps released within one frame still count as presses).
- `LiveApp(hints=...)` customizes the status-bar key hints.

### Changed

- Version 1.0.0. termflow now includes a full TUI runtime alongside the
  streaming renderer. Existing `termflow.tui` and rendering APIs are
  unchanged.
- In live mode the focused widget sees each key press before the app does. A
  widget that returns True from `on_key` for Tab keeps it (DOOM's automap),
  so Tab no longer cycles focus away from it.

## [0.11.0] - 2026-09-30

### Added

- `AgentHistory`, `HistoryBuffer`, and `AgentHistoryViewer` in `termflow.tui`:
  independent, thread-safe output sinks and a live, swappable agent transcript
  viewer. Tab / arrow keys switch agents while preserving per-agent scroll and
  follow state; hidden agents continue collecting output. Buffers work with
  `Renderer(output=...)`, and host key handlers can inspect the selected agent.
- Headless tests covering concurrent output, switching, live updates, resize,
  and terminal restoration. Agent steering and lifecycle management remain
  the host application's responsibility.

## [0.10.0] - 2026-09-26

### Added

- Word wrapping for paragraphs, headings (H1/H2 underlines span the widest
  wrapped line), list items (hanging indent under the text), and `<think>`
  blocks. Previously only tables and block quotes wrapped; everything else
  was left to the terminal, which splits words mid-way.
- Long code lines hard-wrap at the width with a `↪` continuation marker,
  keeping syntax highlighting across the break (`wrap_code_line`,
  `CODE_CONTINUATION`). The OSC 52 copy still contains the original lines.
- Live width: a `Renderer` created without `width` re-checks the terminal
  size for every block, so output after a resize fits. New `max_width`
  argument; `set_width(None)` switches back to live width. Code blocks keep
  the width they started with, so a resize can't break their borders.
- `Pager(reflow=...)` / `PagerBuilder.reflow()` re-render content whenever
  the width changes, keeping the reader's relative position.
  `PagerBuilder.markdown()` builds on this to show markdown that re-wraps on
  every resize.
- `tf --pager` / `-p`: view a file or piped stdin in the reflowing pager
  (falls back to plain output when stdout isn't a terminal).
- `render_markdown_lines()`: render a document to display lines at a fixed
  width with no side effects.
- `wrap_ansi(..., break_words=True)` for exact-width splitting that keeps
  whitespace (used for code).

### Changed

- The package version is now defined once, in `termflow/__init__.py`
  (`termflow.__version__` had been stuck at 0.3.0).
- The CLI follows the terminal width (and resizes) unless `--width` or
  `width` in the config is set; `max_width` still caps it.
- `RenderFeatures.wrap_text`, which existed but did nothing, now turns all
  of the wrapping above on or off.
- Block-quote width is now based on the actual margin width (2 columns per
  level) instead of an assumed 3.
- Internal: inline formatting moved to `termflow.render.inline`
  (`format_inline`), and the whole-document helpers to
  `termflow.render.document`. Both are re-exported from `termflow.render` as
  before. OSC 52 generation is now `termflow.ansi.make_clipboard_copy`.

### Fixed

- `wrap_ansi` no longer leaves a trailing space at wrap points.
- "Off" codes (`22`, `24`, `39`, …) now cancel the styles they end instead of
  being re-applied on the next line.
- Truecolor codes with a `0` component (e.g. pure red `38;2;255;0;0`) are no
  longer mistaken for a reset, in `wrap_ansi` and `truncate_ansi`.
- OSC 8 hyperlinks are closed at the end of a wrapped line and reopened on
  the next, so the second half of a link stays clickable.

## [0.9.3] - 2026-09-24

### Changed

- Support Python 3.10: `requires-python` lowered to `>=3.10`, CI now
  tests 3.10 through 3.13.
- Config loading uses `tomli` as the TOML parser on Python 3.10
  (`tomllib` on 3.11+).

## [0.9.2] - 2026-09-11

### Fixed

- Preserve default-aligned Markdown table columns so subsequent center/right
  alignment settings apply to the correct columns.
- Keep wide characters within the terminal-cell budget when clipping pane text.

- `two_columns` now clamps the **left** pane to its column budget, the
  same way it already clamped the right. Previously an overlong master
  line overran `left_width`, collapsed the padding to zero, and bled
  through the divider into the detail pane — visible in split-pane
  menus (e.g. `/prune`) whose rows aren't pre-truncated by the caller.

## [0.9.0] - 2026-08-24

### Added

- `termflow.tui.completion` -- a minimal, duck-typed completion
  protocol shaped like the prompt_toolkit subset real completers use:
  `Document` (text + cursor slicing, `get_word_before_cursor`),
  `Completion` (relative non-positive `start_position`), `Completer`,
  `CompleteEvent`, and `merge_completers`. Migrating a prompt_toolkit
  completer is an import swap; foreign completer objects keep working
  via duck typing.

## [0.8.0] - 2026-08-24

### Added

- `termflow.tui.pager` -- `Pager` / `PagerBuilder` / `PagerResult`: a
  scrollable read-only text viewer following the same injectable,
  headless-testable contract as `Menu` and `TextInput`. Line and
  viewport scrolling (arrows, `j`/`k`, PageUp/PageDown, `b`/`f`/Space,
  half-page `d`/`u`, `g`/`G`/Home/End), a Top/Bot/percent position
  indicator, ANSI-safe width truncation on every painted line, resize
  repaints via the poll heartbeat, and custom `on_key` handlers that
  can end the run with a `PagerResult(key=...)` for caller-side
  composition.

## [0.7.0] - 2026-08-24

### Added

- Inline rendering mode for `Menu` (`MenuBuilder.inline()`): paints at
  the current cursor position inquirer-style and repaints in place via
  cursor-up, leaving the transcript above untouched -- for approval
  prompts and other flows that must not own the whole screen. Raw mode
  is applied without the alternate screen; the final frame scrolls
  into history on exit.

## [0.6.0] - 2026-08-24

### Added

- `termflow.tui.layout` -- responsive split-pane composition for
  master-detail TUIs. `split_frame(left, right, width=..., focus=...)`
  renders panes side by side on wide terminals and only the focused
  pane at full width below `COLLAPSE_BELOW` (76) columns, enabling
  two-phase pick-then-detail flows on phone-sized terminals.
  `truncate` and `two_columns` are now public here (re-exported for
  compatibility from `termflow.tui.menu`).
- `Menu` collapses its preview pane on narrow terminals: the list
  takes the full width, and resizes across the threshold toggle the
  preview live.

## [0.5.1] - 2026-08-23

### Fixed

- One column of right padding in `Menu` and `TextInput` frames.
  Full-width lines armed xterm's deferred-wrap state, where the
  trailing clear-to-EOL erased the just-written final character
  (`tok` -> `to`). Frames now stop one column short of the edge.

## [0.5.0] - 2026-08-23

### Added

- Terminal-resize detection for all TUI widgets. `read_key` accepts a
  `timeout` (returns `""` when it elapses; EOF still reads as Escape),
  and `Menu`/`TextInput` key waits now tick every `RESIZE_POLL_S`
  (0.25s) to recheck the terminal size, repainting immediately on
  change -- no keypress needed. Signal-free, so it works from worker
  threads and on Windows (`msvcrt.kbhit` polling). Injected test key
  sources are unaffected; scripted `""` keys simulate idle ticks.

## [0.4.0] - 2026-08-23

### Added

- `termflow.tui.textinput` — a single-line text input widget
  (`TextInput` / `TextInputBuilder` / `TextInputResult`) matching the
  `Menu` contract: injectable key source, output stream, and terminal
  size for fully headless testing. Supports cursor movement (arrows,
  Home/End, Ctrl+A/E/B/F), deletion (Backspace, Delete, Ctrl+U/K/W
  with word-wise kill), placeholder text, masked entry for secrets,
  commit-time validation with inline error display, horizontal
  scrolling that keeps the cursor visible for values wider than the
  terminal (wcwidth-aware), and custom `on_key` handlers whose results
  carry the triggering key so callers can compose multi-field forms.
  Every painted line is width-clamped by construction.

## [0.3.0] - 2026-08-23

### Added

- `termflow.diff` — unified-diff parsing and theme-aware ANSI
  rendering. `parse_diff`/`classify_line`/`detect_language` handle
  structure, `DiffRenderer` renders blocks with syntax-highlighted
  tokens over addition/deletion backgrounds, and `DiffStream` renders
  incrementally as chunks arrive (language re-sniffed per file header,
  so multi-file diffs switch highlighting mid-stream). `DiffTheme`
  carries the colors: background hexes, marker brightness, and
  optional per-line-type foreground tints (also adopted from a
  highlighter's `diff_line_tints` attribute, letting themed
  highlighters carry their own diff accents). Convenience:
  `render_diff()` and the `brighten_hex()` color helper.

## [0.2.6] - 2026-08-22

### Changed

- `Menu` page size now defaults to auto-fit: with no explicit
  `page_size`, the list fills the available terminal height (fixed
  overhead for title/search/footer). An explicit `page_size` is
  honored unchanged.

## [0.2.5] - 2026-08-22

### Fixed

- Menu frames taller than the terminal (e.g. a tall preview pane) no
  longer push the title and list rows into scrollback, which rendered
  as a blank left column next to a floating preview. The body is now
  clamped to the terminal height; the footer stays visible and the
  preview tail is clipped.

## [0.2.4] - 2026-08-22

### Added

- `RenderStyle.from_palette()` — derive rendering accents from a
  terminal palette's ANSI slots (Palette object or plain dict), so
  menus and markdown output stay on-theme when the app has remapped
  terminal colors via OSC instead of using the hardcoded defaults.

## [0.2.3] - 2026-08-22

### Added

- `termflow.tui.terminal_session()` — refcounted, thread-safe context
  manager holding raw mode + ONE alternate screen across multiple TUI
  components. Chained menu flows (a picker opening sub-pickers) run each
  menu with `alt_screen=False` inside a session and never flash the
  primary screen between menus. Nested sessions share the outermost one.

## [0.2.2] - 2026-08-22

### Fixed

- `read_key` now reads straight from the file descriptor with `os.read`
  on POSIX ttys. The previous `stream.read(1)` + `select()` combination
  was a trap: `TextIOWrapper` slurped a whole escape-sequence burst into
  its internal buffer while returning one char, `select()` then reported
  nothing pending, and every arrow key parsed as a lone ESC — cancelling
  the menu. Includes UTF-8 multibyte handling and a buffered-stream
  fallback for tests.

## [0.2.1] - 2026-08-22

### Added

- `Menu` / `MenuBuilder` grew the hooks real-world pickers need
  (driven by porting Code Puppy's TUI menus):
  - `.on_key(key, handler)` — custom action keys (pin/clone/delete
    patterns); handlers receive the live `Menu` + highlighted item and
    either exit with a `MenuResult` or mutate state and repaint.
  - `.initial_index(i)` — open with the cursor on the current selection.
  - `.list_width(n)` — fixed left-column width for preview layouts.
  - `.filter_fn(matches)` — custom search matching (fuzzy filters).
  - `Menu.replace_items()`, `Menu.clear_search()`, `Menu.page_up()`,
    `Menu.page_down()`, `Menu.highlighted` — public state surface for
    key handlers.

## [0.2.0] - 2026-08-22

### Added

- `termflow.stream` — steady-rate smooth streaming (ported from Code Puppy):
  - `SteadyDrainer`: adaptive-rate drain engine that buffers bursty producer
    output (LLM token streams) and releases it smoothly via a background
    asyncio task, with pause/abort/close semantics and an injectable
    `is_paused` hook.
  - `StreamSmoother`: plain-text smoother emitting through a callback.
  - `SmoothWriter`: file-like proxy that types pre-rendered ANSI text out
    one visible character at a time, keeping escape sequences atomic.
  - `split_by_visible`: ANSI-aware visible-budget string splitting.
- `termflow.themes` — terminal-level theming:
  - `TerminalPalette` model plus 14 bundled palettes (Catppuccin Mocha/Latte,
    Tokyo Night, Green Screen, Deep Black, Solarized Light, GitHub Light,
    Rose Pine Dawn, Ocean, Forest, Sunset, Vaporwave, Purple Puppy,
    Bubblegum Pink).
  - OSC 4/10/11 palette engine (`apply_palette`, `reset_palette`) with
    best-effort terminal restore at process exit.
  - `TerminalPalette.to_render_style()` bridge deriving a markdown
    `RenderStyle` from a palette.
- `termflow.tui` — dependency-free terminal UI toolkit (no curses, no
  prompt_toolkit):
  - `raw_mode` / `alt_screen` context managers and cursor helpers.
  - `read_key` / `parse_key` keyboard input with full escape-sequence
    parsing (arrows, paging, ctrl-keys) and a Windows `msvcrt` path.
  - `Menu` / `MenuBuilder`: declarative interactive menus with search
    filtering, pagination, multi-select, disabled rows, preview pane,
    highlight callbacks, and fully injectable I/O for testing.

### Changed

- Rewrote the README: corrected package name in install instructions
  (`termflow-md`), fixed repository URLs, documented the new `stream`,
  `themes`, and `tui` subsystems.

## [0.1.11] - 2026-04-18

### Fixed

- `wrap_ansi` now wraps at word boundaries instead of chopping words
  mid-character. A word is only character-wrapped when it is, by itself,
  longer than the available width. This fixes ugly cell wrapping in
  tables (e.g. "bananas" no longer becomes "bana / nas").

## [0.1.10] - 2026-04-18

### Fixed

- Tables now respect the terminal width by default — borders no longer wrap
  past the terminal edge. Column widths are capped proportionally and cell
  content wraps inside the cell instead. `TERMFLOW_MAX_TABLE_WIDTH` still
  works as an optional tighter cap.

## [0.1.3] - 2025-05-25

### Fixed

- Inline code in tables now renders without literal backticks (just styled content)

## [0.1.0] - 2025-01-XX

### Added

- Initial release of termflow 🌊
- Streaming markdown parser with event-based architecture
- Terminal renderer with ANSI true-color (24-bit) support
- Syntax highlighting via Pygments (100+ languages supported)
- CLI tool (`tf`) with streaming support
- Configuration via TOML files

#### Markdown Support

- **Headings** (H1-H6) with distinct visual styles
  - H1: Centered, bold, bright color with double-line underline
  - H2: Bold, bright color with underline
  - H3-H6: Progressively subtle styling
- **Code blocks** with:
  - Unicode box drawing borders (╭╮╰╯│─)
  - Language labels
  - Syntax highlighting
  - OSC 52 clipboard integration
- **Inline code** with background highlighting
- **Text formatting**: bold, italic, underline, strikethrough
- **Lists**:
  - Bullet lists with cycling bullets (• ◦ ▪ ▫ ▸ ▹)
  - Ordered lists with multiple styles (1. a) i. A))
  - Nested lists with proper indentation
- **Tables** with Unicode box drawing borders
- **Block quotes** with vertical bar prefix
- **Think blocks** for LLM chain-of-thought (`<think>...</think>`)
- **Horizontal rules**
- **Links** with OSC 8 hyperlink support
- **Images** (displayed as alt text with 🖼 icon)
- **Footnotes**

#### CLI Features

- `tf <file>` - Render markdown file
- `cat file.md | tf` - Pipe markdown input
- `-w, --width` - Set terminal width
- `--style` - Choose color preset (default, dracula, nord, gruvbox)
- `--syntax-style` - Choose Pygments syntax style
- `--no-clipboard` - Disable OSC 52 clipboard
- `--no-hyperlinks` - Disable OSC 8 links
- `--no-pretty` - Disable decorative borders
- `--list-syntax-styles` - List available syntax styles

#### Configuration

- TOML configuration file support
- Search order: `$TERMFLOW_CONFIG` → `~/.config/termflow/config.toml` → `~/.termflow.toml`
- Customizable colors, features, and syntax style

#### Style Presets

- **default**: Soft, readable colors for dark backgrounds
- **dracula**: Purple-tinted dark theme
- **nord**: Arctic, bluish color scheme
- **gruvbox**: Warm, retro color scheme

[Unreleased]: https://github.com/username/termflow/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/username/termflow/releases/tag/v0.1.0
