"""
Look of the app: light gray (or another palette), thick borders, plain centred
lowercase text.
"""

# ---------------------------------------------------------------------------
# THEME
#
#   All colors, fonts and sizes of the GUI live here. Colors come as a
#   Palette (GRAY for the quarter-car app, BLUE for the half-car app,
#   GREEN for the full-car app).
#   Sizes are in "design pixels" at 100 % display scaling; Theme.px() scales
#   them for high-DPI Windows screens so the layout looks the same everywhere.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 1. IMPORTS
# ---------------------------------------------------------------------------

import sys
import tkinter.font as tkfont
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# 2. COLORS
#
#   A Palette is one complete set of GUI colors. Every widget reads its
#   colors from theme.colors when it is built, so a whole app changes look
#   by handing a different palette to Theme.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Palette:
    """All colors of the GUI (Tk color strings)."""

    background: str          # window and panels
    border: str

    ink: str
    ink_secondary: str
    ink_muted: str

    field: str               # entry boxes
    field_invalid: str

    hover: str
    selected: str            # selected road card
    active: str              # selected toggle (dark fill, light text)
    active_text: str

    passed: str              # text color for a passed limit (with a check mark)
    failed: str              # text color for a failed limit (with a cross)
    progress: str

    tooltip: str             # face of the hover box on the plots


# Light gray with black borders (the quarter-car app)
GRAY = Palette(
    background="#d9d9d9",
    border="#000000",
    ink="#111111",
    ink_secondary="#4a4a48",
    ink_muted="#6e6d69",
    field="#f4f4f2",
    field_invalid="#f3c4bd",
    hover="#cbcbcb",
    selected="#b3b3b3",
    active="#111111",
    active_text="#f4f4f2",
    passed="#006300",
    failed="#b3261e",
    progress="#4a4a48",
    tooltip="#fcfcfb",
)

# Light blue with navy borders (the half-car app)
BLUE = Palette(
    background="#d3dfec",
    border="#0a2342",
    ink="#0b1a2e",
    ink_secondary="#3f5673",
    ink_muted="#6a7f99",
    field="#f3f7fc",
    field_invalid="#f3c4bd",
    hover="#c2d3e6",
    selected="#a9c1dc",
    active="#0a2342",
    active_text="#f3f7fc",
    passed="#006300",
    failed="#b3261e",
    progress="#2a5a96",
    tooltip="#fbfdff",
)

# Light green with dark green borders (the full-car app)
GREEN = Palette(
    background="#d6e6da",
    border="#12361f",
    ink="#0d2015",
    ink_secondary="#3d5a46",
    ink_muted="#6a8571",
    field="#f3f9f4",
    field_invalid="#f3c4bd",
    hover="#c3d9c8",
    selected="#a7c7ae",
    active="#12361f",
    active_text="#f3f9f4",
    passed="#006300",
    failed="#b3261e",
    progress="#2e6b40",
    tooltip="#fbfdfb",
)

# Older names, kept so existing imports keep working (always the gray palette)
BACKGROUND = GRAY.background
BORDER = GRAY.border

INK = GRAY.ink
INK_SECONDARY = GRAY.ink_secondary
INK_MUTED = GRAY.ink_muted

FIELD = GRAY.field
FIELD_INVALID = GRAY.field_invalid

HOVER = GRAY.hover
SELECTED = GRAY.selected
ACTIVE = GRAY.active
ACTIVE_TEXT = GRAY.active_text

PASS = GRAY.passed
FAIL = GRAY.failed
PROGRESS = GRAY.progress


# ---------------------------------------------------------------------------
# 3. SIZES (design pixels at 100 % scaling)
# ---------------------------------------------------------------------------

BORDER_WIDTH = 3             # thick black panel borders
THIN_BORDER = 2              # buttons and result cells
GAP = 10                     # space between panels
PAD = 10                     # space inside panels

LEFT_COLUMN_WIDTH = 440      # parameters panel
CARD_HEIGHT = 54             # road profile cards

WINDOW_SIZE = (1480, 940)
MIN_WINDOW_SIZE = (1180, 760)


# ---------------------------------------------------------------------------
# 4. FONTS AND SCALING
# ---------------------------------------------------------------------------

def _font_family(root):

    available = set(tkfont.families(root))

    for name in ("Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"):
        if name in available:
            return name

    return "TkDefaultFont"


class Theme:
    """Colors, fonts and pixel scaling for one Tk root window."""

    def __init__(self, root, palette=GRAY):

        self.colors = palette

        # Tk on Windows reports 96 px per inch at 100 % scaling
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96.0)

        family = _font_family(root)

        # macOS draws points smaller, so step every size up a little there
        bump = 2 if sys.platform == "darwin" else 0

        def font(size, weight="normal"):
            return tkfont.Font(root, family=family, size=size + bump, weight=weight)

        self.title = font(15)
        self.heading = font(9, "bold")
        self.body = font(10)
        self.small = font(9)
        self.button = font(10)
        self.card = font(12)
        self.value = font(13)

    def px(self, value):
        """Design pixels -> screen pixels."""

        return int(round(value * self.scale))


def enable_dpi_awareness():
    """Sharp text on high-DPI Windows screens (call before creating Tk)."""

    if sys.platform != "win32":
        return

    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass
