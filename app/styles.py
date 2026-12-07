"""Industrial dark theme for Tkinter/ttk.

Status colour convention (also used for overlays and history rows):
green = OK, red = NG, yellow = processing / warning / error, grey = not measured.
"""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

# Palette ---------------------------------------------------------------------
BG = "#15191e"
PANEL = "#1f252c"
PANEL_ALT = "#28303a"
BORDER = "#37414d"
TEXT = "#e6e9ec"
MUTED = "#8f9aa5"
ACCENT = "#2f81f7"
ACCENT_HOVER = "#4b93f8"
OK = "#2ea043"
NG = "#da3633"
WARN = "#d29922"
GREY = "#5b636c"
CANVAS_BG = "#0d1014"

STATUS_COLORS = {
    "OK": OK,
    "NG": NG,
    "ERROR": WARN,
    "PROCESSING": WARN,
    "WARNING": WARN,
    "PENDING": WARN,
    "NOT MEASURED": GREY,
    "CONNECTED": OK,
    "VALID": OK,
    "IMAGE TEST MODE": WARN,
    "CONNECTING": WARN,
    "DISCONNECTED": NG,
    "MISSING": NG,
    "INVALID": NG,
    "EXPIRED": NG,
    "RESOLUTION MISMATCH": NG,
}

FAMILY = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
MONO = "Consolas" if sys.platform.startswith("win") else "DejaVu Sans Mono"

FONT_BASE = (FAMILY, 10)
FONT_SMALL = (FAMILY, 9)
FONT_BOLD = (FAMILY, 10, "bold")
FONT_TITLE = (FAMILY, 20, "bold")
FONT_SUBTITLE = (FAMILY, 10)
FONT_SECTION = (FAMILY, 11, "bold")
FONT_VALUE = (MONO, 20, "bold")
FONT_VALUE_SMALL = (MONO, 11)
FONT_RESULT = (FAMILY, 30, "bold")


def status_color(status: str) -> str:
    return STATUS_COLORS.get(status.upper(), GREY)


def apply_theme(root: tk.Tk) -> ttk.Style:
    """Configure ttk styles for the whole application."""
    root.configure(bg=BG)
    # Configure the named default fonts rather than option_add("*Font"): the
    # option database would set an explicit -font on every ttk widget and
    # override the per-style fonts (titles, sections) below.
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        try:
            tkfont.nametofont(name, root).configure(family=FAMILY, size=FONT_BASE[1])
        except tk.TclError:
            pass
    root.option_add("*TCombobox*Listbox.background", PANEL_ALT)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL_ALT, bordercolor=BORDER,
                    lightcolor=PANEL, darkcolor=PANEL, troughcolor=PANEL, focuscolor=ACCENT, font=FONT_BASE,
                    insertcolor=TEXT)
    style.configure("TFrame", background=BG)
    style.configure("Panel.TFrame", background=PANEL, relief="flat")
    style.configure("Header.TFrame", background=PANEL)
    style.configure("TLabel", background=BG, foreground=TEXT)
    style.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
    style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=FONT_SMALL)
    style.configure("MutedBg.TLabel", background=BG, foreground=MUTED, font=FONT_SMALL)
    style.configure("Section.TLabel", background=PANEL, foreground=TEXT, font=FONT_SECTION)
    style.configure("Title.TLabel", background=PANEL, foreground=TEXT, font=FONT_TITLE)
    style.configure("Subtitle.TLabel", background=PANEL, foreground=MUTED, font=FONT_SUBTITLE)
    style.configure("Value.TLabel", background=PANEL, foreground=TEXT, font=FONT_VALUE_SMALL)
    style.configure("Error.TLabel", background=BG, foreground=NG)

    style.configure("TLabelframe", background=PANEL, bordercolor=BORDER, relief="solid")
    style.configure("TLabelframe.Label", background=PANEL, foreground=MUTED, font=FONT_BOLD)

    # Buttons
    style.configure("TButton", background=PANEL_ALT, foreground=TEXT, bordercolor=BORDER, padding=(12, 7),
                    focusthickness=1, relief="flat")
    style.map("TButton", background=[("disabled", PANEL), ("pressed", BORDER), ("active", BORDER)],
              foreground=[("disabled", GREY)])
    style.configure("Accent.TButton", background=ACCENT, foreground="white", font=(FAMILY, 12, "bold"),
                    padding=(10, 12), bordercolor=ACCENT)
    style.map("Accent.TButton", background=[("disabled", PANEL_ALT), ("pressed", ACCENT), ("active", ACCENT_HOVER)],
              foreground=[("disabled", GREY)])
    style.configure("Ok.TButton", background=OK, foreground="white", font=FONT_BOLD, bordercolor=OK)
    style.map("Ok.TButton", background=[("disabled", PANEL_ALT), ("active", "#3fb950")],
              foreground=[("disabled", GREY)])
    style.configure("Ng.TButton", background=NG, foreground="white", font=FONT_BOLD, bordercolor=NG)
    style.map("Ng.TButton", background=[("disabled", PANEL_ALT), ("active", "#f85149")],
              foreground=[("disabled", GREY)])
    style.configure("Tool.TButton", padding=(10, 9), anchor="w")

    # Inputs
    style.configure("TEntry", fieldbackground=PANEL_ALT, foreground=TEXT, bordercolor=BORDER, padding=4)
    style.map("TEntry", bordercolor=[("focus", ACCENT)], fieldbackground=[("disabled", PANEL)])
    style.configure("Invalid.TEntry", fieldbackground="#3d1f22", bordercolor=NG)
    style.configure("TCombobox", fieldbackground=PANEL_ALT, foreground=TEXT, background=PANEL_ALT,
                    arrowcolor=TEXT, bordercolor=BORDER, padding=3)
    style.map("TCombobox", fieldbackground=[("readonly", PANEL_ALT)], foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", PANEL_ALT)], selectforeground=[("readonly", TEXT)])
    style.configure("TSpinbox", fieldbackground=PANEL_ALT, foreground=TEXT, arrowcolor=TEXT, bordercolor=BORDER)
    style.configure("TCheckbutton", background=PANEL, foreground=TEXT)
    style.map("TCheckbutton", background=[("active", PANEL)], indicatorcolor=[("selected", ACCENT)])
    style.configure("TRadiobutton", background=PANEL, foreground=TEXT)
    style.map("TRadiobutton", background=[("active", PANEL)], indicatorcolor=[("selected", ACCENT)])

    # Notebook
    style.configure("TNotebook", background=BG, bordercolor=BORDER, tabmargins=(2, 4, 2, 0))
    style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(16, 7), bordercolor=BORDER)
    style.map("TNotebook.Tab", background=[("selected", PANEL_ALT)], foreground=[("selected", TEXT)])

    # Treeview (history)
    style.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=26,
                    bordercolor=BORDER)
    style.map("Treeview", background=[("selected", ACCENT)], foreground=[("selected", "white")])
    style.configure("Treeview.Heading", background=PANEL_ALT, foreground=TEXT, font=FONT_BOLD, relief="flat")
    style.map("Treeview.Heading", background=[("active", BORDER)])
    for orient in ("Vertical", "Horizontal"):
        style.configure(f"{orient}.TScrollbar", background=PANEL_ALT, troughcolor=PANEL, arrowcolor=TEXT,
                        bordercolor=BORDER, lightcolor=PANEL_ALT, darkcolor=PANEL_ALT, gripcount=0)
        style.map(f"{orient}.TScrollbar", background=[("active", BORDER)])
    style.configure("TSeparator", background=BORDER)
    return style
