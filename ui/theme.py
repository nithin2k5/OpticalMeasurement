"""Colours and fonts shared by the GUI."""

COLORS = {
    "bg": "#15181d",
    "panel": "#1f242b",
    "card": "#272d36",
    "canvas": "#0d0f12",
    "text": "#e6e9ee",
    "muted": "#8b95a3",
    "accent": "#2f81f7",
    "secondary": "#3a4250",
    "pass": "#1f9d55",
    "fail": "#d64545",
    "invalid": "#e08a1e",
    "idle": "#4b5563",
    "cap": "#f2d22e",  # yellow - A
    "foam": "#ff4d4d",  # red - B
    "marker": "#2ee06a",  # green - P1..P3
    "roi": "#29b6f6",
}

STATUS_COLORS = {"PASS": COLORS["pass"], "FAIL": COLORS["fail"], "INVALID": COLORS["invalid"]}

FONT = {
    "title": ("Segoe UI", 20, "bold"),
    "h2": ("Segoe UI", 15, "bold"),
    "body": ("Segoe UI", 13),
    "small": ("Segoe UI", 11),
    "small_bold": ("Segoe UI", 11, "bold"),
    "value": ("Consolas", 34, "bold"),
    "verdict": ("Segoe UI", 34, "bold"),
    "mono": ("Consolas", 11),
}
