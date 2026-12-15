"""Results panel: cap A, foam B, overall verdict, confidence and messages."""
from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from core.config import ToleranceSettings
from core.measurement_engine import InspectionResult
from ui.theme import COLORS, FONT, STATUS_COLORS


def _fmt_mm(v: float | None) -> str:
    return "--" if v is None else f"{v:.2f}"


def _fmt_limit(v: float | None) -> str:
    return "not set" if v is None else f"{v:.2f} mm"


class MeasureCard(ctk.CTkFrame):
    def __init__(self, master, title: str, colour: str):
        super().__init__(master, fg_color=COLORS["card"], corner_radius=8)
        bar = ctk.CTkFrame(self, fg_color=colour, width=6, height=1, corner_radius=3)
        bar.grid(row=0, column=0, rowspan=3, sticky="ns", padx=(8, 10), pady=10)
        ctk.CTkLabel(self, text=title, font=FONT["small_bold"], text_color=COLORS["muted"]).grid(
            row=0, column=1, sticky="w", pady=(8, 0))
        self.status = ctk.CTkLabel(self, text="--", width=86, corner_radius=6, font=FONT["small_bold"],
                                   fg_color=COLORS["idle"], text_color="white")
        self.status.grid(row=0, column=2, padx=10, pady=(8, 0), sticky="e")
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.grid(row=1, column=1, columnspan=2, sticky="w")
        self.value = ctk.CTkLabel(row, text="--", font=FONT["value"], text_color=COLORS["text"])
        self.value.pack(side="left")
        ctk.CTkLabel(row, text=" mm", font=FONT["h2"], text_color=COLORS["muted"]).pack(side="left", pady=(10, 0))
        self.limits = ctk.CTkLabel(self, text="", font=FONT["small"], text_color=COLORS["muted"])
        self.limits.grid(row=2, column=1, columnspan=2, sticky="w", pady=(0, 8))
        self.grid_columnconfigure(1, weight=1)

    def show(self, value: float | None, status: str | None, lo: float | None, hi: float | None,
             px: float | None = None) -> None:
        self.value.configure(text=_fmt_mm(value))
        extra = f"   ({px:.1f} px)" if px is not None else ""
        self.limits.configure(text=f"Min {_fmt_limit(lo)}   Max {_fmt_limit(hi)}{extra}")
        self.status.configure(text=status or "--", fg_color=STATUS_COLORS.get(status, COLORS["idle"]))


class MeasurementPanel(ctk.CTkFrame):
    def __init__(self, master, callbacks: dict[str, Callable], **kw):
        super().__init__(master, fg_color=COLORS["panel"], corner_radius=8, **kw)
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text="MEASUREMENT RESULTS", font=FONT["h2"]).grid(row=0, column=0, sticky="w",
                                                                           padx=14, pady=(12, 6))
        self.cap = MeasureCard(self, "CAP LENGTH (A)  P1 → P2", COLORS["cap"])
        self.cap.grid(row=1, column=0, sticky="ew", padx=12, pady=4)
        self.foam = MeasureCard(self, "FOAM LENGTH (B)  P2 → P3", COLORS["foam"])
        self.foam.grid(row=2, column=0, sticky="ew", padx=12, pady=4)

        ov = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=8)
        ov.grid(row=3, column=0, sticky="ew", padx=12, pady=4)
        ctk.CTkLabel(ov, text="OVERALL RESULT", font=FONT["small_bold"], text_color=COLORS["muted"]).pack(
            anchor="w", padx=12, pady=(8, 0))
        self.overall = ctk.CTkLabel(ov, text="--", font=FONT["verdict"], height=52, corner_radius=8,
                                    fg_color=COLORS["idle"], text_color="white")
        self.overall.pack(fill="x", padx=12, pady=8)
        conf = ctk.CTkFrame(ov, fg_color="transparent")
        conf.pack(fill="x", padx=12, pady=(0, 10))
        ctk.CTkLabel(conf, text="Detection confidence", font=FONT["small"], text_color=COLORS["muted"]).pack(
            side="left")
        self.conf_value = ctk.CTkLabel(conf, text="--", font=FONT["small_bold"])
        self.conf_value.pack(side="right")
        self.conf_bar = ctk.CTkProgressBar(ov, height=8)
        self.conf_bar.set(0)
        self.conf_bar.pack(fill="x", padx=12, pady=(0, 12))

        self.info = ctk.CTkLabel(self, text="", font=FONT["small"], text_color=COLORS["muted"], justify="left",
                                 anchor="w", wraplength=330)
        self.info.grid(row=4, column=0, sticky="ew", padx=14, pady=(6, 2))
        self.messages = ctk.CTkTextbox(self, height=110, font=FONT["small"], wrap="word",
                                       fg_color=COLORS["card"])
        self.messages.grid(row=5, column=0, sticky="nsew", padx=12, pady=6)
        self.messages.configure(state="disabled")
        self.grid_rowconfigure(5, weight=1)

        corr = ctk.CTkFrame(self, fg_color="transparent")
        corr.grid(row=6, column=0, sticky="ew", padx=12, pady=(2, 12))
        corr.grid_columnconfigure((0, 1, 2), weight=1)
        self.btn_correct = ctk.CTkButton(corr, text="Manual Correction", command=callbacks["correct"],
                                         fg_color=COLORS["secondary"], state="disabled")
        self.btn_accept = ctk.CTkButton(corr, text="Accept", command=callbacks["accept"], fg_color=COLORS["pass"],
                                        state="disabled", width=80)
        self.btn_reject = ctk.CTkButton(corr, text="Reject", command=callbacks["reject"], fg_color=COLORS["fail"],
                                        state="disabled", width=80)
        self.btn_correct.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.btn_accept.grid(row=0, column=1, sticky="ew", padx=4)
        self.btn_reject.grid(row=0, column=2, sticky="ew", padx=(4, 0))

    def show_limits(self, lim: ToleranceSettings) -> None:
        self.cap.show(None, None, lim.cap_min_mm, lim.cap_max_mm)
        self.foam.show(None, None, lim.foam_min_mm, lim.foam_max_mm)

    def show_result(self, r: InspectionResult, pending: bool = False) -> None:
        lim = r.limits
        self.cap.show(r.cap_mm, r.cap_status.value, lim.cap_min_mm, lim.cap_max_mm, r.cap_px)
        self.foam.show(r.foam_mm, r.foam_status.value, lim.foam_min_mm, lim.foam_max_mm, r.foam_px)
        verdict = r.overall.value + ("  (corrected, not saved)" if pending else "  (manual)" if r.manual else "")
        self.overall.configure(text=verdict, fg_color=STATUS_COLORS[r.overall.value],
                               font=FONT["h2"] if (pending or r.manual) else FONT["verdict"])
        self.conf_bar.set(r.confidence)
        self.conf_value.configure(text=f"{r.confidence:.0%}")
        info = [f"Source: {r.source or '-'}", f"Time: {r.timestamp:%Y-%m-%d %H:%M:%S}"]
        if r.calibration_id:
            info.append(f"Calibration: {r.calibration_id}")
        if "tilt_deg" in r.details:
            info.append(f"Axis tilt: {r.details['tilt_deg']:+.2f} deg")
        if r.record_id is not None:
            info.append(f"Record #{r.record_id}")
        self.info.configure(text="\n".join(info))
        lines = [f"✖ {e}" for e in r.errors] + [f"⚠ {w}" for w in r.warnings]
        self.set_messages("\n".join(lines) if lines else "✔ All boundaries detected and validated.")

    def set_messages(self, text: str) -> None:
        self.messages.configure(state="normal")
        self.messages.delete("1.0", "end")
        self.messages.insert("1.0", text)
        self.messages.configure(state="disabled")

    def set_correction_state(self, can_correct: bool, correcting: bool) -> None:
        self.btn_correct.configure(state="normal" if can_correct and not correcting else "disabled")
        self.btn_accept.configure(state="normal" if correcting else "disabled")
        self.btn_reject.configure(state="normal" if correcting else "disabled")
