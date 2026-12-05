"""Submission slots.

Challenge 2 (DE-LU day-ahead, point) has the deadline D-1 12:00 and scores the
latest submission before each of 9 information cut-offs
(``information_cutoff_offsets_before_deadline_minutes`` = 8640, 2880, 1440,
300, 240, 180, 120, 60, 0), i.e. D-7 12:00, D-3 12:00, D-2 12:00 and D-1
07:00 ... 12:00.  The submission window opens at D-8 12:00.

On every calendar day C this gives six slots (local time):
    07:00 .. 11:00   target C+1 (cut-offs D-1 07:00 .. 11:00)
    12:00            targets C+1 (D-1 12:00), C+2 (D-2), C+3 (D-3)
(the D-7 12:00 information cut-off is not served - not required).

A job for a slot starts ``LEAD`` before the slot (data update + feature build
+ training), model work must end ``MODEL_DEADLINE`` before the slot, and the
upload must be done ``SUBMIT_DEADLINE`` before it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from data_pipeline.config import TIMEZONE
from modeling.cutoffs import Cutoff

LEAD = {7: 30, 8: 30, 9: 30, 10: 30, 11: 30, 12: 45}          # minutes before the slot
MODEL_DEADLINE = pd.Timedelta(minutes=7)
SUBMIT_DEADLINE = pd.Timedelta(minutes=3)
SLOT_TARGETS = {h: [1] for h in (7, 8, 9, 10, 11)} | {12: [1, 2, 3]}


@dataclass(frozen=True)
class Target:
    cutoff: Cutoff
    day: pd.Timestamp          # delivery day (naive local date)

    @property
    def key(self) -> str:
        return f"{self.day.date()}_{self.cutoff.name}"


@dataclass(frozen=True)
class Slot:
    time: pd.Timestamp         # tz-aware local cut-off time

    @property
    def start(self) -> pd.Timestamp:
        return self.time - pd.Timedelta(minutes=LEAD[self.time.hour])

    @property
    def model_deadline(self) -> pd.Timestamp:
        return self.time - MODEL_DEADLINE

    @property
    def submit_deadline(self) -> pd.Timestamp:
        return self.time - SUBMIT_DEADLINE

    @property
    def targets(self) -> list[Target]:
        today = self.time.tz_localize(None).normalize()
        return [Target(Cutoff(k, self.time.hour), today + pd.Timedelta(days=k))
                for k in SLOT_TARGETS[self.time.hour]]

    @property
    def key(self) -> str:
        return self.time.strftime("%Y-%m-%d_%H%M")


def slot_at(text: str) -> Slot:
    t = pd.Timestamp(text)
    t = t.tz_localize(TIMEZONE) if t.tzinfo is None else t.tz_convert(TIMEZONE)
    assert t.hour in SLOT_TARGETS and t.minute == 0, f"no slot at {t}"
    return Slot(t)


def upcoming(now: pd.Timestamp, days: int = 2) -> list[Slot]:
    """Slots whose cut-off is still ahead of ``now`` (tz-aware), in time order."""
    today = now.tz_convert(TIMEZONE).tz_localize(None).normalize()
    out = []
    for d in range(days + 1):
        for hour in sorted(SLOT_TARGETS):
            t = (today + pd.Timedelta(days=d, hours=hour)).tz_localize(TIMEZONE)
            if t > now:
                out.append(Slot(t))
    return out
