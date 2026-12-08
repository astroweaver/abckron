"""Source injection: designs G and R (`design`), rendering (`render`) and the one-pass trial runner (`run`)."""
from __future__ import annotations

from abckron.inject.design import make_design
from abckron.inject.run import TrialContext, run_trial, run_trials, scored_mask

__all__ = ["TrialContext", "make_design", "run_trial", "run_trials", "scored_mask"]
