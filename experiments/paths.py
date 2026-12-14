"""Shared locations for experiment inputs, saved runs and offline templates."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIRST = DATA / "first-survey"
SEEDS = DATA / "seeds"
EXAMPLES = ROOT / "examples"
SECOND_RESULTS = EXAMPLES / "second-survey"
FOURTH_RESULTS = EXAMPLES / "fourth-survey"
TEMPLATES = Path(__file__).resolve().parent / "reports" / "templates"
