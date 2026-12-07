"""Where the numbers of the article are read: result summaries, cached bootstrap draws, tables of the reports.

Nothing is trained or resampled here. A `Sources` object remembers every file it reads, so that each generated
table and each macro names its sources (rule 9: no number of the article is typed by hand).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN, compare, interval
from citation_relevance.utils.config import ROOT

GAP_KEYS = (MAIN, *[f"auc_pr/{name}" for name in CATEGORY_KEYS])
MAIN_SET = "__main_set"            # bootstrap cache: every seed of the model
DEPTH_SEEDS = "__main_set_s012"    # bootstrap cache: the three seeds of the depth ablations


def cells(line: str) -> list[str]:
    """Cells of one line of a markdown table."""
    line = line.strip()
    return [cell.strip() for cell in line[1:-1].split("|")]


def markdown_tables(text: str) -> list[dict[str, Any]]:
    """Every table of a markdown report: the heading it sits under, its header cells and its rows."""
    lines, tables, heading, i = text.splitlines(), [], "", 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.startswith("|") and i + 1 < len(lines) and re.fullmatch(r"\|[-:| ]+\|", lines[i + 1].strip()):
            rows, i = [], i + 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            tables.append({"heading": heading, "header": cells(line), "rows": rows})
            continue
        i += 1
    return tables


def french_number(cell: str) -> float:
    """First number of a cell of a report (decimal comma, typographic minus): ``0,666 ± 0,046`` -> 0.666."""
    found = re.search(r"[+\-−]?\d+(?:,\d+)?", cell.replace(" ", "").replace(" ", ""))
    if not found:
        raise ValueError(f"no number in {cell!r}")
    return float(found.group(0).replace("−", "-").replace(",", "."))


class Sources:
    """Reader of the result files of the project, relative to its root."""

    def __init__(self, cfg: dict[str, Any], root: Path = ROOT):
        self.cfg, self.root = cfg, Path(root)
        self.scores = self.root / cfg["evaluation"]["scores_dir"]
        self.reports = self.root / cfg["paths"]["reports"]
        self.level = cfg["evaluation"]["confidence_level"]
        self.used: set[str] = set()
        self._json: dict[Path, Any] = {}
        self._samples: dict[Path, dict[str, np.ndarray]] = {}
        self._reports: dict[Path, list[dict[str, Any]]] = {}

    def available(self) -> bool:
        """The result files are on this machine (they are not versioned)."""
        return (self.scores / "evaluation_summary.json").is_file()

    def note(self, path: Path | str, detail: str = "") -> None:
        path = Path(path)
        name = str(path.relative_to(self.root)) if path.is_absolute() else str(path)
        self.used.add(name + (f" ({detail})" if detail else ""))

    # ---- summaries

    def json(self, path: Path) -> Any:
        if path not in self._json:
            self._json[path] = json.loads(path.read_text(encoding="utf-8"))
        self.note(path)
        return self._json[path]

    def score(self, name: str) -> Any:
        """A JSON file of the score directory, e.g. ``ga/report_summary.json`` or ``gat_3.json``."""
        return self.json(self.scores / name)

    def data(self, section: str, name: str) -> Any:
        """A summary written next to the data of a phase (``section`` of the configuration with an ``out_dir``)."""
        return self.json(self.root / self.cfg[section]["out_dir"] / name)

    def config(self, detail: str) -> dict[str, Any]:
        self.note("configs/config.yaml", detail)
        return self.cfg

    def models(self) -> list[str]:
        """Models with a score file."""
        return sorted(path.stem for path in self.scores.glob("*.parquet"))

    # ---- cached bootstrap draws

    def samples(self, model: str, tag: str = MAIN_SET) -> dict[str, np.ndarray]:
        """Bootstrap draws of a model (written by the reports, `report_baselines.cached_bootstrap`)."""
        path = self.scores / "bootstrap" / f"{model}{tag}.npz"
        if path not in self._samples:
            with np.load(path) as stored:
                self._samples[path] = {key: stored[key] for key in stored.files if key != "stamp"}
            expected = self.cfg["evaluation"]["bootstrap_draws"]
            if any(len(values) != expected for values in self._samples[path].values()):
                raise ValueError(f"{path.name}: not {expected} draws")
        self.note(path)
        return self._samples[path]

    def interval(self, model: str, key: str, tag: str = MAIN_SET) -> tuple[float, float]:
        return interval(self.samples(model, tag)[key], self.level)

    def gap(self, first: str, second: str, tag: str = MAIN_SET, keys: tuple[str, ...] = GAP_KEYS) -> dict[str, Any]:
        """Paired differences ``first - second`` on the same draws, for the main metric and each category."""
        a, b = self.samples(first, tag), self.samples(second, tag)
        return {key: compare(a[key], b[key], self.level) for key in keys}

    # ---- tables of the versioned reports

    def report_tables(self, report: str) -> list[dict[str, Any]]:
        path = self.reports / report
        if path not in self._reports:
            self._reports[path] = markdown_tables(path.read_text(encoding="utf-8"))
        self.note(path)
        return self._reports[path]

    def report_rows(self, report: str, heading: str, header_starts: list[str]) -> list[dict[str, str]]:
        """Rows of the table of ``report`` under ``heading`` whose header begins with ``header_starts``, each as
        a dictionary header -> cell. An error if there is not exactly one such table."""
        found = [table for table in self.report_tables(report)
                 if table["heading"] == heading and table["header"][:len(header_starts)] == header_starts]
        if len(found) != 1:
            raise ValueError(f"{report}: {len(found)} tables under {heading!r} with a header {header_starts}")
        return [dict(zip(found[0]["header"], row, strict=True)) for row in found[0]["rows"]]
