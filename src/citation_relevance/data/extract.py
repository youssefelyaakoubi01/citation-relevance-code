"""Pilot corpus extraction from OpenAlex with pyalex.

Steps (``python -m citation_relevance.data.extract``):

1. read ``/rate-limit`` for every key, print the cost estimate and stop when today's budget is too small;
2. find the OpenAlex identifier of the subfield named in ``configs/config.yaml``;
3. download a seeded random sample of articles per publication year -> ``works.jsonl``;
4. download the cited works that are not in the corpus, in batches of identifiers -> ``cited_works.jsonl``,
   in two passes: the default listing, then ``include_xpac=true`` for the works that OpenAlex hides from
   list queries by default (its expansion pack);
5. write the run statistics and ``reports/01_extraction.md``.

Every page or batch is appended to a JSONL file and followed by a checkpoint, so an interrupted run
resumes where it stopped. A key that reaches its reserve is replaced by the next one at once; other
429 answers and 5xx/network errors are retried with exponential backoff. Key values are never
printed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import shutil
import signal
import socket
import statistics
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyalex
import requests
from pyalex import Subfields, Works

from citation_relevance.utils.config import ROOT, existing_data_dir, load_config, load_openalex_keys

logger = logging.getLogger("extract")

RATE_LIMIT_URL = "https://api.openalex.org/rate-limit"
RATE_LIMIT_FIELDS = ("credits_limit", "credits_used", "credits_remaining", "resets_at", "resets_in_seconds",
                     "credit_costs")
IMPACTGNN_WORK_FILES = ("sample", "fresh_sample", "seed_works", "refs", "fresh_refs")


class BudgetExhausted(RuntimeError):
    """No key has credits left above its reserve (or the --max-credits cap is reached)."""


class RequestFailed(RuntimeError):
    """A request was given up: client error, or every attempt failed."""


class DiskGuard(RuntimeError):
    """Continuing would leave less free disk space than ``extraction.min_free_disk_gb``."""


# ====================================================================== small helpers
def short_id(openalex_id: str) -> str:
    """``https://openalex.org/W123`` -> ``W123``."""
    return openalex_id.rsplit("/", 1)[-1]


def chunks(items: list[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def fmt(n: float) -> str:
    """Integer with a space as thousands separator."""
    return f"{round(n):,}".replace(",", " ")


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


# ====================================================================== budget and keys
def clean_rate_limit(payload: dict) -> dict:
    """Keep the budget fields of a ``/rate-limit`` answer; its (masked) ``api_key`` field is dropped."""
    rate = payload.get("rate_limit", {})
    return {name: rate.get(name) for name in RATE_LIMIT_FIELDS}


def fetch_rate_limit(key: str) -> dict:
    """Budget of one key. This endpoint costs no credit."""
    resp = requests.get(RATE_LIMIT_URL, headers={"Authorization": f"Bearer {key}"}, timeout=30)
    resp.raise_for_status()
    return clean_rate_limit(resp.json())


class KeyRing:
    """The API keys in order of use, with a local count of the credits left on each."""

    def __init__(self, keys: list[str], reserve: int, rate_limit: Callable[[str], dict] | None = None,
                 max_credits: int | None = None) -> None:
        if not keys:
            raise ValueError("no OpenAlex API key found in .env")
        self.keys = list(keys)
        self.reserve = reserve
        self.max_credits = max_credits
        self._rate_limit = rate_limit or fetch_rate_limit
        self.idx = 0
        self.switches = 0
        self.lock = threading.RLock()
        self.info: list[dict] = [{} for _ in keys]
        self.remaining = [0] * len(keys)
        self.charged = [0] * len(keys)
        self.costs: dict[str, int] = {}

    def refresh(self, idx: int) -> dict:
        info = self._rate_limit(self.keys[idx])
        with self.lock:
            self.info[idx] = info
            self.remaining[idx] = int(info["credits_remaining"])
            if info.get("credit_costs"):
                self.costs = dict(info["credit_costs"])
        return info

    def refresh_all(self) -> list[dict]:
        return [self.refresh(i) for i in range(len(self.keys))]

    @property
    def spent(self) -> int:
        return sum(self.charged)

    def available(self) -> int:
        """Credits usable now: what the current and later keys hold above their reserve."""
        with self.lock:
            total = sum(max(0, self.remaining[i] - self.reserve) for i in range(self.idx, len(self.keys)))
            if self.max_credits is not None:
                total = min(total, max(0, self.max_credits - self.spent))
            return total

    def daily_capacity(self) -> int:
        return sum(max(0, int(i.get("credits_limit") or 0) - self.reserve) for i in self.info)

    def _advance(self) -> bool:
        if self.idx + 1 >= len(self.keys):
            return False
        self.idx += 1
        self.switches += 1
        pyalex.config.api_key = self.keys[self.idx]
        logger.warning("clé %d/%d épuisée : passage à la clé %d/%d", self.idx, len(self.keys), self.idx + 1,
                       len(self.keys))
        return True

    def acquire(self, cost: int) -> int:
        """Index of the key to use for a request of this cost; moves on when a key is down to its reserve."""
        with self.lock:
            if self.max_credits is not None and self.spent + cost > self.max_credits:
                raise BudgetExhausted(f"plafond --max-credits atteint ({self.max_credits} crédits)")
            while self.remaining[self.idx] - cost < self.reserve:
                if not self._advance():
                    raise BudgetExhausted("toutes les clés ont atteint leur réserve")
            pyalex.config.api_key = self.keys[self.idx]
            return self.idx

    def rotate(self, used_idx: int) -> bool:
        """Leave key ``used_idx``; False when it was the last one. A no-op if another thread already did."""
        with self.lock:
            if self.idx != used_idx:
                return True
            return self._advance()

    def charge(self, idx: int, cost: int) -> None:
        with self.lock:
            self.remaining[idx] -= cost
            self.charged[idx] += cost


# ====================================================================== cost estimate
def estimate_cost(costs: dict, ex: dict, n_years: int, pages_left: int, lookups_left: int,
                  cited_batches: int | None = None) -> dict:
    """Credits still needed. Before the articles are downloaded the cited works are only bounded.

    ``cited_batches`` is the exact number of batches left once the articles are there. Without it the
    bound assumes that no reference is shared, plus the share fetched a second time with ``include_xpac``.
    """
    unit = int(costs.get("list", 1))
    if cited_batches is None:
        refs = n_years * ex["per_year"] * ex["assumed_mean_references"] * (1 + ex["assumed_hidden_share"])
        cited_max = math.ceil(refs / ex["cited_batch_size"]) * unit
        low, high = ex["assumed_unique_share"]
        cited_expected = [math.ceil(cited_max * low), math.ceil(cited_max * high)]
    else:
        cited_max = cited_batches * unit
        cited_expected = [cited_max, cited_max]
    fixed = (lookups_left + pages_left) * unit
    return {
        "unit_list_cost": unit,
        "lookups": lookups_left * unit,
        "articles": pages_left * unit,
        "cited_exact": cited_batches is not None,
        "cited_max": cited_max,
        "cited_expected": cited_expected,
        "total_max": fixed + cited_max,
        "total_expected": [fixed + cited_expected[0], fixed + cited_expected[1]],
    }


def plan_days(needed: int, available_today: int, daily_capacity: int) -> list[int]:
    """Credits to spend per day: today's remainder first, then full days after each reset."""
    days = [min(needed, max(0, available_today))]
    rest = needed - days[0]
    if rest > 0 and daily_capacity <= 0:
        raise ValueError("daily capacity is zero: the download can never finish")
    while rest > 0:
        days.append(min(rest, daily_capacity))
        rest -= days[-1]
    return days


# ====================================================================== storage
class JsonlStore:
    """Append-only JSONL file of records with an ``id``; a record is written once."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.repaired_bytes = self.repair(path)
        self.ids: set[str] = {short_id(rec["id"]) for rec in read_jsonl(path)}

    @staticmethod
    def repair(path: Path) -> int:
        """Remove a last line cut by an interruption; returns the number of bytes removed."""
        if not path.exists() or path.stat().st_size == 0:
            return 0
        with open(path, "rb+") as fh:
            data_end = fh.seek(0, os.SEEK_END)
            pos = data_end
            last_newline = -1
            while pos > 0 and last_newline < 0:
                step = min(1 << 20, pos)
                pos -= step
                fh.seek(pos)
                found = fh.read(step).rfind(b"\n")
                if found >= 0:
                    last_newline = pos + found
            keep = last_newline + 1
            if keep == data_end:
                return 0
            fh.truncate(keep)
            return data_end - keep

    def append(self, records: Iterable[dict]) -> int:
        with self.lock:
            fresh = []
            for rec in records:
                sid = short_id(rec["id"])
                if sid not in self.ids:
                    self.ids.add(sid)
                    fresh.append(rec)
            if fresh:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in fresh))
                    fh.flush()
                    os.fsync(fh.fileno())
            return len(fresh)


def query_signature(cfg: dict) -> str:
    """Hash of everything that defines the downloaded corpus."""
    oa, ex = cfg["openalex"], cfg["extraction"]
    spec = {"subfield": oa["subfield"]["name"], "years": [oa["year_start"], oa["year_end"]],
            **{k: ex[k] for k in ("work_type", "min_references", "require_abstract", "per_year", "sample_seed",
                                  "per_page", "select")}}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


class Checkpoint:
    """Progress of the extraction, saved atomically after every page."""

    def __init__(self, path: Path, signature: str) -> None:
        self.path = path
        self.data: dict[str, Any] = {"signature": signature, "subfield_id": None, "eligible_by_year": None,
                                     "articles": {}, "articles_done": False}
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("signature") != signature:
                raise SystemExit(
                    f"{path} a été créé avec une autre requête (config modifiée). "
                    "Changer extraction.out_dir ou supprimer ce dossier avant de relancer."
                )
            self.data = saved

    def year(self, year: int) -> dict:
        return self.data["articles"].setdefault(str(year), {"next_page": 1, "fetched": 0, "written": 0, "done": False})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.path, self.data)


# ====================================================================== OpenAlex queries
class PyalexApi:
    """The four OpenAlex queries of the extraction, built with pyalex."""

    def __init__(self, cfg: dict) -> None:
        self.oa = cfg["openalex"]
        self.ex = cfg["extraction"]

    def subfields(self, page: int) -> list[dict]:
        return list(Subfields().get(page=page, per_page=200))

    def _articles(self, subfield_id: str) -> Works:
        flt: dict[str, Any] = {
            "primary_topic": {"subfield": {"id": short_id(subfield_id)}},
            "type": self.ex["work_type"],
            "referenced_works_count": f">{self.ex['min_references'] - 1}",
        }
        if self.ex["require_abstract"]:
            flt["has_abstract"] = True
        return Works().filter(**flt)

    def year_counts(self, subfield_id: str) -> dict[str, int]:
        years = f"{self.oa['year_start']}-{self.oa['year_end']}"
        groups = self._articles(subfield_id).filter(publication_year=years).group_by("publication_year").get()
        return {str(g["key"]): int(g["count"]) for g in groups}

    def articles_page(self, subfield_id: str, year: int, page: int) -> list[dict]:
        query = (self._articles(subfield_id).filter(publication_year=year)
                 .sample(self.ex["per_year"], seed=self.ex["sample_seed"]).select(self.ex["select"]))
        return [dict(w) for w in query.get(page=page, per_page=self.ex["per_page"])]

    def works_by_ids(self, ids: list[str], include_hidden: bool = False) -> list[dict]:
        """Works by identifier. List queries leave out the expansion-pack works unless ``include_hidden``."""
        query = Works().filter_or(openalex_id=ids).select(self.ex["select"])
        if include_hidden:
            query._add_params("include_xpac", "true")  # pyalex 0.21 has no public method for this parameter
        return [dict(w) for w in query.get(per_page=len(ids))]


class Client:
    """Runs a query with budget control, key rotation, backoff and a request log."""

    def __init__(self, ring: KeyRing, ex: dict, log_path: Path | None, sleep: Callable[[float], None] = time.sleep,
                 jitter: Callable[[], float] = random.random, resync_every: int = 500) -> None:
        self.ring = ring
        self.max_attempts = ex["max_attempts"]
        self.cap = ex["backoff_cap_seconds"]
        self.log_path = log_path
        self.sleep = sleep
        self.jitter = jitter
        self.resync_every = resync_every
        self.stats: Counter = Counter()
        self.lock = threading.Lock()

    def _log(self, stage: str, status: int, attempt: int, idx: int, n: int, error: str = "") -> None:
        with self.lock:
            self.stats["requests_sent"] += 1
            if self.log_path is None:
                return
            rec = {"t": now(), "stage": stage, "status": status, "attempt": attempt, "key": idx + 1, "n": n}
            if error:
                rec["error"] = error
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    def backoff(self, attempt: int, response: Any = None) -> float:
        """Exponential delay with jitter, capped, never shorter than a numeric ``Retry-After``."""
        wait = float(min(self.cap, 2 ** attempt))
        retry_after = response.headers.get("Retry-After") if response is not None else None
        if retry_after and str(retry_after).replace(".", "", 1).isdigit():
            wait = max(wait, min(float(retry_after), 10 * self.cap))
        return wait + self.jitter()

    def call(self, stage: str, fn: Callable[[], Any], cost_type: str = "list") -> Any:
        cost = int(self.ring.costs.get(cost_type, 1))
        attempt = 0
        while True:
            idx = self.ring.acquire(cost)
            attempt += 1
            try:
                result = fn()
            except requests.RequestException as exc:
                response = getattr(exc, "response", None)
                status = response.status_code if response is not None else 0
                self._log(stage, status, attempt, idx, 0, type(exc).__name__)
                if status == 429:
                    self.stats["http_429"] += 1
                    self.ring.refresh(idx)
                    if self.ring.remaining[idx] - cost < self.ring.reserve:  # daily budget of this key is used up
                        if not self.ring.rotate(idx):
                            raise BudgetExhausted("budget du jour épuisé sur toutes les clés (HTTP 429)") from None
                        attempt -= 1  # switching keys is not a failed attempt and needs no wait
                        continue
                elif status >= 500:
                    self.stats["http_5xx"] += 1
                elif status == 0:
                    self.stats["network_errors"] += 1
                else:
                    self.stats[f"http_{status}"] += 1
                    raise RequestFailed(f"{stage}: HTTP {status}") from None
                if attempt >= self.max_attempts:
                    raise RequestFailed(f"{stage}: abandon après {attempt} tentatives (HTTP {status})") from None
                self.stats["retries"] += 1
                self.sleep(self.backoff(attempt, response))
                continue
            self.ring.charge(idx, cost)
            self._log(stage, 200, attempt, idx, len(result))
            with self.lock:
                self.stats["requests_ok"] += 1
                resync = self.stats["requests_ok"] % self.resync_every == 0
            if resync:
                try:
                    self.ring.refresh(self.ring.idx)
                except requests.RequestException:
                    pass
            return result


# ====================================================================== download stages
def resolve_subfield(api: PyalexApi, client: Client, cfg: dict) -> str:
    """OpenAlex identifier of the subfield named in the configuration, checked against the configured one."""
    wanted = cfg["openalex"]["subfield"]["name"]
    found, page = [], 1
    while True:
        records = client.call("subfield", lambda p=page: api.subfields(p))
        found += [r for r in records if r.get("display_name", "").casefold() == wanted.casefold()]
        if len(records) < 200:
            break
        page += 1
    if len(found) != 1:
        raise SystemExit(f"sous-domaine « {wanted} » : {len(found)} correspondance(s) dans OpenAlex, 1 attendue")
    subfield_id = found[0]["id"]
    configured = cfg["openalex"]["subfield"].get("id")
    if configured and short_id(configured) != short_id(subfield_id):
        raise SystemExit(f"sous-domaine « {wanted} » : OpenAlex donne {subfield_id}, la config dit {configured}")
    return subfield_id


def download_articles(api: PyalexApi, client: Client, works: JsonlStore, ckpt: Checkpoint, cfg: dict) -> None:
    ex, oa = cfg["extraction"], cfg["openalex"]
    n_pages = math.ceil(ex["per_year"] / ex["per_page"])
    for year in range(oa["year_start"], oa["year_end"] + 1):
        state = ckpt.year(year)
        while not state["done"]:
            page = state["next_page"]
            records = client.call("articles", lambda y=year, p=page: api.articles_page(ckpt.data["subfield_id"], y, p))
            state["written"] += works.append(records)
            state["fetched"] += len(records)
            state["next_page"] = page + 1
            state["done"] = page >= n_pages or len(records) < ex["per_page"]
            ckpt.save()
        logger.info("articles %d : %d écrits", year, state["written"])
    ckpt.data["articles_done"] = True
    ckpt.save()


def pages_left(ckpt: Checkpoint, cfg: dict) -> int:
    ex, oa = cfg["extraction"], cfg["openalex"]
    n_pages = math.ceil(ex["per_year"] / ex["per_page"])
    left = 0
    for year in range(oa["year_start"], oa["year_end"] + 1):
        state = ckpt.data["articles"].get(str(year))
        if state is None:
            left += n_pages
        elif not state["done"]:
            left += n_pages - state["next_page"] + 1
    return left


def cited_ids(works_path: Path) -> set[str]:
    out: set[str] = set()
    for rec in read_jsonl(works_path):
        out.update(short_id(r) for r in rec.get("referenced_works") or [])
    return out


def read_ids(path: Path) -> set[str]:
    return {rec["id"] for rec in read_jsonl(path)}


def cited_todo(works: JsonlStore, cited: JsonlStore, hidden_path: Path, not_found_path: Path) -> tuple[list, list]:
    """Identifiers still to request: (default listing, second pass with ``include_xpac``).

    The first pass asks for every cited work that is not in the corpus and writes the identifiers it
    does not get back to ``hidden_path``. The second pass asks for those again with ``include_xpac``
    and writes what is still missing to ``not_found_path``.
    """
    hidden = read_ids(hidden_path)
    first = sorted(cited_ids(works.path) - works.ids - cited.ids - hidden)
    second = sorted(hidden - cited.ids - read_ids(not_found_path))
    return first, second


def batch_count(ids: list, ex: dict) -> int:
    return math.ceil(len(ids) / ex["cited_batch_size"])


def download_cited(api: PyalexApi, client: Client, cited: JsonlStore, absent_path: Path, missing: list[str],
                   ex: dict, include_hidden: bool = False) -> dict:
    """Fetch cited works in batches; identifiers that are not returned go to ``absent_path``."""
    batches = list(chunks(missing, ex["cited_batch_size"]))
    counters: Counter = Counter()
    stop = threading.Event()
    errors: list[BaseException] = []
    lock = threading.Lock()
    min_free = ex["min_free_disk_gb"] * 2**30
    stage = "cited_hidden" if include_hidden else "cited"

    def task(batch: list[str]) -> None:
        if stop.is_set():
            return
        try:
            try:
                records = client.call(stage, lambda: api.works_by_ids(batch, include_hidden))
            except RequestFailed as exc:
                logger.warning("lot abandonné (%d identifiants) : %s", len(batch), exc)
                with lock:
                    counters["failed_batches"] += 1
                    counters["failed_ids"] += len(batch)
                return
            written = cited.append(records)
            absent = sorted(set(batch) - {short_id(r["id"]) for r in records})
            with lock:
                if absent:
                    with open(absent_path, "a", encoding="utf-8") as fh:
                        fh.write("".join(json.dumps({"id": i}) + "\n" for i in absent))
                        fh.flush()
                        os.fsync(fh.fileno())
                counters["batches"] += 1
                counters["written"] += written
                counters["absent"] += len(absent)
                done = counters["batches"]
                if done % 25 == 0 or done == len(batches):
                    free = shutil.disk_usage(cited.path.parent).free
                    size = cited.path.stat().st_size if cited.path.exists() else 0
                    per_batch = size / max(1, len(cited.ids)) * ex["cited_batch_size"]
                    projected = per_batch * (len(batches) - done)
                    if done % 100 == 0 or done == len(batches):
                        logger.info("%s : %d/%d lots, %s travaux, ~%.1f Go encore à écrire, %.0f Go libres",
                                    stage, done, len(batches), fmt(len(cited.ids)), projected / 2**30, free / 2**30)
                    if free - projected < min_free:
                        raise DiskGuard(f"espace libre insuffisant : {free / 2**30:.1f} Go libres, "
                                        f"{projected / 2**30:.1f} Go encore à écrire, plancher {ex['min_free_disk_gb']} Go")
        except BaseException as exc:  # noqa: BLE001 - reported to the main thread, which raises it again
            stop.set()
            with lock:
                errors.append(exc)

    with ThreadPoolExecutor(ex["workers"]) as pool:
        try:
            list(pool.map(task, batches))
        except KeyboardInterrupt:
            stop.set()
            raise
    counters["batches_planned"] = len(batches)
    if errors:
        exc = errors[0]
        exc.counters = dict(counters)  # type: ignore[attr-defined]
        raise exc
    return dict(counters)


# ====================================================================== console output
def print_budget(ring: KeyRing) -> None:
    print("\nBudget OpenAlex (/rate-limit)")
    for i, info in enumerate(ring.info, 1):
        print(f"  clé {i} : {fmt(info['credits_remaining'])} crédits restants sur {fmt(info['credits_limit'])} "
              f"(utilisés : {fmt(info['credits_used'])}), remise à zéro {info['resets_at']}")
    shown = {k: v for k, v in ring.costs.items() if k in ("singleton", "list", "search")}
    print(f"  coûts par requête : {shown}")
    print(f"  disponible maintenant (réserve de {ring.reserve} par clé déduite) : {fmt(ring.available())} crédits")


def print_estimate(est: dict, available: int, daily_capacity: int) -> bool:
    """Print the estimate; True when today's budget covers the worst case."""
    print("\nEstimation du coût restant (crédits)")
    print(f"  sous-domaine + effectifs par année : {est['lookups']}")
    print(f"  articles                           : {est['articles']}")
    if est["cited_exact"]:
        print(f"  travaux cités (exact)              : {fmt(est['cited_max'])}")
        print(f"  TOTAL                              : {fmt(est['total_max'])}")
    else:
        low, high = est["cited_expected"]
        print(f"  travaux cités                      : attendu {fmt(low)} à {fmt(high)}, maximum {fmt(est['cited_max'])}")
        print(f"  TOTAL                              : attendu {fmt(est['total_expected'][0])} à "
              f"{fmt(est['total_expected'][1])}, maximum {fmt(est['total_max'])}")
    enough = est["total_max"] <= available
    if enough:
        print(f"  -> le budget du jour suffit ({fmt(est['total_max'])} <= {fmt(available)})")
    else:
        days = plan_days(est["total_max"], available, daily_capacity)
        print(f"  -> BUDGET DU JOUR INSUFFISANT ({fmt(est['total_max'])} > {fmt(available)})")
        print(f"  découpage proposé sur {len(days)} jour(s), remise à zéro à 00:00 UTC :")
        for n, credits in enumerate(days, 1):
            print(f"     jour {n} : {fmt(credits)} crédits  (--max-credits {credits})")
    return enough


# ====================================================================== run
def run(args: argparse.Namespace) -> int:
    cfg = load_config()
    ex, oa = cfg["extraction"], cfg["openalex"]
    years = list(range(oa["year_start"], oa["year_end"] + 1))
    if ex["per_year"] * len(years) != oa["pilot_size"]:
        raise SystemExit("config : extraction.per_year x nombre d'années doit valoir openalex.pilot_size")
    out = ROOT / ex["out_dir"]
    hidden_path, not_found_path = out / "cited_hidden_by_default.jsonl", out / "cited_not_found.jsonl"

    ring = KeyRing(load_openalex_keys(cfg), ex["reserve_credits_per_key"], max_credits=args.max_credits)
    before = ring.refresh_all()
    print_budget(ring)

    ckpt = Checkpoint(out / "checkpoint.json", query_signature(cfg))
    works = JsonlStore(out / "works.jsonl")
    cited = JsonlStore(out / "cited_works.jsonl")
    JsonlStore.repair(hidden_path)
    JsonlStore.repair(not_found_path)
    lookups = (0 if ckpt.data["subfield_id"] else 2) + (0 if ckpt.data["eligible_by_year"] else 1)
    todo = cited_todo(works, cited, hidden_path, not_found_path) if ckpt.data["articles_done"] else None
    est = estimate_cost(ring.costs, ex, len(years), pages_left(ckpt, cfg), lookups,
                        None if todo is None else batch_count(todo[0], ex) + batch_count(todo[1], ex))
    enough = print_estimate(est, ring.available(), ring.daily_capacity())
    if args.estimate_only:
        return 0
    if not enough and args.max_credits is None:
        print("\nArrêt sans téléchargement. Relancer avec --max-credits N pour exécuter la tranche d'un jour.")
        return 2

    out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 2**30
    if free_gb < ex["min_free_disk_gb"]:
        raise SystemExit(f"espace disque : {free_gb:.1f} Go libres, plancher {ex['min_free_disk_gb']} Go")
    client = Client(ring, ex, out / "requests_log.jsonl")
    api = PyalexApi(cfg)
    run_rec: dict[str, Any] = {"started": now(), "estimate": est, "before": before, "outcome": "error",
                               "repaired_bytes": works.repaired_bytes + cited.repaired_bytes}
    code = 1
    try:
        if not ckpt.data["subfield_id"]:
            ckpt.data["subfield_id"] = resolve_subfield(api, client, cfg)
            ckpt.save()
        print(f"\nSous-domaine : {oa['subfield']['name']} = {ckpt.data['subfield_id']}")
        if not ckpt.data["eligible_by_year"]:
            ckpt.data["eligible_by_year"] = client.call("year_counts",
                                                        lambda: api.year_counts(ckpt.data["subfield_id"]))
            ckpt.save()
        if not ckpt.data["articles_done"]:
            download_articles(api, client, works, ckpt, cfg)
        totals: Counter = Counter()
        run_rec["cited"] = totals
        code = 0
        for include_hidden in (False, True):
            ids = cited_todo(works, cited, hidden_path, not_found_path)[include_hidden]
            needed = batch_count(ids, ex) * int(ring.costs.get("list", 1))
            label = "masqués par défaut (include_xpac)" if include_hidden else "absents du corpus"
            print(f"\nTravaux cités {label} : {fmt(len(ids))} -> {fmt(needed)} crédits "
                  f"(disponible : {fmt(ring.available())})")
            if needed > ring.available() and args.max_credits is None:
                days = plan_days(needed, ring.available(), ring.daily_capacity())
                print(f"BUDGET INSUFFISANT pour les travaux cités. Découpage sur {len(days)} jour(s) :")
                for n, credits in enumerate(days, 1):
                    print(f"   jour {n} : {fmt(credits)} crédits  (--max-credits {credits})")
                run_rec["outcome"], code = "budget_insufficient", 2
                break
            absent_path = not_found_path if include_hidden else hidden_path
            totals.update(download_cited(api, client, cited, absent_path, ids, ex, include_hidden))
        if code == 0:
            left = sum(len(ids) for ids in cited_todo(works, cited, hidden_path, not_found_path))
            run_rec["outcome"] = "completed" if left == 0 else "completed_with_failed_batches"
    except BudgetExhausted as exc:
        run_rec["outcome"], code = "budget_exhausted", 3
        run_rec["cited_interrupted"] = getattr(exc, "counters", None)
        print(f"\nArrêt propre : {exc}. Relancer après la remise à zéro (00:00 UTC) ; la reprise est automatique.")
    except DiskGuard as exc:
        run_rec["outcome"], code = "disk", 4
        run_rec["cited_interrupted"] = getattr(exc, "counters", None)
        print(f"\nArrêt propre : {exc}")
    except KeyboardInterrupt:
        run_rec["outcome"], code = "interrupted", 130
        print("\nInterrompu. Relancer la même commande pour reprendre.")
    finally:
        try:
            run_rec["after"] = ring.refresh_all()
        except requests.RequestException:
            run_rec["after"] = None
        run_rec.update(ended=now(), charged=list(ring.charged), key_switches=ring.switches,
                       stats=dict(client.stats))
        if "cited" in run_rec:
            run_rec["cited"] = dict(run_rec["cited"])
        stats_path = out / "run_stats.json"
        all_runs = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {"runs": []}
        all_runs["runs"].append(run_rec)
        write_json_atomic(stats_path, all_runs)
    if code == 0:
        print(f"\nTerminé : {fmt(len(works.ids))} articles, {fmt(len(cited.ids))} travaux cités. "
              f"Crédits consommés pendant ce run : {fmt(ring.spent)}.")
        write_report(cfg)
    return code


# ====================================================================== report
def impactgnn_ids(cfg: dict) -> set[str] | None:
    """Identifiers of the works already held by the reused impactgnn data (read only)."""
    import pyarrow.parquet as pq

    raw = existing_data_dir(cfg)
    if not raw.is_dir():
        return None
    ids: set[str] = set()
    for name in IMPACTGNN_WORK_FILES:
        path = raw / f"{name}.parquet"
        if path.exists():
            ids.update(short_id(i) for i in pq.read_table(path, columns=["id"]).column("id").to_pylist() if i)
    return ids


def scan_records(path: Path, subset: set[str] | None = None) -> dict:
    """One pass over a JSONL file of works: the counts needed by the report (and those of ``subset``)."""
    out: dict[str, Any] = {"n": 0, "abstract": 0, "retracted": 0, "years": Counter(), "languages": Counter(),
                           "types": Counter(), "n_refs": [], "ids": set(),
                           "subset": {"n": 0, "abstract": 0, "types": Counter()}}
    for rec in read_jsonl(path):
        out["n"] += 1
        out["ids"].add(short_id(rec["id"]))
        if subset and short_id(rec["id"]) in subset:
            out["subset"]["n"] += 1
            out["subset"]["abstract"] += bool(rec.get("abstract_inverted_index"))
            out["subset"]["types"][rec.get("type") or "inconnu"] += 1
        out["abstract"] += bool(rec.get("abstract_inverted_index"))
        out["retracted"] += bool(rec.get("is_retracted"))
        out["years"][rec.get("publication_year")] += 1
        out["languages"][rec.get("language") or "inconnue"] += 1
        out["types"][rec.get("type") or "inconnu"] += 1
        out["n_refs"].append(len(rec.get("referenced_works") or []))
    return out


def top(counter: Counter, n: int = 6) -> str:
    return ", ".join(f"{k} {fmt(v)}" for k, v in counter.most_common(n))


def write_report(cfg: dict) -> Path:
    """Build ``reports/01_extraction.md`` from the files of the extraction (no number is typed by hand)."""
    ex, oa = cfg["extraction"], cfg["openalex"]
    out = ROOT / ex["out_dir"]
    ckpt = json.loads((out / "checkpoint.json").read_text(encoding="utf-8"))
    runs = json.loads((out / "run_stats.json").read_text(encoding="utf-8"))["runs"]
    w = scan_records(out / "works.jsonl")
    hidden = read_ids(out / "cited_hidden_by_default.jsonl")
    c = scan_records(out / "cited_works.jsonl", hidden)
    cited_all = cited_ids(out / "works.jsonl")
    edges = sum(w["n_refs"])
    not_found = read_ids(out / "cited_not_found.jsonl")
    in_corpus = cited_all & w["ids"]
    unresolved = cited_all - w["ids"] - c["ids"] - not_found
    eligible = ckpt.get("eligible_by_year") or {}
    log = Counter((r["stage"], r["status"]) for r in read_jsonl(out / "requests_log.jsonl"))
    stats: Counter = Counter()
    for r in runs:
        stats.update(r.get("stats") or {})
    n_keys = len(runs[0]["before"])
    charged = [sum(r["charged"][i] for r in runs) for i in range(n_keys)]
    # credits_used is a daily counter: the difference is meaningful only for runs that did not cross the reset
    delta, delta_ok = [0] * n_keys, True
    for r in runs:
        for i in range(n_keys):
            if not r.get("after") or r["after"][i]["credits_used"] < r["before"][i]["credits_used"]:
                delta_ok = False
            else:
                delta[i] += r["after"][i]["credits_used"] - r["before"][i]["credits_used"]
    first_est = runs[0]["estimate"]
    sizes = {p.name: p.stat().st_size for p in sorted(out.iterdir()) if p.is_file()}

    lines = [
        "# Phase 1 — extraction du corpus pilote",
        "",
        (f"Rapport généré par `citation_relevance.data.extract` le {now()}, à partir des fichiers de "
        f"`{ex['out_dir']}/`."),
        "",
        "## Requête",
        "",
        f"- Sous-domaine : {oa['subfield']['name']} = `{ckpt['subfield_id']}` (sous-domaine du topic principal)",
        (f"- Filtres : `type={ex['work_type']}`, années {oa['year_start']}-{oa['year_end']}, avec résumé, "
        f"au moins {ex['min_references']} références"),
        (f"- Échantillon : {fmt(ex['per_year'])} articles tirés au hasard par année (`sample`, graine "
        f"{ex['sample_seed']}), pagination par page de {ex['per_page']}"),
        f"- Champs : {', '.join(ex['select'])}",
        (f"- Travaux cités : lots de {ex['cited_batch_size']} identifiants, en deux passes — la liste par défaut "
         "d'OpenAlex, puis `include_xpac=true` pour les travaux qu'OpenAlex masque par défaut dans les listes"),
        "",
        "## Volumes",
        "",
        "| Année | Articles éligibles dans OpenAlex | Articles téléchargés |",
        "|---|---|---|",
        *[f"| {y} | {fmt(eligible.get(str(y), 0))} | {fmt(w['years'].get(y, 0))} |"
          for y in range(oa["year_start"], oa["year_end"] + 1)],
        f"| **Total** | {fmt(sum(eligible.values()))} | **{fmt(w['n'])}** |",
        "",
        (f"- Articles du corpus : **{fmt(w['n'])}** (cible {fmt(oa['pilot_size'])}), identifiants uniques : "
        f"{fmt(len(w['ids']))}"),
        f"- Avec résumé : {fmt(w['abstract'])} ; rétractés : {fmt(w['retracted'])}",
        f"- Langues : {top(w['languages'])}",
        (f"- Références par article : moyenne {statistics.mean(w['n_refs']):.1f}, médiane "
        f"{statistics.median(w['n_refs']):.0f}, min {min(w['n_refs'])}, max {max(w['n_refs'])}"),
        f"- Arêtes citant→cité : **{fmt(edges)}**",
        f"- Travaux cités distincts : **{fmt(len(cited_all))}**, dont {fmt(len(in_corpus))} déjà dans le corpus",
        (f"- Travaux cités téléchargés : **{fmt(c['n'])}** ; introuvables dans OpenAlex : {fmt(len(not_found))} ; "
        f"non résolus (lots abandonnés) : {fmt(len(unresolved))}"),
        (f"- Dont masqués par défaut et récupérés à la seconde passe : {fmt(c['subset']['n'])} sur {fmt(len(hidden))} "
         f"demandés ; avec résumé : {fmt(c['subset']['abstract'])} ; types : {top(c['subset']['types'], 4) or 'aucun'}"),
        (f"- Travaux cités avec résumé : {fmt(c['abstract'])} ({c['abstract'] / max(1, c['n']):.0%}) ; rétractés : "
        f"{fmt(c['retracted'])}"),
        f"- Types des travaux cités : {top(c['types'])}",
        f"- Langues des travaux cités : {top(c['languages'])}",
        "",
        "| Fichier | Taille |",
        "|---|---|",
        *[f"| `{name}` | {size / 2**20:,.1f} Mo |".replace(",", " ") for name, size in sizes.items()],
        "",
        "## Coût",
        "",
        "| Clé | Crédits comptés par le script | Différence de `/rate-limit` |",
        "|---|---|---|",
        *[f"| {i + 1} | {fmt(charged[i])} | {fmt(delta[i]) if delta_ok else 'n.d.'} |" for i in range(n_keys)],
        f"| **Total** | **{fmt(sum(charged))}** | **{fmt(sum(delta)) if delta_ok else 'n.d.'}** |",
        "",
        (f"- Estimation affichée avant le téléchargement : attendu {fmt(first_est['total_expected'][0])} à "
        f"{fmt(first_est['total_expected'][1])}, maximum {fmt(first_est['total_max'])} crédits."),
        f"- Requêtes envoyées : {fmt(stats['requests_sent'])}, réussies : {fmt(stats['requests_ok'])}.",
        "- La différence de `/rate-limit` inclut tout autre usage des mêmes clés pendant le run"
        + ("." if delta_ok else " ; non disponible ici car un run a traversé la remise à zéro de 00:00 UTC."),
        "",
        "## Erreurs et reprises",
        "",
        f"- Runs : {len(runs)} ({', '.join(r['outcome'] for r in runs)})",
        (f"- HTTP 429 : {stats['http_429']} ; HTTP 5xx : {stats['http_5xx']} ; erreurs réseau : "
        f"{stats['network_errors']} ; relances : {stats['retries']}"),
        f"- Bascules de clé : {sum(r['key_switches'] for r in runs)}",
        ("- Lots abandonnés : "
         f"{sum((r.get('cited') or r.get('cited_interrupted') or {}).get('failed_batches', 0) for r in runs)}"),
        f"- Octets retirés à la reprise (ligne tronquée) : {sum(r.get('repaired_bytes', 0) for r in runs)}",
        "- Requêtes par étape et statut : " + ", ".join(f"{s} {code}: {fmt(n)}" for (s, code), n in sorted(log.items())),
        "",
    ]
    known = impactgnn_ids(cfg)
    lines += ["## Recouvrement avec impactgnn (lecture seule)", ""]
    if known is None:
        lines += ["- Données impactgnn absentes de cette machine.", ""]
    else:
        lines += [
            f"- Travaux connus d'impactgnn : {fmt(len(known))}",
            f"- Articles du pilote déjà présents : {fmt(len(w['ids'] & known))} sur {fmt(w['n'])}",
            (f"- Travaux cités déjà présents : {fmt(len(cited_all & known))} sur {fmt(len(cited_all))} "
            f"({len(cited_all & known) / max(1, len(cited_all)):.1%})"),
            "",
        ]
    path = ROOT / cfg["paths"]["reports"] / "01_extraction.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"rapport -> {path.relative_to(ROOT)}")
    return path


def _raise_interrupt(*_: Any) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--estimate-only", action="store_true", help="print budget and estimate, download nothing")
    parser.add_argument("--max-credits", type=int, default=None, help="spend at most this many credits in this run")
    parser.add_argument("--report-only", action="store_true", help="rebuild reports/01_extraction.md")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    sys.stdout.reconfigure(line_buffering=True)  # keep prints and log lines in order when redirected
    if args.report_only:
        write_report(load_config())
        return 0
    socket.setdefaulttimeout(120)  # pyalex sets no timeout on its requests
    signal.signal(signal.SIGTERM, _raise_interrupt)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
