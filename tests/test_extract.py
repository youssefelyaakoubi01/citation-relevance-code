"""Offline tests of the extraction: no request is sent, OpenAlex and the waits are simulated."""

import copy
import json

import pyalex
import pytest
import requests

from citation_relevance.data import extract as ex_mod
from citation_relevance.data.extract import (
    BudgetExhausted,
    Checkpoint,
    Client,
    JsonlStore,
    KeyRing,
    PyalexApi,
    RequestFailed,
    cited_todo,
    clean_rate_limit,
    download_articles,
    download_cited,
    estimate_cost,
    plan_days,
    query_signature,
    resolve_subfield,
)
from citation_relevance.utils.config import load_config

KEYS = ["SECRET-KEY-ONE", "SECRET-KEY-TWO", "SECRET-KEY-THREE"]
URL = "https://openalex.org/"


@pytest.fixture(autouse=True)
def restore_pyalex_key():
    yield
    pyalex.config.api_key = None


@pytest.fixture
def cfg():
    """Real configuration shrunk to 2 years x 4 articles, pages of 2, batches of 3."""
    c = copy.deepcopy(load_config())
    c["openalex"].update(year_start=2017, year_end=2018, pilot_size=8)
    c["extraction"].update(per_year=4, per_page=2, cited_batch_size=3, workers=2, max_attempts=4,
                           min_free_disk_gb=0)
    return c


class Budgets:
    """Simulated /rate-limit: credits left per key, changeable during a test."""

    def __init__(self, **left):
        self.left = dict(zip(KEYS, [1000, 1000, 1000], strict=True)) | left
        self.calls = 0

    def __call__(self, key):
        self.calls += 1
        return {"credits_limit": 10000, "credits_used": 10000 - self.left[key], "credits_remaining": self.left[key],
                "resets_at": "2026-11-30T00:00:00.000Z", "resets_in_seconds": 60,
                "credit_costs": {"singleton": 0, "list": 1, "search": 10}}


def make_client(tmp_path, budgets=None, reserve=10, max_credits=None, ex=None):
    ring = KeyRing(KEYS, reserve, rate_limit=budgets or Budgets(), max_credits=max_credits)
    ring.refresh_all()
    sleeps = []
    client = Client(ring, ex or {"max_attempts": 4, "backoff_cap_seconds": 120}, tmp_path / "requests_log.jsonl",
                    sleep=sleeps.append, jitter=lambda: 0.0)
    return client, ring, sleeps


def http_error(status, headers=None):
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers or {})
    return requests.HTTPError(response=response)


class Flaky:
    """Callable that raises the given errors in turn, then returns ``result``."""

    def __init__(self, errors, result=("ok",)):
        self.errors = list(errors)
        self.result = list(result)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.result


class FakeApi:
    """Deterministic stand-in for PyalexApi: 2 articles per page, each citing 3 works."""

    def __init__(self, absent=(), hidden=(), fail_after=None):
        self.calls = []
        self.absent = set(absent)  # never returned
        self.hidden = set(hidden)  # returned only with include_xpac
        self.fail_after = fail_after

    def subfields(self, page):
        self.calls.append(("subfields", page))
        return [{"id": URL + "subfields/1702", "display_name": "Artificial Intelligence"},
                {"id": URL + "subfields/1707", "display_name": "Computer Vision and Pattern Recognition"}]

    def articles_page(self, subfield_id, year, page):
        if self.fail_after is not None and sum(c[0] == "articles" for c in self.calls) >= self.fail_after:
            raise KeyboardInterrupt
        self.calls.append(("articles", year, page))
        out = []
        for i in range(2):
            n = (year - 2017) * 4 + (page - 1) * 2 + i  # 0..7
            # one reference shared by everyone, one of its own, one to the next article of the corpus
            refs = [URL + "W900", URL + f"W{910 + n}", URL + f"W{100 + (n + 1) % 8}"]
            out.append({"id": URL + f"W{100 + n}", "publication_year": year, "referenced_works": refs})
        return out

    def works_by_ids(self, ids, include_hidden=False):
        self.calls.append(("cited_hidden" if include_hidden else "cited", tuple(ids)))
        skipped = self.absent if include_hidden else self.absent | self.hidden
        return [{"id": URL + i, "referenced_works": []} for i in ids if i not in skipped]


def stores(tmp_path, cfg):
    return (JsonlStore(tmp_path / "works.jsonl"), JsonlStore(tmp_path / "cited_works.jsonl"),
            Checkpoint(tmp_path / "checkpoint.json", query_signature(cfg)))


def corpus(tmp_path, cfg, client):
    """Download the 8 fake articles; returns the stores and the two files of identifiers not returned."""
    works, cited, ckpt = stores(tmp_path, cfg)
    ckpt.data["subfield_id"] = URL + "subfields/1702"
    download_articles(FakeApi(), client, works, ckpt, cfg)
    return works, cited, tmp_path / "cited_hidden_by_default.jsonl", tmp_path / "cited_not_found.jsonl"


def ids_in(path):
    return [json.loads(line)["id"] for line in path.read_text().splitlines()] if path.exists() else []


# ------------------------------------------------------------------ budget and estimate
def test_rate_limit_answer_loses_its_api_key_field():
    payload = {"api_key": "abc...xyz", "rate_limit": {"credits_limit": 10000, "credits_used": 1,
                                                      "credits_remaining": 9999, "credit_costs": {"list": 1}}}
    cleaned = clean_rate_limit(payload)
    assert cleaned["credits_remaining"] == 9999
    assert cleaned["credit_costs"] == {"list": 1}
    assert "abc" not in json.dumps(cleaned)


def test_estimate_before_and_after_the_articles():
    ex = load_config()["extraction"]
    costs = {"singleton": 0, "list": 1}
    est = estimate_cost(costs, ex, n_years=10, pages_left=100, lookups_left=3)
    assert est["articles"] == 100
    # 20 000 articles x 45 references, +5 % asked a second time with include_xpac, 100 per batch
    assert est["cited_max"] == 9450
    assert est["total_max"] == 9553
    assert est["total_expected"] == [4253 + 103, 6143 + 103]
    exact = estimate_cost(costs, ex, n_years=10, pages_left=0, lookups_left=0, cited_batches=124)
    assert exact["cited_exact"] and exact["total_max"] == 124
    assert estimate_cost({"list": 2}, ex, 10, 100, 3)["total_max"] == 2 * 9553


def test_plan_over_several_days():
    assert plan_days(50, 100, 29400) == [50]
    assert plan_days(9103, 4000, 29400) == [4000, 5103]
    assert plan_days(70000, 400, 29400) == [400, 29400, 29400, 10800]
    with pytest.raises(ValueError):
        plan_days(10, 0, 0)


def test_run_stops_without_download_when_budget_is_too_small(tmp_path, monkeypatch, capsys):
    cfg = copy.deepcopy(load_config())
    cfg["extraction"]["out_dir"] = str(tmp_path / "pilot")
    monkeypatch.setattr(ex_mod, "load_config", lambda: cfg)
    monkeypatch.setattr(ex_mod, "load_openalex_keys", lambda _cfg: KEYS)
    monkeypatch.setattr(ex_mod, "fetch_rate_limit", Budgets(**dict.fromkeys(KEYS, 1500)))

    class NoNetwork:
        def __init__(self, *_):
            raise AssertionError("a query was built although the budget is insufficient")

    monkeypatch.setattr(ex_mod, "PyalexApi", NoNetwork)
    code = ex_mod.run(type("Args", (), {"estimate_only": False, "max_credits": None})())
    printed = capsys.readouterr().out
    assert code == 2
    assert "BUDGET DU JOUR INSUFFISANT" in printed and "jour 2" in printed
    assert not (tmp_path / "pilot").exists()
    assert all(key not in printed for key in KEYS)


# ------------------------------------------------------------------ keys, 429 and backoff
def test_key_is_left_as_soon_as_it_reaches_its_reserve(tmp_path):
    client, ring, sleeps = make_client(tmp_path, Budgets(**{KEYS[0]: 12}), reserve=10)
    used = []
    for _ in range(4):
        client.call("t", lambda: used.append(pyalex.config.api_key) or [1])
    assert used == [KEYS[0], KEYS[0], KEYS[1], KEYS[1]]
    assert ring.switches == 1 and sleeps == []
    assert ring.charged == [2, 2, 0]


def test_429_with_exhausted_budget_switches_key_without_waiting(tmp_path):
    budgets = Budgets()
    client, ring, sleeps = make_client(tmp_path, budgets)
    budgets.left[KEYS[0]] = 0  # someone else used the key up: the next 429 is a budget 429
    fn = Flaky([http_error(429)])
    assert client.call("t", fn) == ["ok"]
    assert fn.calls == 2 and sleeps == []
    assert ring.idx == 1 and pyalex.config.api_key == KEYS[1]
    assert client.stats["http_429"] == 1 and client.stats["retries"] == 0


def test_429_per_second_limit_backs_off_exponentially(tmp_path):
    client, ring, sleeps = make_client(tmp_path)
    fn = Flaky([http_error(429), http_error(429), http_error(429)])
    assert client.call("t", fn) == ["ok"]
    assert sleeps == [2.0, 4.0, 8.0]
    assert ring.idx == 0 and ring.switches == 0
    assert client.stats["retries"] == 3


def test_backoff_is_capped_and_respects_retry_after(tmp_path):
    client, _, _ = make_client(tmp_path)
    assert client.backoff(20) == 120.0
    assert client.backoff(1, http_error(429, {"Retry-After": "30"}).response) == 30.0
    assert client.backoff(6, http_error(429, {"Retry-After": "30"}).response) == 64.0


def test_server_and_network_errors_are_retried_then_given_up(tmp_path):
    client, _, sleeps = make_client(tmp_path)
    assert client.call("t", Flaky([http_error(503), requests.ConnectionError()])) == ["ok"]
    assert sleeps == [2.0, 4.0]
    with pytest.raises(RequestFailed):
        client.call("t", Flaky([http_error(500)] * 4))
    assert client.stats["http_5xx"] == 5 and client.stats["network_errors"] == 1


def test_client_error_is_not_retried(tmp_path):
    client, _, sleeps = make_client(tmp_path)
    fn = Flaky([http_error(404)])
    with pytest.raises(RequestFailed):
        client.call("t", fn)
    assert fn.calls == 1 and sleeps == []


def test_all_keys_exhausted_stops_cleanly(tmp_path):
    budgets = Budgets()
    client, ring, _ = make_client(tmp_path, budgets)
    for key in KEYS:
        budgets.left[key] = 0
    with pytest.raises(BudgetExhausted):
        client.call("t", Flaky([http_error(429)] * 3))
    assert ring.idx == 2
    with pytest.raises(BudgetExhausted):
        client.call("t", lambda: [1])


def test_max_credits_caps_a_run(tmp_path):
    client, ring, _ = make_client(tmp_path, max_credits=2)
    client.call("t", lambda: [1])
    client.call("t", lambda: [1])
    with pytest.raises(BudgetExhausted):
        client.call("t", lambda: [1])
    assert ring.spent == 2 and ring.available() == 0


# ------------------------------------------------------------------ storage and resume
def test_truncated_last_line_is_removed(tmp_path):
    path = tmp_path / "works.jsonl"
    path.write_text('{"id": "W1"}\n{"id": "W2"}\n{"id": "W3", "ti')
    store = JsonlStore(path)
    assert store.repaired_bytes == len('{"id": "W3", "ti')
    assert store.ids == {"W1", "W2"}
    assert store.append([{"id": URL + "W2"}, {"id": URL + "W3"}]) == 1
    assert [json.loads(line)["id"] for line in path.read_text().splitlines()] == ["W1", "W2", URL + "W3"]
    assert JsonlStore.repair(path) == 0


def test_checkpoint_refuses_another_query(tmp_path, cfg):
    Checkpoint(tmp_path / "checkpoint.json", query_signature(cfg)).save()
    other = copy.deepcopy(cfg)
    other["extraction"]["sample_seed"] = 1
    assert query_signature(other) != query_signature(cfg)
    with pytest.raises(SystemExit):
        Checkpoint(tmp_path / "checkpoint.json", query_signature(other))


def test_subfield_is_found_by_name_and_checked_against_config(tmp_path, cfg):
    client, _, _ = make_client(tmp_path)
    assert resolve_subfield(FakeApi(), client, cfg) == URL + "subfields/1702"
    cfg["openalex"]["subfield"]["id"] = "subfields/9999"
    with pytest.raises(SystemExit):
        resolve_subfield(FakeApi(), client, cfg)
    cfg["openalex"]["subfield"]["name"] = "No Such Subfield"
    with pytest.raises(SystemExit):
        resolve_subfield(FakeApi(), client, cfg)


def test_articles_resume_after_interruption_without_duplicate_or_gap(tmp_path, cfg):
    client, _, _ = make_client(tmp_path)
    works, _, ckpt = stores(tmp_path, cfg)
    ckpt.data["subfield_id"] = URL + "subfields/1702"
    first = FakeApi(fail_after=3)
    with pytest.raises(KeyboardInterrupt):
        download_articles(first, client, works, ckpt, cfg)
    assert len(works.ids) == 6 and not ckpt.data["articles_done"]
    # the interruption also cut the line being written
    with open(tmp_path / "works.jsonl", "a") as fh:
        fh.write('{"id": "https://openalex.org/W999", "refe')

    works, _, ckpt = stores(tmp_path, cfg)  # a new process
    second = FakeApi()
    download_articles(second, client, works, ckpt, cfg)
    assert second.calls == [("articles", 2018, 2)]  # only the page that was missing
    lines = (tmp_path / "works.jsonl").read_text().splitlines()
    ids = [json.loads(line)["id"] for line in lines]
    assert sorted(ids) == [URL + f"W{100 + n}" for n in range(8)]
    assert ckpt.data["articles_done"]
    assert {y: s["written"] for y, s in ckpt.data["articles"].items()} == {"2017": 4, "2018": 4}

    third = FakeApi()
    download_articles(third, client, works, ckpt, cfg)
    assert third.calls == [] and len((tmp_path / "works.jsonl").read_text().splitlines()) == 8


def test_cited_works_batches_missing_ids_and_resume(tmp_path, cfg):
    client, _, _ = make_client(tmp_path)
    works, cited, hidden_path, not_found_path = corpus(tmp_path, cfg, client)

    first, second = cited_todo(works, cited, hidden_path, not_found_path)
    # W900 and W910..W917; the references to W100..W107 are in the corpus and are not requested
    assert first == ["W900", *[f"W{910 + n}" for n in range(8)]] and second == []

    api = FakeApi(absent={"W913"})
    counters = download_cited(api, client, cited, hidden_path, first, cfg["extraction"])
    batches = [c[1] for c in api.calls]
    assert sorted(batches) == [("W900", "W910", "W911"), ("W912", "W913", "W914"), ("W915", "W916", "W917")]
    assert counters["batches"] == 3 and counters["written"] == 8 and counters["absent"] == 1
    assert ids_in(hidden_path) == ["W913"] and len(cited.ids) == 8

    works, cited, _ = stores(tmp_path, cfg)  # a new process: the first pass has nothing left
    assert cited_todo(works, cited, hidden_path, not_found_path) == ([], ["W913"])


def test_works_hidden_from_the_default_listing_are_fetched_in_a_second_pass(tmp_path, cfg):
    client, _, _ = make_client(tmp_path)
    works, cited, hidden_path, not_found_path = corpus(tmp_path, cfg, client)
    api = FakeApi(absent={"W913"}, hidden={"W900", "W915"})

    first, _ = cited_todo(works, cited, hidden_path, not_found_path)
    download_cited(api, client, cited, hidden_path, first, cfg["extraction"])
    assert sorted(ids_in(hidden_path)) == ["W900", "W913", "W915"] and len(cited.ids) == 6

    first, second = cited_todo(works, cited, hidden_path, not_found_path)
    assert first == [] and second == ["W900", "W913", "W915"]
    counters = download_cited(api, client, cited, not_found_path, second, cfg["extraction"], include_hidden=True)
    assert api.calls[-1] == ("cited_hidden", ("W900", "W913", "W915"))
    assert counters["written"] == 2 and counters["absent"] == 1
    assert ids_in(not_found_path) == ["W913"] and len(cited.ids) == 8
    assert cited_todo(works, cited, hidden_path, not_found_path) == ([], [])
    log = [json.loads(line)["stage"] for line in (tmp_path / "requests_log.jsonl").read_text().splitlines()]
    assert log.count("cited") == 3 and log.count("cited_hidden") == 1


def test_include_xpac_is_sent_only_in_the_second_pass(monkeypatch):
    urls = []

    def fake_get(self, per_page=None, **_):
        urls.append(self.url)
        return []

    monkeypatch.setattr(pyalex.Works, "get", fake_get)
    api = PyalexApi(load_config())
    api.works_by_ids(["W1", "W2"])
    api.works_by_ids(["W1", "W2"], include_hidden=True)
    assert "openalex_id:W1|W2" in urls[0] and "include_xpac" not in urls[0]
    assert "openalex_id:W1|W2" in urls[1] and "include_xpac=true" in urls[1]


def test_failed_batch_is_counted_and_retried_on_the_next_run(tmp_path, cfg):
    client, _, _ = make_client(tmp_path)
    works, cited, hidden_path, not_found_path = corpus(tmp_path, cfg, client)

    class Broken(FakeApi):
        def works_by_ids(self, ids, include_hidden=False):
            if "W913" in ids:
                raise http_error(400)
            return super().works_by_ids(ids, include_hidden)

    first, _ = cited_todo(works, cited, hidden_path, not_found_path)
    counters = download_cited(Broken(), client, cited, hidden_path, first, cfg["extraction"])
    assert counters["failed_batches"] == 1 and counters["failed_ids"] == 3
    assert cited_todo(works, cited, hidden_path, not_found_path) == (["W912", "W913", "W914"], [])


def test_budget_exhausted_during_cited_stage_keeps_what_was_written(tmp_path, cfg):
    client, ring, _ = make_client(tmp_path)
    works, cited, hidden_path, not_found_path = corpus(tmp_path, cfg, client)
    ring.max_credits = ring.spent + 1  # one more request, then the cap
    cfg["extraction"]["workers"] = 1
    first, _ = cited_todo(works, cited, hidden_path, not_found_path)
    with pytest.raises(BudgetExhausted):
        download_cited(FakeApi(), client, cited, hidden_path, first, cfg["extraction"])
    assert len(cited.ids) == 3
    assert len(cited_todo(works, cited, hidden_path, not_found_path)[0]) == 6


# ------------------------------------------------------------------ secrets and query syntax
def test_no_key_value_is_written_anywhere(tmp_path, cfg):
    budgets = Budgets()
    client, ring, _ = make_client(tmp_path, budgets)
    budgets.left[KEYS[0]] = 0
    client.call("t", Flaky([http_error(429), http_error(503)]))
    (tmp_path / "run_stats.json").write_text(json.dumps({"before": ring.info, "charged": ring.charged,
                                                         "stats": dict(client.stats)}))
    log = [json.loads(line) for line in (tmp_path / "requests_log.jsonl").read_text().splitlines()]
    assert [(r["status"], r["key"]) for r in log] == [(429, 1), (503, 2), (200, 2)]
    for path in tmp_path.iterdir():
        text = path.read_text()
        assert all(key not in text for key in KEYS), path.name


def test_openalex_urls_built_by_pyalex():
    cfg = load_config()
    api = PyalexApi(cfg)
    ex = cfg["extraction"]
    query = (api._articles(URL + "subfields/1702").filter(publication_year=2017)
             .sample(ex["per_year"], seed=ex["sample_seed"]).select(ex["select"]))
    url = query.url
    for part in ("primary_topic.subfield.id:1702", "type:article", "referenced_works_count:%3E9",
                 "has_abstract:true", "publication_year:2017", "sample=2000", "seed=0",
                 ("select=id,doi,title,publication_year,abstract_inverted_index,referenced_works,authorships,"
                 "primary_location,topics,cited_by_count,is_retracted,language,type")):
        assert part in url, part
    assert "cursor" not in url
    assert "openalex_id:W1|W2|W3" in pyalex.Works().filter_or(openalex_id=["W1", "W2", "W3"]).url
