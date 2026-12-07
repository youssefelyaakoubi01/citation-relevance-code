import hashlib

import pyarrow.parquet as pq
import pytest

from citation_relevance.utils.config import ENV_FILE, existing_data_dir, load_config, load_openalex_keys

KEY_NAMES = ["OPENALEX_API_KEY", "OPENALEX_API_KEY_2", "OPENALEX_API_KEY_3"]


def test_project_parameters():
    cfg = load_config()
    oa = cfg["openalex"]
    assert oa["subfield"]["name"] == "Artificial Intelligence"
    assert (oa["year_start"], oa["year_end"]) == (2017, 2026)
    assert oa["pilot_size"] == 20000
    assert cfg["seeds"] == [0, 1, 2, 3, 4]
    assert oa["api_key_envs"] == KEY_NAMES
    assert oa["on_key_exhausted"] == "next_key"


def test_config_holds_no_secret():
    text = (ENV_FILE.parent / "configs" / "config.yaml").read_text()
    # a boolean is asserted, so a failure never prints a key
    leaked = any(key in text for key in load_openalex_keys())
    assert not leaked, "an API key value is written in config.yaml"


def test_keys_are_ordered_and_empty_ones_skipped(tmp_path, monkeypatch):
    for name in KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text("OPENALEX_API_KEY_3=ccc\nOPENALEX_API_KEY=aaa\nOPENALEX_API_KEY_2=\n")
    assert load_openalex_keys(env_file=env) == ["aaa", "ccc"]
    env.write_text("OPENALEX_API_KEY=aaa\nOPENALEX_API_KEY_2=bbb\nOPENALEX_API_KEY_3=aaa\n")
    assert load_openalex_keys(env_file=env) == ["aaa", "bbb"]


def test_environment_variable_overrides_file(tmp_path, monkeypatch):
    for name in KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text("OPENALEX_API_KEY=aaa\n")
    monkeypatch.setenv("OPENALEX_API_KEY", "zzz")
    assert load_openalex_keys(env_file=env) == ["zzz"]
    assert load_openalex_keys(env_file=tmp_path / "missing") == ["zzz"]


@pytest.mark.skipif(not ENV_FILE.is_file(), reason=".env not present on this machine")
def test_local_env_has_three_distinct_keys():
    # only counts are compared, so a failure never prints a key
    n_distinct = len({hashlib.sha256(k.encode()).hexdigest() for k in load_openalex_keys()})
    assert n_distinct == 3


@pytest.mark.skipif(not existing_data_dir().is_dir(), reason="impactgnn data not present on this machine")
def test_existing_data_is_readable():
    raw = existing_data_dir()
    works = {"id", "year", "title", "subfield", "refs"}
    expected = {
        "sample.parquet": works | {"abstract"},
        "fresh_sample.parquet": works | {"abstract"},
        "seed_works.parquet": works | {"abstract"},
        "refs.parquet": works,
        "fresh_refs.parquet": works,
        "node_ref_texts.parquet": {"id", "abstract"},
        "fresh_ref_texts.parquet": {"id", "abstract"},
    }
    for name, columns in expected.items():
        meta = pq.ParquetFile(raw / name)
        assert meta.metadata.num_rows > 0, name
        assert columns <= set(meta.schema_arrow.names), name
