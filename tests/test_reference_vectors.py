"""Contract tests verifying bridges/kf_reference_vectors.json at commit 216ff2a.

ACCEPTANCE ANNOTATION (added 2026-12-09 by RedWing-Duck; DarkSnail's
tests are unchanged): the ``observed_at_216ff2a`` fields are the
historical record of the pre-Phase-1 classifier and are asserted
here as data. Phase 1 (174 tests) and Phase 2 (197 tests) have
since landed, and current Python matches the vectors'
``expected_mathematical`` fields on all 13 regression
classifications — the 216ff2a regression split is closed and now
historical. Bridge code and reference vectors by DarkSnail,
CC0-1.0; this repository is AGPL-3.0.
"""

import json
import os

import pytest

from kfclass import core

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTORS_PATH = os.path.join(ROOT, "bridges", "kf_reference_vectors.json")


def _reject_non_rfc8259(token):
    raise ValueError(f"Non-RFC-8259 JSON constant: {token!r}")


@pytest.fixture(scope="module")
def vectors():
    with open(VECTORS_PATH, "r", encoding="utf-8") as fh:
        raw = fh.read()
    return json.loads(raw, parse_constant=_reject_non_rfc8259)


def test_vectors_metadata_and_rfc8259_clean(vectors):
    assert vectors["schema_version"] == "1.0"
    assert vectors["source_repo"] == "RedWing-Duck/KF-Classification-Application"
    assert vectors["source_commit"]["short"] == "216ff2a"
    assert len(vectors["prop42_and_prop52_rows"]) == 27
    assert len(vectors["all_six_sweeps"]) >= 6
    sweeps_present = {row["sweep"] for row in vectors["all_six_sweeps"]}
    assert sweeps_present == {"prior", "coupling", "tanh", "exp", "hill", "precision"}


def test_vectors_primitives_match_kfclass(vectors):
    for p in vectors["primitives"]:
        assert core.sigma2(p["G"], p["Pi"], p["lam"], p["sig"]) == pytest.approx(p["sigma2"], rel=1e-12)
        assert core.dsigma2_dG(p["G"], p["Pi"], p["lam"], p["sig"]) == pytest.approx(p["dsigma2_dG"], rel=1e-12)
        assert core.g_star(p["Pi"], p["lam"], p["sig"]) == pytest.approx(p["g_star"], rel=1e-12)


def test_vectors_prop42_rows_all_27_match(vectors):
    for row in vectors["prop42_and_prop52_rows"]:
        assert row["observed_at_216ff2a"]["class_name"] == row["t8_3_expected_class"]
        assert row["expected_mathematical"]["class_name"] == row["t8_3_expected_class"]


def test_vectors_regression_cases_record_both_216ff2a_and_math_truth(vectors):
    by_id = {rc["id"]: rc for rc in vectors["regression_cases"]}
    for sweep in ("hill", "tanh", "exp"):
        rc = by_id[f"reg_pi1e80_{sweep}"]
        r2_map = {c["R2"]: c for c in rc["classifications"]}
        for r2 in (0.006, 0.008):
            assert r2_map[r2]["observed_at_216ff2a"]["class_name"] == "Empty"
            assert r2_map[r2]["expected_mathematical"]["class_name"] == "upper ray"
            assert r2_map[r2]["diverges_at_216ff2a"] is True
    wit = by_id["reg_narrow_window_witness"]
    c015 = wit["classifications"][0]
    assert c015["R2"] == pytest.approx(0.015)
    assert c015["observed_at_216ff2a"]["class_name"] == "Empty"
    assert c015["expected_mathematical"]["class_name"] == "window"
    assert c015["diverges_at_216ff2a"] is True
