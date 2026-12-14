from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from bridge.rag2_store import ensure_rag2_db
from mule import MuleValidator
from mule.selftest import GOOD_RAW
from mule_protocol import eval_adapter
from mule_protocol.eval_adapter import raw_mule_pass, run_eval, score_text_generation

V = MuleValidator()
ROW = {"chosen": GOOD_RAW}
FENCED = "```json\n" + GOOD_RAW + "\n```"
THINK = "<think>plan the block</think>\n" + GOOD_RAW


def test_raw_mule_pass_distinguishes_clean_from_wrapped() -> None:
    assert raw_mule_pass(GOOD_RAW, V) is True
    for wrapped in (FENCED, THINK, "Sure! " + GOOD_RAW):
        assert raw_mule_pass(wrapped, V) is False
        assert eval_adapter.extract_json_object(wrapped) is not None  # the extractor still recovers the JSON
    assert raw_mule_pass("", V) is False


def test_score_text_generation_reports_raw_and_extracted() -> None:
    clean = score_text_generation(ROW, GOOD_RAW, V)
    assert clean["ok"] is True and clean["raw_mule_ok"] is True
    for wrapped in (FENCED, THINK):
        res = score_text_generation(ROW, wrapped, V)
        assert res["ok"] is True and res["raw_mule_ok"] is False  # extracted 1.0, raw 0.0
    assert score_text_generation({"expected": "[1]"}, "[1]", V)["raw_mule_ok"] is None  # canary free text: not applicable
    assert score_text_generation(ROW, GOOD_RAW)["raw_mule_ok"] is None  # no validator supplied


def _rate(texts: list) -> float:
    oks = [score_text_generation(ROW, t, V)["raw_mule_ok"] for t in texts]
    return sum(oks) / len(oks)


def test_run_eval_persists_raw_mule_pass_rate(tmp_path: Path) -> None:
    for name, texts, want in (("clean", [GOOD_RAW] * 4, 1.0), ("wrapped", [FENCED, THINK, FENCED, THINK], 0.0),
                              ("mixed", [GOOD_RAW, FENCED, GOOD_RAW, GOOD_RAW], 0.75)):
        db = tmp_path / f"{name}.sqlite"
        res = run_eval(prod_adapter="p", cand_adapter="c", holdout_path=tmp_path / "h.jsonl",
                       sft_path=tmp_path / "none.jsonl", canary_path=tmp_path / "none2.jsonl", db_path=db,
                       raw_rate_fn=lambda t=texts: _rate(t))
        assert res["raw_mule_pass_rate"] == want and res["functional_pass_at_1"] == res["cand_overall"]
        assert res["raw_mule_pass_target"] == 0.90 and res["raw_mule_pass_ok"] is (want >= 0.90)
        conn = sqlite3.connect(db)
        assert conn.execute("SELECT raw_mule_pass_rate FROM adapter_eval_telemetry ORDER BY id DESC").fetchone()[0] == want
        conn.close()
    # mock run (no raw measurement) -> NULL, never a fake 1.0
    res = run_eval(prod_adapter="p", cand_adapter="c", holdout_path=tmp_path / "h.jsonl",
                   sft_path=tmp_path / "none.jsonl", canary_path=tmp_path / "none2.jsonl", db_path=tmp_path / "m.sqlite")
    assert res["raw_mule_pass_rate"] is None and res["raw_mule_pass_ok"] is None
    conn = sqlite3.connect(tmp_path / "m.sqlite")
    assert conn.execute("SELECT raw_mule_pass_rate FROM adapter_eval_telemetry").fetchone()[0] is None
    conn.close()


def test_existing_sqlite_table_is_migrated_with_alter(tmp_path: Path) -> None:
    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(db)  # a pre-migration table without the new columns
    conn.execute("""CREATE TABLE adapter_eval_telemetry (id INTEGER PRIMARY KEY AUTOINCREMENT, evaluated_at TEXT NOT NULL,
        prod_adapter TEXT NOT NULL, cand_adapter TEXT NOT NULL, overall_pass_at_1 REAL NOT NULL, delta_vs_prod REAL NOT NULL,
        approved INTEGER NOT NULL)""")
    conn.execute("INSERT INTO adapter_eval_telemetry VALUES (1,'t','p','c',0.5,0.0,0)")
    conn.commit()
    conn.close()
    c2 = ensure_rag2_db(db)
    cols = {r[1] for r in c2.execute("PRAGMA table_info(adapter_eval_telemetry)")}
    assert {"raw_mule_pass_rate", "canary_delta"} <= cols
    assert c2.execute("SELECT raw_mule_pass_rate FROM adapter_eval_telemetry WHERE id=1").fetchone()[0] is None  # old row kept
    c2.close()
