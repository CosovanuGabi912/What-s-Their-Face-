"""Tests for eval/experiments/exp_rag.py (issue #19, Experiments 1 and 2).

Offline: small made-up data, no LM Studio, no model download. The last test checks the committed result files.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

import config

ROOT = Path(__file__).resolve().parents[1]


def _load():
    """eval/ is not a package: load the script as a module."""
    spec = importlib.util.spec_from_file_location("exp_rag", ROOT / "eval" / "experiments" / "exp_rag.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


exp_rag = _load()
Chunk = exp_rag.Chunk


# --- Spans --------------------------------------------------------------------------------------------------
def test_the_breed_section_header_is_removed_from_a_span():
    headers = ["Australian Shepherd - Exercise"]
    span = "Australian Shepherd - Exercise Like other herding breeds,\nthese dogs excel."
    assert exp_rag.clean_span(span, headers) == "like other herding breeds, these dogs excel."


@pytest.mark.parametrize("span", ["These dogs excel at herding.",
                                  "Beagle - Health problems are rare.",       # another chunk's header: text
                                  "The Australian Shepherd - Exercise note"])  # not at the start
def test_other_text_stays_in_the_span(span):
    assert exp_rag.clean_span(span, ["Australian Shepherd - Exercise"]) == exp_rag.normalise(span)


# --- Scoring ------------------------------------------------------------------------------------------------
def item(number, query, gold):
    return {"id": f"B_{number}", "part": "B", "input": {"query": query},
            "expected": {"source_chunk_ids": [gold], "gold_span": "unused"}}


ITEMS = [item(1, "first", "kb:poodle-toy:health:0"), item(2, "second", "kb:beagle:health:0")]
SPANS = {"B_1": "poodles can have eye disease.", "B_2": "beagles can have epilepsy."}
FOUND = {  # question -> what the made-up search returns
    # the same text under the wrong Poodle size comes first, the gold chunk second
    "first": [Chunk("kb:poodle-standard:health:0", "Poodles can have  EYE disease."),
              Chunk("kb:poodle-toy:health:0", "Poodles can have eye disease.")],
    "second": [Chunk("kb:beagle:window:0", "x"), Chunk("kb:beagle:window:1", "y"), Chunk("kb:beagle:window:2", "z"),
               Chunk("kb:beagle:health:0", "Beagles can have epilepsy.")],  # 4th: outside the top 3
}


def test_chunk_id_rule_is_stricter_and_stores_the_span_rate_too():
    result = exp_rag.evaluate_retrieval(ITEMS, FOUND.__getitem__, SPANS, "chunk_id")
    assert (result["hit_at_1"], result["hit_at_3"]) == (0.0, 0.5)
    assert (result["span_hit_at_1"], result["span_hit_at_3"]) == (0.5, 0.5)
    assert result["per_item"][0]["hit@3"] and not result["per_item"][0]["hit@1"]
    assert len(result["per_item"][1]["retrieved_chunk_ids"]) == 3


def test_span_rule_ignores_chunk_ids():
    result = exp_rag.evaluate_retrieval(ITEMS, FOUND.__getitem__, SPANS, "gold_span")
    assert (result["hit_at_1"], result["hit_at_3"]) == (0.5, 0.5)
    assert "span_hit_at_1" not in result and "span_hit@1" not in result["per_item"][0]


def test_unknown_hit_rule_raises():
    with pytest.raises(ValueError, match="hit rule"):
        exp_rag.evaluate_retrieval(ITEMS, FOUND.__getitem__, SPANS, "title")


# --- Result files and the command line ----------------------------------------------------------------------
def golden_item(item_id, part, text="x"):
    return {"id": item_id, "part": part, "input": {"query": text}, "expected": {}, "source_ids": []}


def write_golden(path, items, newline="\n", **dumps):
    path.write_bytes("".join(json.dumps(item, **dumps) + newline for item in items).encode("utf-8"))
    return path


USED = [golden_item("B_001", "B", "Löwchen coat?"), golden_item("B_002", "B"), golden_item("C_001", "C")]


def fingerprint(path, experiment):
    return exp_rag.items_sha256(exp_rag.load_golden(path, *exp_rag.PARTS[experiment]))


def test_experiments_use_these_parts():
    assert exp_rag.PARTS == {1: ("B",), 2: ("B",), 3: ("B", "C")}


@pytest.mark.parametrize("experiment", [1, 2, 3])
def test_the_fingerprint_ignores_everything_but_the_used_items(tmp_path, experiment):
    plain = write_golden(tmp_path / "plain.jsonl", USED, ensure_ascii=False)
    expected = fingerprint(plain, experiment)
    grown = [golden_item("D_001", "D"), *USED, golden_item("E_001", "E")]  # other parts added, as in #30
    reordered = [{key: item[key] for key in reversed(list(item))} for item in reversed(USED)]
    variants = [write_golden(tmp_path / "grown.jsonl", grown, ensure_ascii=False),
                write_golden(tmp_path / "windows.jsonl", USED, newline="\r\n", ensure_ascii=False),
                write_golden(tmp_path / "escaped.jsonl", USED, separators=(",", ":")),
                write_golden(tmp_path / "reordered.jsonl", reordered)]
    bom = tmp_path / "bom.jsonl"
    bom.write_bytes(b"\xef\xbb\xbf" + plain.read_bytes())
    assert [fingerprint(path, experiment) for path in [*variants, bom]] == [expected] * 5


def test_the_fingerprint_changes_with_the_used_items_only(tmp_path):
    plain = write_golden(tmp_path / "plain.jsonl", USED)
    edited_b = write_golden(tmp_path / "b.jsonl", [golden_item("B_001", "B", "new question"), *USED[1:]])
    edited_c = write_golden(tmp_path / "c.jsonl", [*USED[:2], golden_item("C_001", "C", "new message")])
    more_b = write_golden(tmp_path / "more.jsonl", [*USED, golden_item("B_003", "B")])
    for experiment in (1, 2, 3):
        assert fingerprint(edited_b, experiment) != fingerprint(plain, experiment) != fingerprint(more_b, experiment)
    assert fingerprint(edited_c, 2) == fingerprint(plain, 2)  # Part C is not used by experiments 1 and 2
    assert fingerprint(edited_c, 3) != fingerprint(plain, 3)


def test_the_fingerprint_is_a_fixed_value():
    """The same on every machine: a literal, so a change of the canonical form cannot go unnoticed."""
    canonical = '[{"a":"Löwchen","id":"B_1"},{"a":1,"id":"B_2"}]'
    assert exp_rag.items_sha256([{"id": "B_2", "a": 1}, {"a": "Löwchen", "id": "B_1"}]) == \
        hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_result_has_the_issue_format_with_experiment_3_fields_null(tmp_path):
    golden = write_golden(tmp_path / "golden.jsonl", USED, newline="\r\n")
    result = exp_rag.result_file(1, "section_chunks", {"hit_at_1": 0.5, "hit_at_3": 1.0, "avg_seconds": 0.1,
                                                       "num_items": 2}, golden)
    assert list(result)[:9] == ["experiment", "variant", *exp_rag.METRICS]
    assert [result[key] for key in ("correct_facts", "valid_citations", "correct_idontknow", "avg_slm_calls")] == [None] * 4
    assert result["num_items"] == 2
    assert (result["golden_parts"], result["golden_items_sha256"]) == (["B"], fingerprint(golden, 1))
    assert exp_rag.result_file(3, "basic", {}, golden)["golden_parts"] == ["B", "C"]
    write_golden(golden, USED)  # the same file with LF
    assert result["golden_sha256"] == exp_rag.golden_sha256(golden)


def test_variants_of_experiments_1_and_2_and_their_defaults():
    assert list(exp_rag.EXPERIMENTS[1]) == ["section_chunks", "windows_90w"]
    assert list(exp_rag.EXPERIMENTS[2]) == ["nomic", "bge", "bm25"]


def test_main_writes_one_result_file_and_a_new_experiment_only_needs_a_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(exp_rag, "data_mismatch", lambda collections: None)
    monkeypatch.setitem(exp_rag.EXPERIMENTS, 3, {"basic": lambda items: {
        "hit_at_1": 1.0, "hit_at_3": 1.0, "correct_facts": 0.5, "avg_seconds": 2.0, "num_items": len(items)}})
    output = tmp_path / "out" / "exp_3_basic.json"
    exp_rag.main(["--experiment", "3", "--output", str(output)])
    result = json.loads(output.read_text(encoding="utf-8"))
    items = exp_rag.load_golden(config.GOLDEN_PATH, "B", "C")
    assert {item["part"] for item in items} == {"B", "C"}
    assert (result["experiment"], result["variant"], result["correct_facts"], result["num_items"]) == \
        (3, "basic", 0.5, len(items))
    assert result["golden_items_sha256"] == exp_rag.items_sha256(items)


@pytest.mark.parametrize("arguments, message", [(["--experiment", "3"], "not implemented"),
                                                (["--experiment", "2", "--variant", "tfidf"], "no variant")])
def test_main_rejects_what_does_not_exist(arguments, message):
    with pytest.raises(SystemExit, match=message):
        exp_rag.main(arguments)


def test_main_stops_on_out_of_date_data(monkeypatch):
    monkeypatch.setattr(exp_rag, "data_mismatch", lambda collections: "MISMATCH old data")
    with pytest.raises(SystemExit, match="MISMATCH old data"):
        exp_rag.main(["--experiment", "2", "--variant", "bm25"])


# --- BM25 and bge -------------------------------------------------------------------------------------------
def test_bm25_ranks_by_the_words_of_the_question():
    ids = ["kb:a:x:0", "kb:b:x:0", "kb:c:x:0", "kb:d:x:0", "kb:e:x:0"]
    documents = ["Beagle - Health\nepilepsy", "Shiba Inu - History\nfrom Japan", "Akita - History\nfrom Japan",
                 "Pug - Overview\nsmall", "Boxer - Overview\nlarge"]
    retrieve = exp_rag.bm25_retriever(ids, documents)
    assert retrieve("Where is the SHIBA INU from?")[0] == Chunk("kb:b:x:0", documents[1])
    assert [c.chunk_id for c in retrieve("zebra")] == ids[:3]  # all equal: ordered by chunk ID


@pytest.fixture
def bge_dir(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    monkeypatch.setattr(config, "CHROMA_EXPERIMENTS_DIR", tmp_path / "experiments")
    return tmp_path / "experiments"


class FakeEncoder:
    def __init__(self):
        self.seen: list[str] = []

    def __call__(self, texts):
        self.seen += texts
        return [[1.0, 0.0] if "beagle" in text.casefold() else [0.0, 1.0] for text in texts]


IDS = ["kb:akita:overview:0", "kb:beagle:overview:0"]
DOCUMENTS = ["Akita - Overview\ntext", "Beagle - Overview\ntext"]
METADATAS = [{"breed": "Akita"}, {"breed": "Beagle"}]


def test_only_questions_get_the_bge_instruction(bge_dir):
    encoder = FakeEncoder()
    collection = exp_rag.bge_collection(IDS, DOCUMENTS, METADATAS, encoder)
    assert encoder.seen == DOCUMENTS
    chunks = exp_rag.bge_retriever(collection, encoder)("beagle health")
    assert encoder.seen[-1] == "Represent this sentence for searching relevant passages: beagle health"
    assert chunks[0] == Chunk("kb:beagle:overview:0", DOCUMENTS[1])


def test_bge_collection_is_reused_until_the_chunks_change(bge_dir):
    encoder = FakeEncoder()
    exp_rag.bge_collection(IDS, DOCUMENTS, METADATAS, encoder)
    encoder.seen.clear()
    exp_rag.bge_collection(IDS, DOCUMENTS, METADATAS, encoder)
    assert encoder.seen == []  # reused
    changed = [DOCUMENTS[0], "Beagle - Overview\nnew text"]
    collection = exp_rag.bge_collection(IDS, changed, METADATAS, encoder)
    assert encoder.seen == changed and collection.get(ids=[IDS[1]])["documents"] == [changed[1]]
    collection.delete(ids=[IDS[0]])  # an interrupted build
    assert exp_rag.bge_collection(IDS, changed, METADATAS, encoder).count() == 2


def test_the_experiment_data_stays_out_of_the_team_data():
    from shared import data_check

    assert config.CHROMA_EXPERIMENTS_DIR not in (config.CHROMA_KNOWLEDGE_DIR, config.CHROMA_LISTINGS_DIR)
    assert "knowledge_bge" not in data_check.COLLECTIONS
    assert "knowledge_bge" not in (config.DATA_DIR / "ingestion_manifest.json").read_text(encoding="utf-8")
    assert "data/chroma_experiments/" in (config.ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


# --- The committed results ----------------------------------------------------------------------------------
@pytest.mark.parametrize("experiment, name", [(e, n) for e in (1, 2) for n in exp_rag.EXPERIMENTS[e]])
def test_committed_result_files(experiment, name):
    result = json.loads((exp_rag.RESULTS_DIR / f"exp_{experiment}_{name}.json").read_text(encoding="utf-8"))
    items = exp_rag.load_golden(config.GOLDEN_PATH, *exp_rag.PARTS[experiment])
    assert (result["experiment"], result["variant"], result["num_items"]) == (experiment, name, len(items))
    # golden_sha256 (the whole file, issue #19) is recorded but not compared: it changes when other parts are added
    assert re.fullmatch(r"[0-9a-f]{64}", result["golden_sha256"])
    assert result["golden_parts"] == list(exp_rag.PARTS[experiment])
    assert result["golden_items_sha256"] == exp_rag.items_sha256(items)
    assert all(result[key] is None for key in ("correct_facts", "valid_citations", "correct_idontknow", "avg_slm_calls"))
    assert 0 <= result["hit_at_1"] <= result["hit_at_3"] <= 1
    for key, per_item in (("hit_at_1", "hit@1"), ("hit_at_3", "hit@3")):
        assert result[key] == round(sum(row[per_item] for row in result["per_item"]) / len(items), 4)
    assert ("span_hit_at_3" in result) == (experiment == 2)
