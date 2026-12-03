"""RAG experiments on the golden dataset (issue #19). One run = one variant = one result file.

    python eval/experiments/exp_rag.py --experiment 1 --variant section_chunks
    python eval/experiments/exp_rag.py --experiment 1 --variant windows_90w
    python eval/experiments/exp_rag.py --experiment 2 --variant nomic
    python eval/experiments/exp_rag.py --experiment 2 --variant bge
    python eval/experiments/exp_rag.py --experiment 2 --variant bm25

--golden defaults to eval/golden.jsonl, --output to eval/results/exp_<experiment>_<variant>.json. Without --variant
the first variant of the experiment runs. Needs the team data (README.md, 'How to run') and, for the nomic variants,
LM Studio with the embedding model.

Experiments 1 and 2 measure retrieval on Part B: the 3 best chunks for the question alone (no breed or section
filter), one change at a time.

    1, chunking:   section chunks vs 90-word windows, both embedded with nomic. A hit: a retrieved chunk contains
                   the item's gold_span (window IDs differ from section chunk IDs). The "<Breed> - <Section>" header
                   that starts many spans is removed first, for both variants: windows never contain it.
    2, embeddings: nomic vs bge-small-en-v1.5 vs BM25 over the same section chunks. A hit: a retrieved chunk ID is in
                   expected.source_chunk_ids (as in eval/run_eval.py --part B). The span rule of experiment 1 is
                   also stored, as span_hit_at_1 / span_hit_at_3.

bge-small-en-v1.5 runs locally with transformers. Its collection "knowledge_bge" lives in
config.CHROMA_EXPERIMENTS_DIR, outside the team data (not in the manifest or the data zip), and is rebuilt when the
section chunks or the model change.

Which golden data a result is based on: golden_sha256 is the hash of the whole golden.jsonl (issue #19), which
changes whenever any part grows. golden_items_sha256 covers only the items of the experiment's golden_parts (PARTS),
whatever else is in the file, so it is the one to compare: it changes only when those items change.

How to add Experiment 3
-----------------------
Basic, corrective and agentic RAG on Part B and Part C. Use the project's agent model, config.AGENT_MODEL_ID
(AGENT_MODEL in .env, default qwen3-4b), loaded in LM Studio besides the embedding model. A different model can change
the results, so name the model used in eval/results/rag_experiment_summary.md.

1. Register the variants "basic", "corrective" and "agentic" here with @variant(3, "<name>"), in that order (the
   first one is the default). A runner is `run(items) -> dict`: it returns the metrics it measures under the names in
   METRICS, plus any extra fields such as per_item. result_file() adds experiment, variant, golden_sha256,
   golden_items_sha256 and golden_parts, and sets the metrics that were not returned to null.
2. Nothing to do for loading or hashing: PARTS[3] is ("B", "C"), so an Experiment 3 runner receives both parts (each
   item has a "part" field) and its fingerprint covers both.
3. Implement agent/corrective_rag.py (the model checks the retrieved chunks and rewrites the query once if needed)
   and agent/agentic_rag.py (the model picks the collection and filters, at most config.MAX_SEARCHES_PER_QUESTION
   searches).
4. Fill correct_facts, valid_citations, correct_idontknow and avg_slm_calls (also hit_at_1, hit_at_3, avg_seconds).
5. Run the three variants, which write eval/results/exp_3_<variant>.json, and write
   eval/results/rag_experiment_summary.md: the language model used, every variant of Experiments 1-3 with its
   metrics, and the best variant of each experiment with the reasoning.
6. In tests/test_exp_rag.py, update the test that expects Experiment 3 to be "not implemented" and add the new
   result files to test_committed_result_files.

Minimal example of a registered variant (answer_with_basic_rag stands for your own code):

    @variant(3, "basic")
    def run_basic(items: list[dict]) -> dict:
        started = time.perf_counter()
        answers = [answer_with_basic_rag(item) for item in items]  # Part B and Part C items
        return {"correct_facts": ...,       # a rate from 0 to 1, as are the next two
                "valid_citations": ...,
                "correct_idontknow": ...,
                "avg_slm_calls": 1.0,       # language model calls per question
                "avg_seconds": round((time.perf_counter() - started) / len(items), 4),
                "num_items": len(items),
                "per_item": answers}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from mcp_server.tools import knowledge  # noqa: E402
from shared.data_check import data_mismatch  # noqa: E402
from shared.schemas import GoldenItem  # noqa: E402

TOP_K = config.SEARCH_TOP_K
RESULTS_DIR = config.EVAL_DIR / "results"
# Every result file has these, in this order (issue #19); null when the experiment does not measure it
METRICS = ("hit_at_1", "hit_at_3", "correct_facts", "valid_citations", "correct_idontknow", "avg_slm_calls",
           "avg_seconds")

BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "  # queries only (model card)
BGE_MAX_TOKENS = 512
BGE_BATCH = 32
BGE_COLLECTION = "knowledge_bge"

# The golden parts each experiment uses: its runners get these items, and golden_items_sha256 covers exactly them
PARTS: dict[int, tuple[str, ...]] = {1: ("B",), 2: ("B",), 3: ("B", "C")}

# experiment -> variant -> runner. The first variant of an experiment is its default.
EXPERIMENTS: dict[int, dict[str, Callable[[list[dict]], dict]]] = {}


def variant(experiment: int, name: str):
    def register(runner):
        EXPERIMENTS.setdefault(experiment, {})[name] = runner
        return runner
    return register


# --- Golden items and hit rules -----------------------------------------------------------------------------
def golden_sha256(path: Path) -> str:
    """SHA-256 of the file with CRLF turned into LF, so every checkout gets the same value."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_golden(path: Path, *parts: str) -> list[dict]:
    """The items of these parts, in file order."""
    lines = path.read_text(encoding="utf-8-sig").split("\n")  # not splitlines(): U+2028 may be inside a string
    items = [json.loads(line) for line in lines if line.strip()]
    selected = [item for item in items if item.get("part") in parts]
    for item in selected:
        GoldenItem.model_validate(item)
    return selected


def items_sha256(items: list[dict]) -> str:
    """Fingerprint of golden items by content alone, the same on every OS: sorted by ID and written as canonical
    JSON, so line endings, item order, key order and spacing in golden.jsonl do not matter."""
    canonical = json.dumps(sorted(items, key=lambda item: item["id"]), sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalise(text: str) -> str:
    """Case and runs of white space do not matter when looking for a span."""
    return " ".join(text.split()).casefold()


def clean_span(span: str, headers: list[str]) -> str:
    """The normalised span without a leading "<Breed> - <Section>" header of its gold chunk."""
    text = normalise(span)
    for header in map(normalise, headers):
        if text.startswith(header + " "):
            return text[len(header):].strip()
    return text


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str


Retriever = Callable[[str], list[Chunk]]  # question -> the best chunks, best first


def section_chunks() -> tuple[list[str], list[str], list[dict]]:
    """IDs, documents and metadata of the section-chunked collection, sorted by ID."""
    collection = knowledge._collection(knowledge.KNOWLEDGE_COLLECTION)
    data = collection.get(include=["documents", "metadatas"])
    rows = sorted(zip(data["ids"], data["documents"], data["metadatas"]))
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


def gold_spans(items: list[dict]) -> dict[str, str]:
    """{item ID: cleaned gold span}; the header to remove comes from the item's gold chunk."""
    ids, _, metadatas = section_chunks()
    headers = {chunk_id: f"{meta['breed']} - {meta['section']}" for chunk_id, meta in zip(ids, metadatas)}
    spans = {}
    for item in items:
        gold = item["expected"]["source_chunk_ids"]
        unknown = [chunk_id for chunk_id in gold if chunk_id not in headers]
        if unknown:
            raise RuntimeError(f"{item['id']}: gold chunk {unknown} is not in the knowledge collection")
        spans[item["id"]] = clean_span(item["expected"]["gold_span"], [headers[chunk_id] for chunk_id in gold])
    return spans


def evaluate_retrieval(items: list[dict], retrieve: Retriever, spans: dict[str, str], hit_rule: str) -> dict:
    """hit@1 and hit@3 over `items`, by "chunk_id" or by "gold_span"; both rules are recorded per item."""
    if hit_rule not in ("chunk_id", "gold_span"):
        raise ValueError(f"unknown hit rule: {hit_rule!r}")
    retrieve(items[0]["input"]["query"])  # load models and open the database before the clock starts
    per_item = []
    for item in items:
        query, gold = item["input"]["query"], item["expected"]["source_chunk_ids"]
        started = time.perf_counter()
        chunks = retrieve(query)[:TOP_K]
        seconds = time.perf_counter() - started
        by_id = [chunk.chunk_id in gold for chunk in chunks]
        by_span = [spans[item["id"]] in normalise(chunk.text) for chunk in chunks]
        row = {"id": item["id"], "query": query, "expected_chunk_ids": gold,
               "retrieved_chunk_ids": [chunk.chunk_id for chunk in chunks],
               "retrieved_words": sum(len(chunk.text.split()) for chunk in chunks), "seconds": round(seconds, 4),
               "span_hit@1": any(by_span[:1]), "span_hit@3": any(by_span)}
        hits = by_span if hit_rule == "gold_span" else by_id
        row.update({"hit@1": any(hits[:1]), "hit@3": any(hits)})
        per_item.append(row)

    def mean(key: str, digits: int = 4) -> float:
        return round(sum(row[key] for row in per_item) / len(per_item), digits)

    result = {"hit_at_1": mean("hit@1"), "hit_at_3": mean("hit@3"), "avg_seconds": mean("seconds"),
              "part": "B", "num_items": len(per_item), "top_k": TOP_K, "hit_rule": hit_rule,
              "avg_retrieved_words": mean("retrieved_words", 1)}
    if hit_rule == "chunk_id":
        result.update({"span_hit_at_1": mean("span_hit@1"), "span_hit_at_3": mean("span_hit@3")})
    else:  # the span is the rule itself: no second copy of it
        for row in per_item:
            del row["span_hit@1"], row["span_hit@3"]
    return {**result, "per_item": per_item}


# --- Retrievers ---------------------------------------------------------------------------------------------
def nomic_retriever(collection_name: str) -> Retriever:
    """The search_knowledge tool's own search (nomic through LM Studio), on the given collection."""
    def retrieve(query: str) -> list[Chunk]:
        out = knowledge._search(query, collection_name=collection_name, top_k=TOP_K)
        return [Chunk(c.chunk_id, c.text) for c in out.chunks]
    return retrieve


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def bm25_retriever(ids: list[str], documents: list[str]) -> Retriever:
    """BM25 (rank_bm25, default parameters) on lowercase word tokens, no stemming or stop words."""
    from rank_bm25 import BM25Okapi

    index = BM25Okapi([tokenize(document) for document in documents])

    def retrieve(query: str) -> list[Chunk]:
        scores = index.get_scores(tokenize(query))
        best = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))[:TOP_K]  # ties: by chunk ID
        return [Chunk(ids[i], documents[i]) for i in best]
    return retrieve


class BgeEncoder:
    """bge-small-en-v1.5 on the CPU: the [CLS] vector, normalised to length 1."""

    def __init__(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL, revision=BGE_REVISION)
        self.model = AutoModel.from_pretrained(BGE_MODEL, revision=BGE_REVISION).eval()

    def __call__(self, texts: list[str]) -> list[list[float]]:
        import torch

        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=BGE_MAX_TOKENS, return_tensors="pt")
        with torch.inference_mode():
            first = self.model(**batch).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(first, dim=1).tolist()

    def too_long(self, texts: list[str]) -> int:
        """How many texts are cut at BGE_MAX_TOKENS."""
        return sum(len(ids) > BGE_MAX_TOKENS for ids in self.tokenizer(texts, truncation=False)["input_ids"])


def chunks_digest(ids: list[str], documents: list[str]) -> str:
    return hashlib.sha256(json.dumps([ids, documents], ensure_ascii=False).encode("utf-8")).hexdigest()


def bge_collection(ids: list[str], documents: list[str], metadatas: list[dict], encode):
    """The knowledge_bge collection for exactly these chunks and this model: reused, or built again."""
    import chromadb

    config.CHROMA_EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.CHROMA_EXPERIMENTS_DIR))
    wanted = {"model": BGE_MODEL, "revision": BGE_REVISION, "chunks_sha256": chunks_digest(ids, documents)}
    collection = client.get_or_create_collection(BGE_COLLECTION, metadata={"hnsw:space": "cosine", **wanted})
    current = all((collection.metadata or {}).get(key) == value for key, value in wanted.items())
    if current and collection.count() == len(ids):
        return collection
    client.delete_collection(BGE_COLLECTION)  # other chunks, another model or an interrupted build
    collection = client.create_collection(BGE_COLLECTION, metadata={"hnsw:space": "cosine", **wanted})
    print(f"Building {BGE_COLLECTION} ({len(ids)} chunks) in {config.CHROMA_EXPERIMENTS_DIR}...", file=sys.stderr)
    for start in range(0, len(ids), BGE_BATCH):
        part = slice(start, start + BGE_BATCH)
        collection.add(ids=ids[part], documents=documents[part], metadatas=metadatas[part],
                       embeddings=encode(documents[part]))  # documents get no instruction
    return collection


def bge_retriever(collection, encode) -> Retriever:
    def retrieve(query: str) -> list[Chunk]:
        found = collection.query(query_embeddings=encode([BGE_QUERY_INSTRUCTION + query]), n_results=TOP_K,
                                 include=["documents"])
        return [Chunk(chunk_id, text) for chunk_id, text in zip(found["ids"][0], found["documents"][0])]
    return retrieve


# --- Experiments 1 and 2 ------------------------------------------------------------------------------------
def _nomic_run(items: list[dict], collection_name: str, hit_rule: str) -> dict:
    spans = gold_spans(items)
    result = evaluate_retrieval(items, nomic_retriever(collection_name), spans, hit_rule)
    if hit_rule == "gold_span":  # spans that no chunk of this collection holds: misses whatever the search does
        documents = [normalise(d) for d in knowledge._collection(collection_name).get(include=["documents"])["documents"]]
        result["items_without_a_chunk_holding_the_span"] = [
            item["id"] for item in items if not any(spans[item["id"]] in d for d in documents)]
    settings = {"collection": collection_name, "retriever": "nomic-embed-text-v1.5 through LM Studio",
                "query_prefix": config.EMBED_QUERY_PREFIX}
    return {**result, "settings": settings}


@variant(1, "section_chunks")
def run_section_chunks(items: list[dict]) -> dict:
    return _nomic_run(items, knowledge.KNOWLEDGE_COLLECTION, "gold_span")


@variant(1, "windows_90w")
def run_windows(items: list[dict]) -> dict:
    return _nomic_run(items, "knowledge_90w", "gold_span")


@variant(2, "nomic")
def run_nomic(items: list[dict]) -> dict:
    return _nomic_run(items, knowledge.KNOWLEDGE_COLLECTION, "chunk_id")


@variant(2, "bge")
def run_bge(items: list[dict]) -> dict:
    ids, documents, metadatas = section_chunks()
    encoder = BgeEncoder()
    collection = bge_collection(ids, documents, metadatas, encoder)
    result = evaluate_retrieval(items, bge_retriever(collection, encoder), gold_spans(items), "chunk_id")
    settings = {"collection": BGE_COLLECTION, "retriever": f"{BGE_MODEL} with transformers on the CPU",
                "revision": BGE_REVISION, "query_prefix": BGE_QUERY_INSTRUCTION,
                "chunks_cut_at_max_tokens": encoder.too_long(documents), "max_tokens": BGE_MAX_TOKENS}
    return {**result, "settings": settings}


@variant(2, "bm25")
def run_bm25(items: list[dict]) -> dict:
    ids, documents, _ = section_chunks()
    result = evaluate_retrieval(items, bm25_retriever(ids, documents), gold_spans(items), "chunk_id")
    settings = {"collection": knowledge.KNOWLEDGE_COLLECTION, "retriever": "rank_bm25 BM25Okapi, in memory",
                "tokens": "lowercase words, no stemming or stop words"}
    return {**result, "settings": settings}


# --- Result files -------------------------------------------------------------------------------------------
def result_file(experiment: int, name: str, measured: dict, golden: Path) -> dict:
    """The issue's output format first (unmeasured metrics are null), then everything else the runner returned."""
    parts = PARTS[experiment]
    head = {"experiment": experiment, "variant": name, **{metric: measured.get(metric) for metric in METRICS},
            "golden_sha256": golden_sha256(golden),
            "golden_items_sha256": items_sha256(load_golden(golden, *parts)), "golden_parts": list(parts)}
    return {**head, **{key: value for key, value in measured.items() if key not in head}}


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--variant", help="default: the first variant of the experiment")
    parser.add_argument("--golden", type=Path, default=config.GOLDEN_PATH)
    parser.add_argument("--output", type=Path, help="default: eval/results/exp_<experiment>_<variant>.json")
    args = parser.parse_args(argv)

    variants = EXPERIMENTS.get(args.experiment)
    if not variants:
        sys.exit(f"Experiment {args.experiment} is not implemented yet (see the notes at the top of this file).")
    name = args.variant or next(iter(variants))
    if name not in variants:
        sys.exit(f"Experiment {args.experiment} has no variant {name!r}: choose one of {', '.join(variants)}.")
    mismatch = data_mismatch(["knowledge", "knowledge_90w"])
    if mismatch:  # numbers from other data could not be compared with anyone else's
        sys.exit(mismatch)
    items = load_golden(args.golden, *PARTS[args.experiment])
    missing = sorted(set(PARTS[args.experiment]) - {item["part"] for item in items})
    if missing:
        sys.exit(f"No Part {', '.join(missing)} items in {args.golden}")

    result = result_file(args.experiment, name, variants[name](items), args.golden)
    output = args.output or RESULTS_DIR / f"exp_{args.experiment}_{name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Experiment {args.experiment}, {name}: hit@1 {result['hit_at_1']:.1%}, hit@3 {result['hit_at_3']:.1%}, "
          f"{result['avg_seconds']:.3f} s per question. Written to {output}")


if __name__ == "__main__":
    main()
