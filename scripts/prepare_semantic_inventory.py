#!/usr/bin/env python3
"""CPU-only source inventory; all research outputs remain on approved storage."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from schema_study.datasets.source_identification import prepare_source_inventory
from schema_study.semantics.semantic_evaluation import certainty_requests, stable_hash, VERSION


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--corpus", choices=["biored", "bc8"], required=True)
    parser.add_argument("--source-version", required=True)
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--approved-output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-heldout-inventory", action="store_true")
    args = parser.parse_args()
    if not set(args.splits) <= {"train", "dev"} and not args.allow_heldout_inventory:
        parser.error("Held-out inventory requires explicit upstream acceptance/authorisation")
    output, approved = args.output.resolve(), args.approved_output_root.resolve()
    repo = Path(__file__).resolve().parents[1]
    if output == approved or approved not in output.parents or repo == output or repo in output.parents:
        parser.error("Output must be a new child of approved storage, outside the code checkout")
    if output.exists():
        parser.error("Output exists; choose a new run directory")
    files = {name: args.prepared / name for name in ("documents.jsonl", "entities.jsonl", "candidates.parquet")}
    if not all(p.is_file() for p in files.values()):
        parser.error("Prepared source files missing; do not reconstruct from predictions")
    # The only optional dependency is Arrow for existing prepared candidates.
    import pyarrow.parquet as pq
    selected = [row for row in jsonl(files["documents.jsonl"]) if row["split"] in args.splits]
    documents = {str(row["document_id"]): row for row in selected}
    if len(documents) != len(selected) or not documents:
        raise ValueError("Duplicate/empty document population")
    mentions, candidates = defaultdict(list), defaultdict(list)
    for row in jsonl(files["entities.jsonl"]):
        if str(row["document_id"]) in documents:
            mentions[str(row["document_id"])].append(row)
    table = pq.read_table(files["candidates.parquet"], filters=[("split", "in", args.splits)],
                          columns=["candidate_id", "document_id", "mention_ids_1", "mention_ids_2", "split"])
    for row in table.to_pylist():
        if str(row["document_id"]) not in documents:
            raise ValueError("Candidate has no selected document")
        candidates[str(row["document_id"])].append(row)
    source_identity = stable_hash({"release": args.source_version, "files": {n: sha256(p) for n, p in files.items()}})
    os.umask(0o077)
    output.mkdir(parents=True)
    sentences, linked_mentions, retrieved = [], [], []
    for doc_id in sorted(documents):
        inventory = prepare_source_inventory(documents[doc_id], mentions[doc_id], candidates[doc_id],
                                              corpus=args.corpus, source_version=source_identity)
        sentences.extend(inventory["sentences"])
        linked_mentions.extend(inventory["mentions"])
        retrieved.extend(inventory["candidates"])
    certainty = certainty_requests(sentences)
    write_rows(output / "sentences.jsonl", sentences)
    write_rows(output / "mention_sentence_links.jsonl", linked_mentions)
    write_rows(output / "candidate_passages.jsonl", retrieved)
    write_rows(output / "certainty_requests.jsonl", certainty["requests"])
    write_rows(output / "certainty_occurrences.jsonl", certainty["occurrences"])
    summary = {"protocol": VERSION, "corpus": args.corpus, "splits": args.splits,
               "source_release": args.source_version, "source_identity": source_identity,
               "documents": len(documents), "sentences": len(sentences),
               "mention_records": len(linked_mentions), "candidates": len(retrieved),
               "unique_certainty_inputs": len(certainty["requests"]),
               "retrieval_statuses": dict(Counter(r["retrieval_status"] for r in retrieved)),
               "actual_findings_localised": 0, "neural_execution": False,
               "all_sentence_offsets_verified": True, "all_mention_offsets_verified": True,
               "cooccurrence_is_support": False,
               "source_code_sha256": {str(p.relative_to(repo)): sha256(p) for p in (
                   Path(__file__).resolve(), repo / "src/schema_study/source_identification.py",
                   repo / "src/schema_study/semantic_evaluation.py", repo / "src/schema_study/sentences.py")}}
    (output / "inventory_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (output / "REPORT.zh.txt").write_text(
        "语义评估：CPU 来源清单准备完成。\n"
        "原始句子与 mention 的 offset 回取通过。候选 passage 仅为检索提示，不是已确认的支持证据。\n"
        "保留全文回退、跨句候选及所有重复出现；没有运行定位器、确定性或 NLI 模型。\n"
        "未将句子确定性赋给文档关系。没有构造或训练新 evaluator。\n"
        "详细清单和摘要仅保存在获批存储。\n" + json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print("SEMANTIC_INVENTORY_COMPLETED; restricted outputs retained in approved storage; no neural execution")


if __name__ == "__main__":
    main()
