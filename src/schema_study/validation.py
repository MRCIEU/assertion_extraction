"""Shared validation-report structure."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ValidationReport:
    name: str
    issues: list[dict] = field(default_factory=list)
    counts: dict = field(default_factory=dict)

    def add(self, severity: str, code: str, message: str, count: int = 1, **extra) -> None:
        self.issues.append(
            {
                "severity": severity,
                "code": code,
                "message": message,
                "count": count,
                **extra,
            }
        )

    @property
    def error_count(self) -> int:
        return sum(item["count"] for item in self.issues if item["severity"] == "error")

    def as_dict(self) -> dict:
        status = "pass"
        if any(item["severity"] == "error" for item in self.issues):
            status = "fail"
        elif any(item["severity"] == "warning" for item in self.issues):
            status = "warning"
        return {
            "name": self.name,
            "status": status,
            "error_count": self.error_count,
            "counts": self.counts,
            "issues": self.issues,
        }


def mention_identity_reasons(mention, candidate, side, documents, split_map):
    """Validate the production entity schema: split is owned by its document.

    BioRED entities.jsonl omits split. Absence is valid only when both canonical
    document and split-table joins agree with the candidate. An explicit split,
    if supplied, must also agree; it never overrides either authoritative join.
    """
    reasons = []
    document_id = mention.get('document_id')
    if document_id != candidate.get('document_id'):
        reasons.append('document_identity')
    document = documents.get(document_id)
    split_record = split_map.get(document_id)
    expected_split = candidate.get('split')
    if (not document or not split_record or not expected_split
        or document.get('split') != expected_split
        or split_record.get('split') != expected_split):
        reasons.append('authoritative_document_split')
    if 'split' in mention and mention['split'] != expected_split:
        reasons.append('explicit_mention_split_conflict')
    if str(mention.get('concept_id')) != str(candidate.get(f'argument_{side}_id')):
        reasons.append('concept_identity')
    if mention.get('entity_type') != candidate.get(f'argument_{side}_type'):
        reasons.append('native_entity_type')
    return reasons
