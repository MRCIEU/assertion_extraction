"""Lossless, per-atom audit of compact source responses. No scientific promotion."""
from collections import Counter
from copy import deepcopy
import json

from schema_study.semantics.deterministic_source import occurrences, process, validate_request
from .measure import contexts
from schema_study.semantics.semantic_evaluation import stable_hash, strict_semantic_json
from schema_study.semantics.source_adapters import normalise_alias_container, mask_explicit_mentions

VERSION = "source-correspondence/1"
ATOM = {"text", "component", "entity_aliases", "sentence_ids", "entity_references"}
REF = {"alias", "text", "occurrences"}
COMPONENTS = ("entity_category", "relation", "context")


def _indices(values, source):
    return (isinstance(values, list) and bool(values)
            and all(type(i) is int and 0 <= i < len(source) for i in values)
            and len(values) == len(set(values)))


def _anchor(text, sentences):
    """Only a unique, verbatim interval within a declared sentence can transfer offsets."""
    matches = []
    if text.strip():
        for s in sentences:
            at = s["quotation"].find(text)
            while at >= 0:
                start = s["start"] + at
                matches.append(dict(sentence_id=s["sentence_id"], start=start,
                                    end=start + len(text), whole_sentence=text == s["quotation"]))
                if len(matches) > 1:
                    return None, "ambiguous_quote"
                at = s["quotation"].find(text, at + 1)
    return (matches[0], None) if matches else (None, "no_exact_quote")


def _spans(anchor, entities):
    """Project existing original annotations, preserving partial and ambiguous failures."""
    spans = []
    issues = set()
    if not anchor:
        return spans, issues
    left, right = anchor["start"], anchor["end"]
    for entity in entities:
        for m in entity["mentions"]:
            a, b = m["start"], m["end"]
            if a >= right or b <= left:
                continue
            if not left <= a < b <= right:
                issues.add("partial_source_mention")
                continue
            spans.append(dict(alias=entity["role"].upper(), start=a-left,
                              end=b-left, text=m["text"]))
    spans.sort(key=lambda m: (m["start"], m["end"]))
    if any(a["end"] > b["start"] for a, b in zip(spans, spans[1:])):
        issues.add("overlapping_source_mentions")
    return spans, issues


def _reference(ref, text, names, spans):
    if not isinstance(ref, dict) or set(ref) != REF:
        return dict(issues=["reference_shape"], normalised=None)
    alias, name, mode = ref["alias"], ref["text"], ref["occurrences"]
    if alias not in ("A", "B") or not isinstance(name, str) or not name.strip():
        return dict(issues=["reference_fields"], normalised=None)
    matches = occurrences(text, name, entity=True)
    identity = name in names[alias] and not any(name in v for k, v in names.items() if k != alias)
    actual = {(m["start"], m["end"]) for m in spans if m["alias"] == alias and m["text"] == name}
    confirmed = bool(matches) and set(matches) == actual
    issues = []
    if not identity:
        issues.append("not_one_supplied_identity")
    if not matches:
        issues.append("missing_surface")
    elif not confirmed:
        issues.append("unverified_offset")
    numeric = type(mode) is int
    if numeric and mode != len(matches):
        issues.append("count_disagreement")
    # Only one exact, unambiguous occurrence can justify a numeric-to-unique projection.
    # A count alone never authorises masking every occurrence or a zero-length mention.
    if mode not in ("unique", "all") and not (numeric and mode == len(matches) == 1):
        issues.append("unresolved_occurrence_policy")
    if mode == "unique" and len(matches) != 1:
        issues.append("not_unique")
    converted = dict(ref, occurrences="unique" if numeric else mode) if not issues else None
    return dict(issues=issues, alias=alias, count=len(matches), numeric=numeric,
                identity=identity, offsets_verified=confirmed, normalised=converted,
                alternative_in_quote=not matches and any(m["alias"] == alias for m in spans))


def _atom(q, finding, atom, key, finding_issues, names):
    result = dict(key=key, original=atom, references=[], issues=sorted(finding_issues),
                  review_mask=None, strict_isolated=False, scientific_acceptance=False)
    if not isinstance(atom, dict):
        result["issues"].append("invalid_atom")
        return result
    issues = set(finding_issues)
    content = q["content"]
    sentences = content["sentences"]
    ids = atom.get("sentence_ids")
    if set(atom) != ATOM:
        issues.add("atom_fields")
    text = atom.get("text")
    if not isinstance(text, str) or not text.strip():
        issues.add("empty_atom")
        text = ""
    if atom.get("component") not in COMPONENTS:
        issues.add("unknown_component")
    valid_ids = _indices(ids, sentences)
    scope = valid_ids and _indices(finding.get("sentence_ids"), sentences) and set(ids) <= set(finding["sentence_ids"])
    if not scope:
        issues.add("atom_outside_finding_or_bad_index")
    declared = [sentences[i] for i in ids] if valid_ids else []
    anchor, reason = _anchor(text, declared)
    if reason:
        issues.add(reason)
    if anchor and content["source"][anchor["start"]:anchor["end"]] != text:
        raise ValueError("Quote changed after source verification")
    spans, problems = _spans(anchor, content["entities"])
    issues.update(problems)
    result.update(in_scope=scope, declared_sentences=declared, quote=anchor, source_mentions=spans)
    try:
        aliases = normalise_alias_container(atom.get("entity_aliases"), names)["aliases"]
    except (ValueError, TypeError):
        aliases = []
        issues.add("invalid_alias_container_or_name")
    refs = atom.get("entity_references")
    if not isinstance(refs, list) or not refs:
        issues.add("no_verified_references")
        refs = []
    checked = [_reference(ref, text, names, spans) for ref in refs]
    result["references"] = checked
    for item in checked:
        issues.update(item["issues"])
    if "invalid_alias_container_or_name" not in issues and set(aliases) != {x.get("alias") for x in checked}:
        issues.add("alias_set_disagreement")
    if len(set(map(stable_hash, refs))) != len(refs):
        issues.add("duplicate_reference")
    surfaces = {(m["alias"], m["start"], m["end"]) for m in spans}
    for role, values in names.items():
        if any((role, start, end) not in surfaces for name in values
               for start, end in occurrences(text, name, entity=True)):
            issues.add("unverified_residual_name")
    # Distinguish a source annotation from a model-provided reference. This
    # can locate another spelling without attributing it to a generated alias.
    result["source_roles"] = sorted({m["alias"] for m in spans})
    result["source_only_mask"] = None
    if (scope and spans and not problems and not finding_issues
            and "unverified_residual_name" not in issues):
        result["source_only_mask"] = mask_explicit_mentions(text, spans)["masked_text"]
    if not issues:
        # Revalidate a diagnostic copy through the frozen parser, never change the stored response.
        candidate = deepcopy(atom)
        candidate["entity_references"] = [x["normalised"] for x in checked]
        unit = dict(status="located", complete=True, reason="", findings=[
            dict(sentence_ids=finding["sentence_ids"], atoms=[candidate])])
        try:
            output = process(q, json.dumps(unit, ensure_ascii=False))
            parsed = output["findings"][0]["atoms"][0]
            masked = mask_explicit_mentions(text, spans)
            if (output["status"] == "located" and parsed["source_available"]
                    and parsed["entity_mentions"] == spans and masked["status"] == "available"
                    and parsed["masked"]["masked_text"] == masked["masked_text"]):
                result["review_mask"] = masked["masked_text"]
                result["strict_isolated"] = True
            else:
                issues.add("mask_or_entity_disagreement")
        except (KeyError, ValueError, TypeError, IndexError):
            issues.add("isolated_replay_failed")
    result["issues"] = sorted(issues)
    return result


def inspect_atoms(request, raw, *, complete):
    """Enumerate failures without discarding siblings or granting eligibility."""
    validate_request(request)
    report = dict(version=VERSION, source_key=request["cache_key"], raw_sha256=stable_hash(raw),
                  request_hash=stable_hash(request), findings=[], issues=[],
                  final_eligible=False, reviewed=False, denominator=None)
    if complete is not True:
        return dict(report, issues=["incomplete_response"])
    try:
        obj = strict_semantic_json(raw)
    except (ValueError, TypeError, RecursionError):
        return dict(report, issues=["invalid_json"])
    if (set(obj) != {"findings", "reason", "status", "complete"}
            or not isinstance(obj.get("reason"), str) or obj.get("complete") is not True
            or obj.get("status") != "located" or not isinstance(obj.get("findings"), list)
            or not 1 <= len(obj["findings"]) <= 32):
        return dict(report, issues=["unavailable_or_invalid_envelope"])
    src = request["content"]
    entities = src["entities"]
    if (len(entities) != 2 or entities[0].get("identity") == entities[1].get("identity")
            or not all(e.get("mentions") and e.get("identity") for e in entities)):
        raise ValueError("Missing or non-distinct target identities")
    index = {}
    for sentence in src["sentences"]:
        index[sentence["sentence_id"]] = [
            e["role"].upper() for e in entities
            if any(sentence["start"] <= m["start"] < m["end"] <= sentence["end"]
                   for m in e["mentions"])]
    report["annotated_roles_by_sentence"] = index
    names = {e["role"].upper(): {m["text"] for m in e["mentions"]} for e in src["entities"]}
    scopes = Counter(tuple(sorted(f["sentence_ids"])) for f in obj["findings"]
                     if isinstance(f, dict) and _indices(f.get("sentence_ids"), src["sentences"]))
    for i, f in enumerate(obj["findings"]):
        entry = dict(ordinal=i, issues=[], atoms=[])
        report["findings"].append(entry)
        if not isinstance(f, dict) or not isinstance(f.get("atoms"), list) or not 1 <= len(f["atoms"]) <= 128:
            entry["issues"].append("invalid_finding")
            continue
        if set(f) != {"sentence_ids", "atoms"} or not _indices(f.get("sentence_ids"), src["sentences"]):
            entry["issues"].append("bad_finding_scope")
        elif scopes[tuple(sorted(f["sentence_ids"]))] != 1:
            entry["issues"].append("duplicate_finding_scope")
        entry["sentence_ids"] = f.get("sentence_ids")
        if not entry["issues"]:
            ids = sorted(f["sentence_ids"])
            selected = [src["sentences"][sid] for sid in ids]
            binding = dict(sentence_ids=ids, spans=[[s["start"], s["end"]] for s in selected],
                           quotations=[s["quotation"] for s in selected])
            _, masked, issue = contexts(src, binding)
            entry.update(evidence=binding, annotated_roles=sorted({r for sid in ids for r in index[sid]}),
                         masked_finding=masked, masked_finding_issue=issue)
        hashes = Counter(stable_hash(a) for a in f["atoms"])
        for j, a in enumerate(f["atoms"]):
            key = stable_hash([report["request_hash"], report["raw_sha256"], i, j])
            errors = set(entry["issues"])
            if hashes[stable_hash(a)] > 1:
                errors.add("duplicate_atom")
            entry["atoms"].append(_atom(request, f, a, key, errors, names))
    return report
