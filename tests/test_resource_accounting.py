"""Synthetic only: no scheduler calls, model loads, private data or GPU jobs."""
import copy
import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path

from schema_study.execution.resource_contract import (COUNTERS, PER_ITEM, ResourceError, assert_runtime_allocation,
                                           digest, timestamp, validate_approval, validate_proposal)
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.execution.resource_workload import combine_manifests, estimate_wave, plan_waves, summarize_workload
from schema_study.execution.slurm_accounting import SlurmAccounting, allocated_cost, gpu_count, parse_sacct, parse_squeue

NOW = "2030-01-01T12:00:00+00:00"
CREATED = "2030-01-01T00:00:00+00:00"


def fixture(root):
    identity = {k: "synthetic-" + k for k in ("model", "adapter", "tokenizer", "environment", "backend", "dataset_version", "entity_schema", "predicate_schema", "prompt", "decoding")}
    identity.update(repository_commit="a" * 40, seed=13)
    scope = {k: identity[k] for k in ("tokenizer", "prompt", "entity_schema", "predicate_schema")}
    conditions = [{"dataset": "synthetic", "split": "dev", "entity": e, "predicate": "P0", "setting": setting}
                  for setting in ("zero_shot", "sft_eval", "sft_train") for e in ("E0", "E1")]
    units, items = [], []
    for index, condition in enumerate(conditions):
        train = condition["setting"] == "sft_train"
        unit_id, item_id = "unit-" + str(index), "item-" + str(index)
        unit_identity = dict(identity, adapter="synthetic-sft" if condition["setting"] != "zero_shot" else "none")
        units.append({"unit_id": unit_id, "kind": "training" if train else "inference", "identity": unit_identity,
                      "training_steps": int(train), "checkpoint_boundary": train,
                      "items": [{"item_id": item_id, "condition": condition}]})
        items.append({"item_id": item_id, "input_tokens": 100, "target_tokens": 10 if train else 0,
                      "schema_prefix_tokens": 40, "output_tokens_max": 0 if train else 20,
                      "output_tokens_expected": 0 if train else 8, "input_sha256": "b" * 64,
                      "schema_prefix_sha256": "c" * 64})
    task = {"version": "resource-task-v1", "frozen": True, "identity_scope": scope, "conditions": conditions, "units": units}
    tokens = {"version": "resource-tokens-v1", "measured": True, "task_sha256": digest(task), "identity_scope": scope, "items": items}
    workload = combine_manifests(task, tokens)
    path = str(root / "shared-ledger.json")
    profile = {"verified": True, "evidence_id": "synthetic-profile", "cluster": "synthetic-cluster",
               "account": "synthetic-account", "partition": "synthetic-partition", "ledger_path": path,
               "ledger_locking_verified": True, "gpu_tres_key": "gres/gpu", "comment_query_verified": True,
               "ledger_locking": {"protocol": "posix-lockf-v1", "directory": str(root), "evidence_sha256": "f"*64}}
    approval = {"version": "resource-approval-v1", "approval_id": "synthetic-approval", "project_id": "synthetic-project",
                "budget_id": "synthetic-unified-budget", "authority": "synthetic-test-only", "statement": "Synthetic fixture, never production",
                "validity_scope": "synthetic-only", "state": "approved", "valid_from": CREATED, "valid_until": "2030-01-02T00:00:00+00:00",
                "max_concurrency": 1, "max_gpus": 1, "automatic_retry": False, "automatic_requeue": False,
                "ledger_path": path, "output_root": str(root / "synthetic-outputs"), "total_gpu_seconds": 7200,
                "max_walltime_seconds": 3600, "limits": {**{k: 10000 for k in COUNTERS}, **{k: 1024 for k in PER_ITEM}},
                "identities": list({digest(u["identity"]): u["identity"] for u in workload["units"]}.values()),
                "conditions": conditions, "matrix_sha256": digest(workload),
                "scheduler": {k: profile[k] for k in ("cluster", "account", "partition")}}
    approval["scheduler"]["profile_sha256"] = digest(profile)
    return approval, profile, workload, task, tokens


def scenario(**updates):
    return {"gpu_type": "synthetic-gpu", "backend": "synthetic-backend", "evidence_kind": "hypothetical",
            "evidence_reference": "synthetic-not-a-benchmark", "gpus": 1, "batch_size": 1, "load_seconds": 10,
            "prefill_tokens_per_second": 100, "decode_tokens_per_second": 10, "training_tokens_per_second": 100,
            "uncertainty_fraction": .2, "contingency_fraction": .1, "failed_allocation_seconds": 30, **updates}


def proposal(approval, workload, index=0, wall=600):
    unit = workload["units"][index]
    row = {"matrix_sha256": digest(workload), "identity": unit["identity"], "conditions": unit["conditions"],
           "scheduler": approval["scheduler"], "gpus": 1, "walltime_seconds": wall, "depends_on": unit["depends_on"],
           "unit_ids": [unit["unit_id"]], "output_destination": approval["output_root"] + "/unit-" + str(index),
           **{k: unit[k] for k in COUNTERS + PER_ITEM}}
    row["execution_id"] = digest(row)
    return row


def resign(row):
    row["execution_id"] = digest({k: v for k, v in row.items() if k != "execution_id"})
    return row


def snapshot(records=None, queue=None):
    return {"complete": True, "captured_at": NOW, "since": CREATED, "cluster": "synthetic-cluster",
            "accounting": records or [], "queue": queue or []}


def accounting(token, state="COMPLETED", elapsed=120, gpus=1, **updates):
    return {"job_id": "123", "cluster": "synthetic-cluster", "account": "synthetic-account", "partition": "synthetic-partition",
            "state": state, "token": token, "submitted_at": timestamp(CREATED), "start": timestamp(NOW) - 1000,
            "end": timestamp(NOW) - 500, "elapsed_seconds": elapsed, "restarts": 0,
            "requested_gpus": 1, "allocated_gpus": gpus, "requested_tres": {"gres/gpu": "1"},
            "allocated_tres": {"gres/gpu": str(gpus), "billing": "17"}, "billing_tres": "17", **updates}


def queue_row(token, state="PENDING", **updates):
    return {"job_id": "123", "cluster": "synthetic-cluster", "account": "synthetic-account", "partition": "synthetic-partition",
            "token": token, "state": state, "has_gpu": True, **updates}


def concurrent_reserve(path, approval, profile, workload, index, barrier, result):
    try:
        ledger = ResourceLedger(path, approval, profile, workload)
        barrier.wait(timeout=10)
        ledger.reserve(proposal(approval, workload, index), snapshot(), now=NOW)
        result.put("accepted")
    except ResourceError:
        result.put("blocked")


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic-resource-")
        self.root = Path(self.temp.name)
        self.a, self.profile, self.w, self.task, self.tokens = fixture(self.root)
        self.ledger = ResourceLedger(self.a["ledger_path"], self.a, self.profile, self.w)
        self.ledger.initialize(now=CREATED)
        self.p = proposal(self.a, self.w)

    def tearDown(self):
        self.temp.cleanup()

    def reserve(self):
        return self.ledger.reserve(self.p, snapshot(), now=NOW)

    def submit_intent(self):
        token = self.reserve()
        self.bind_manifest(token)
        self.ledger.begin_submission(self.p["execution_id"], snapshot(), now=NOW)
        return token

    def bind_manifest(self, token):
        p = self.p
        mapping = {"max_requests": "requests", "max_examples": "training_examples", "max_steps": "training_steps",
                   "max_total_input_tokens": "input_tokens", "max_total_output_tokens": "output_tokens",
                   "max_sequence_tokens": "max_sequence_tokens", "max_new_tokens": "max_output_tokens_per_request"}
        m = {"contract": "bp1-execution/v1", "execution_id": p["execution_id"], "reservation_id": token,
             "repository_commit": p["identity"]["repository_commit"], "resource_identity": p["identity"],
             "output_dir": p["output_destination"], "expires_at": self.a["valid_until"],
             "resources": {**self.a["scheduler"], "gpus": 1, "walltime_seconds": p["walltime_seconds"], "nodes": 1, "tasks": 1},
             "limits": {k: p[v] for k, v in mapping.items()}}
        self.manifest_path = self.root / "synthetic-execution.json"
        self.manifest_path.write_text(json.dumps(m))
        self.manifest_hash = self.ledger.bind_execution_manifest(p["execution_id"], self.manifest_path)

    def test_missing_execution_manifest_blocks_intent(self):
        self.reserve()
        with self.assertRaisesRegex(ResourceError, "manifest"):
            self.ledger.begin_submission(self.p["execution_id"], snapshot(), now=NOW)

    def test_runtime_claim_is_once_and_keeps_reservation_on_exception(self):
        token = self.submit_intent()
        s = snapshot(queue=[queue_row(token, "RUNNING")])
        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            with self.ledger.claim_existing_reservation(self.p["execution_id"], self.manifest_hash, "123", s, now=NOW):
                raise RuntimeError("synthetic interruption")
        self.assertEqual(self.ledger.summary()["outstanding_gpu_seconds"], 600)
        with self.assertRaises(ResourceError):
            with self.ledger.claim_existing_reservation(self.p["execution_id"], self.manifest_hash, "123", s, now=NOW): pass

    def test_runtime_manifest_identity_mismatch(self):
        token = self.submit_intent()
        with self.assertRaises(ResourceError):
            with self.ledger.claim_existing_reservation(self.p["execution_id"], "wrong", "123", snapshot(queue=[queue_row(token, "RUNNING")]), now=NOW): pass

    def test_expired_intent_and_validity_window(self):
        token = self.reserve()
        self.bind_manifest(token)
        with self.assertRaises(ResourceError):
            self.ledger.begin_submission(self.p["execution_id"], snapshot(), now="2030-01-03T00:00:00+00:00")
        with self.assertRaises(ResourceError):
            validate_proposal(self.a, self.p, now="2030-01-01T23:59:00+00:00")

    def test_bound_manifest_cannot_change(self):
        token = self.reserve()
        self.bind_manifest(token)
        m = json.loads(self.manifest_path.read_text())
        m["limits"]["max_requests"] = 999
        self.manifest_path.write_text(json.dumps(m))
        with self.assertRaises(ResourceError): self.ledger.bind_execution_manifest(self.p["execution_id"], self.manifest_path)

    def test_missing_approval(self):
        with self.assertRaises(ResourceError): validate_approval(None, now=NOW)

    def test_draft_and_expired(self):
        for update in ({"state": "draft"}, {"valid_until": "2030-01-01T01:00:00+00:00"}):
            with self.subTest(update=update), self.assertRaises(ResourceError):
                validate_approval({**self.a, **update}, now=NOW)

    def test_missing_ledger_never_recreated(self):
        Path(self.a["ledger_path"]).unlink()
        with self.assertRaises(ResourceError): self.reserve()
        self.assertFalse(Path(self.a["ledger_path"]).exists())

    def test_reinitialize_refused(self):
        with self.assertRaises(ResourceError): self.ledger.initialize(now=CREATED)

    def test_changed_approval_cannot_reset_budget(self):
        self.a["total_gpu_seconds"] += 1
        other = ResourceLedger(self.a["ledger_path"], self.a, self.profile, self.w)
        with self.assertRaises(ResourceError): other.summary()

    def test_budget_overflow(self):
        self.ledger.approval["total_gpu_seconds"] = 599
        data = json.loads(Path(self.a["ledger_path"]).read_text())
        data["approval_sha256"] = digest(self.ledger.approval)
        Path(self.a["ledger_path"]).write_text(json.dumps(data))
        with self.assertRaisesRegex(ResourceError, "budget"): self.reserve()

    def test_concurrent_processes_one_shared_slot(self):
        context = multiprocessing.get_context("spawn")
        barrier, results = context.Barrier(2), context.Queue()
        processes = [context.Process(target=concurrent_reserve, args=(self.a["ledger_path"], self.a, self.profile, self.w, i, barrier, results)) for i in range(2)]
        for process in processes: process.start()
        for process in processes:
            process.join(15)
            self.assertEqual(process.exitcode, 0)
        self.assertEqual(sorted(results.get(timeout=5) for _ in processes), ["accepted", "blocked"])
        self.assertEqual(self.ledger.summary()["outstanding_gpu_seconds"], 600)

    def test_duplicate_execution(self):
        self.reserve()
        with self.assertRaisesRegex(ResourceError, "Duplicate"): self.reserve()

    def test_overlap_in_different_execution(self):
        self.reserve()
        self.p["walltime_seconds"] += 1
        resign(self.p)
        with self.assertRaisesRegex(ResourceError, "already claimed"): self.reserve()

    def test_second_distinct_job_blocked_by_concurrency(self):
        self.reserve()
        with self.assertRaisesRegex(ResourceError, "concurrency"):
            self.ledger.reserve(proposal(self.a, self.w, 1), snapshot(), now=NOW)

    def test_scheduler_missing_or_stale(self):
        for s in (None, {**snapshot(), "complete": False}, {**snapshot(), "captured_at": CREATED}):
            with self.subTest(s=s), self.assertRaises(ResourceError): self.ledger.reserve(self.p, s, now=NOW)

    def test_untracked_gpu_job(self):
        with self.assertRaisesRegex(ResourceError, "Untracked"):
            self.ledger.reserve(self.p, snapshot(queue=[queue_row("untracked")]), now=NOW)

    def test_pending_running_retain_full_reservation(self):
        token = self.submit_intent()
        self.ledger.bind_job(self.p["execution_id"], "123")
        for state in ("PENDING", "RUNNING"):
            result = self.ledger.reconcile(snapshot(queue=[queue_row(token, state)]), now=NOW)
            self.assertEqual(result["outstanding_gpu_seconds"], 600)
            self.assertEqual(result["completed_gpu_seconds"], 0)
            self.assertEqual(result["states"][state.lower()], 1)

    def test_pending_cancel_releases_reservation(self):
        token = self.submit_intent()
        row = accounting(token, state="CANCELLED", elapsed=0, gpus=None, start=None)
        result = self.ledger.reconcile(snapshot([row]), now=NOW)
        self.assertEqual(result["outstanding_gpu_seconds"], 0)
        self.assertEqual(result["completed_gpu_seconds"], 0)

    def test_failed_cancelled_timed_out_costs_count(self):
        token = self.submit_intent()
        for state in ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"):
            result = self.ledger.reconcile(snapshot([accounting(token, state=state)]), now=NOW)
            self.assertEqual(result["completed_gpu_seconds"], 120)
            self.assertEqual(result["outstanding_gpu_seconds"], 0)

    def test_accounting_delay_does_not_release(self):
        token = self.submit_intent()
        result = self.ledger.reconcile(snapshot(), now=NOW)
        self.assertEqual(result["outstanding_gpu_seconds"], 600)
        self.assertTrue(result["blocked"])
        row = accounting(token, end=timestamp(NOW) - 10)
        result = self.ledger.reconcile(snapshot([row]), now=NOW)
        self.assertEqual(result["outstanding_gpu_seconds"], 600)
        result = self.ledger.reconcile(snapshot([accounting(token)]), now=NOW)
        self.assertFalse(result["blocked"])
        self.assertEqual(result["completed_gpu_seconds"], 120)

    def test_unknown_submission_not_retried_or_released(self):
        self.submit_intent()
        with self.assertRaises(ResourceError): self.ledger.begin_submission(self.p["execution_id"], snapshot(), now=NOW)
        with self.assertRaises(ResourceError): self.ledger.release_unsubmitted(self.p["execution_id"])
        with self.assertRaises(ResourceError): self.reserve()
        self.assertEqual(self.ledger.summary()["outstanding_gpu_seconds"], 600)

    def test_submission_token_recovers_missing_job_id(self):
        token = self.submit_intent()
        result = self.ledger.reconcile(snapshot(queue=[queue_row(token)]), now=NOW)
        self.assertEqual(result["states"]["pending"], 1)
        self.assertEqual(json.loads(Path(self.a["ledger_path"]).read_text())["entries"][self.p["execution_id"]]["job_id"], "123")

    def test_duplicate_scheduler_submission_blocks(self):
        token = self.submit_intent()
        result = self.ledger.reconcile(snapshot(queue=[queue_row(token), queue_row(token, job_id="124")]), now=NOW)
        self.assertTrue(result["blocked"])
        self.assertEqual(result["outstanding_gpu_seconds"], 600)

    def test_actual_gpu_mismatch_records_cost_and_blocks(self):
        token = self.submit_intent()
        result = self.ledger.reconcile(snapshot([accounting(token, gpus=2)]), now=NOW)
        self.assertEqual(result["completed_gpu_seconds"], 240)
        self.assertTrue(result["blocked"])

    def test_actual_overrun_is_not_capped(self):
        token = self.submit_intent()
        result = self.ledger.reconcile(snapshot([accounting(token, elapsed=900)]), now=NOW)
        self.assertEqual(result["completed_gpu_seconds"], 900)
        self.assertTrue(result["blocked"])

    def test_missing_allocated_tres_holds(self):
        token = self.submit_intent()
        result = self.ledger.reconcile(snapshot([accounting(token, gpus=None)]), now=NOW)
        self.assertEqual(result["outstanding_gpu_seconds"], 600)

    def test_requeue_blocks(self):
        token = self.submit_intent()
        result = self.ledger.reconcile(snapshot([accounting(token, restarts=1)]), now=NOW)
        self.assertTrue(result["blocked"])
        self.assertEqual(result["outstanding_gpu_seconds"], 600)

    def test_completion_frees_actual_unused_budget(self):
        token = self.submit_intent()
        records = [accounting(token)]
        self.ledger.reconcile(snapshot(records), now=NOW)
        self.ledger.reserve(proposal(self.a, self.w, 1), snapshot(records), now=NOW)
        result = self.ledger.summary()
        self.assertEqual(result["remaining_gpu_seconds"], 7200 - 120 - 600)

    def test_workload_overflow_and_forged_counts(self):
        for field, value in (("requests", 10001), ("requests", 0), ("input_tokens", 1), ("max_sequence_tokens", 1)):
            p = resign({**self.p, field: value})
            with self.subTest(field=field, value=value), self.assertRaises(ResourceError):
                self.ledger.reserve(p, snapshot(), now=NOW)

    def test_cumulative_workload_cap_shared_across_settings(self):
        self.ledger.approval["limits"]["requests"] = 1
        data = json.loads(Path(self.a["ledger_path"]).read_text())
        data["approval_sha256"] = digest(self.ledger.approval)
        Path(self.a["ledger_path"]).write_text(json.dumps(data))
        token = self.submit_intent()
        records = [accounting(token)]
        self.ledger.reconcile(snapshot(records), now=NOW)
        with self.assertRaisesRegex(ResourceError, "Cumulative"):
            self.ledger.reserve(proposal(self.a, self.w, 2), snapshot(records), now=NOW)

    def test_corrupt_settled_usage_fails_closed(self):
        token = self.submit_intent()
        self.ledger.reconcile(snapshot([accounting(token)]), now=NOW)
        data = json.loads(Path(self.a["ledger_path"]).read_text())
        del data["entries"][self.p["execution_id"]]["actual_gpu_seconds"]
        Path(self.a["ledger_path"]).write_text(json.dumps(data))
        with self.assertRaises(ResourceError): self.ledger.summary()

    def test_unsubmitted_release(self):
        self.reserve()
        self.ledger.release_unsubmitted(self.p["execution_id"])
        self.assertEqual(self.ledger.summary()["outstanding_gpu_seconds"], 0)

    def test_partial_valid_outputs_survive_failed_job(self):
        token = self.submit_intent()
        self.ledger.reconcile(snapshot([accounting(token, state="FAILED")]), now=NOW)
        receipt = {"accepted": True, "unit_sha256": digest(self.w["units"][0]), "artifact_sha256": "d" * 64}
        self.ledger.record_accepted(self.p["execution_id"], {"unit-0": receipt})
        data = json.loads(Path(self.a["ledger_path"]).read_text())
        self.assertEqual(data["receipts"]["unit-0"], receipt)
        with self.assertRaises(ResourceError):
            self.ledger.record_accepted(self.p["execution_id"], {"unit-0": {**receipt, "artifact_sha256": "e" * 64}})

    def test_settled_resources_are_not_dependency_completion(self):
        root = self.root / "dependency-case"
        root.mkdir()
        self.a, self.profile, self.w, task, tokens = fixture(root)
        task["units"][1]["depends_on"] = ["unit-0"]
        tokens["task_sha256"] = digest(task)
        self.w = combine_manifests(task, tokens)
        self.a["matrix_sha256"] = digest(self.w)
        self.ledger = ResourceLedger(self.a["ledger_path"], self.a, self.profile, self.w)
        self.ledger.initialize(now=CREATED)
        self.p = proposal(self.a, self.w)
        token = self.submit_intent()
        s = snapshot([accounting(token)])
        self.ledger.reconcile(s, now=NOW)
        index = next(i for i, u in enumerate(self.w["units"]) if u["unit_id"] == "unit-1")
        dependent = proposal(self.a, self.w, index)
        with self.assertRaisesRegex(ResourceError, "dependency receipts"):
            self.ledger.reserve(dependent, s, now=NOW)
        receipt = {"accepted": True, "unit_sha256": digest(self.w["units"][0]), "artifact_sha256": "d" * 64}
        self.ledger.record_accepted(self.p["execution_id"], {"unit-0": receipt})
        self.ledger.reserve(dependent, s, now=NOW)
        self.assertEqual(self.ledger.summary()["open_allocations"], 1)

    def test_runtime_gpu_mismatch(self):
        actual = {"identity": self.p["identity"], **self.a["scheduler"], "gpus": 2, "walltime_seconds": 600}
        with self.assertRaises(ResourceError): assert_runtime_allocation(self.p, actual)

    def test_wrong_output_destination(self):
        p = resign({**self.p, "output_destination": str(self.root / "elsewhere")})
        with self.assertRaises(ResourceError): validate_proposal(self.a, p, now=NOW)


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.a, self.profile, self.w, self.task, self.tokens = fixture(Path("/synthetic-only"))

    def test_actual_tokens_and_all_conditions(self):
        s = summarize_workload(self.w)
        self.assertEqual((s["entity_predicate_conditions"], s["zero_shot_requests"], s["sft_evaluation_requests"]), (2, 2, 2))
        self.assertEqual((s["training_examples"], s["training_steps"], s["input_tokens"], s["target_tokens"]), (2, 2, 600, 20))
        self.assertEqual(s["expected_generated_tokens"], 32)
        self.assertEqual(s["exact_duplicate_inputs"], 4)
        self.assertFalse(s["performance_measured"])

    def test_missing_or_stale_token_counts(self):
        for update in ({"measured": False}, {"task_sha256": "x"}, {"items": self.tokens["items"][:-1]}):
            with self.subTest(update=update), self.assertRaises(ResourceError): combine_manifests(self.task, {**self.tokens, **update})

    def test_unfrozen_manifest(self):
        with self.assertRaises(ResourceError): combine_manifests({**self.task, "frozen": False}, self.tokens)

    def test_missing_condition_does_not_reduce_matrix(self):
        task = {**self.task, "units": self.task["units"][:-1]}
        tokens = {**self.tokens, "task_sha256": digest(task), "items": self.tokens["items"][:-1]}
        with self.assertRaisesRegex(ResourceError, "matrix incomplete"): combine_manifests(task, tokens)

    def test_plan_preserves_matrix_and_load_groups(self):
        p = plan_waves(self.w, self.a, scenario())
        self.assertEqual(len(p["waves"]), 3)
        self.assertEqual({u for w in p["waves"] for u in w["unit_ids"]}, {u["unit_id"] for u in self.w["units"]})
        self.assertFalse(p["executable"])
        for w in p["waves"]:
            validate_proposal(self.a, w, now=NOW)

    def test_skip_only_identity_bound_accepted_work(self):
        receipt = {"unit-0": {"accepted": True, "unit_sha256": digest(self.w["units"][0]), "artifact_sha256": "d" * 64}}
        plan = plan_waves(self.w, self.a, scenario(), receipt)
        self.assertNotIn("unit-0", [u for w in plan["waves"] for u in w["unit_ids"]])
        receipt["unit-0"]["unit_sha256"] = "wrong"
        with self.assertRaises(ResourceError): plan_waves(self.w, self.a, scenario(), receipt)

    def test_overbudget_plan_keeps_all_work(self):
        self.a["total_gpu_seconds"] = 60
        p = plan_waves(self.w, self.a, scenario())
        self.assertFalse(p["within_nominal_approval_limits"])
        self.assertEqual(sum(len(w["unit_ids"]) for w in p["waves"]), 6)

    def test_atomic_overflow_fails_not_truncates(self):
        self.a["max_walltime_seconds"] = 1
        with self.assertRaises(ResourceError): plan_waves(self.w, self.a, scenario())

    def test_gpu_count_is_estimate_only_no_ideal_speedup(self):
        one = estimate_wave(self.w["units"][:2], scenario())
        two = estimate_wave(self.w["units"][:2], scenario(gpus=2))
        self.assertEqual(two["estimated_seconds"], one["estimated_seconds"])
        self.assertEqual(two["estimated_gpu_hours"], 2 * one["estimated_gpu_hours"])
        with self.assertRaises(ResourceError): plan_waves(self.w, self.a, scenario(gpus=2))

    def test_prefix_cache_requires_measured_evidence(self):
        with self.assertRaises(ResourceError): estimate_wave(self.w["units"][:2], scenario(measured_prefix_cache_fraction=.5))
        s = scenario(evidence_kind="measured", measured_prefix_cache_fraction=.5, cache_evidence_reference="synthetic-measurement", prefill_rate_excludes_cache=True,
                     measured_identity_sha256=[digest(self.w["units"][0]["identity"])], measured_max_sequence_tokens=120)
        self.assertLess(estimate_wave(self.w["units"][:2], s)["estimated_seconds"], estimate_wave(self.w["units"][:2], scenario())["estimated_seconds"])

    def test_batch_size_does_not_invent_speedup(self):
        self.assertEqual(estimate_wave(self.w["units"][:2], scenario())["estimated_seconds"],
                         estimate_wave(self.w["units"][:2], scenario(batch_size=16))["estimated_seconds"])

    def test_overhead_contingency_and_failure_cost(self):
        e = estimate_wave(self.w["units"][:2], scenario())
        self.assertEqual(e["model_loads"], 1)
        self.assertGreater(e["planning_seconds"], e["estimated_seconds"])
        self.assertEqual(e["evidence_kind"], "hypothetical")

    def test_measured_scope_must_match(self):
        with self.assertRaises(ResourceError):
            estimate_wave(self.w["units"][:2], scenario(evidence_kind="measured", measured_identity_sha256=["wrong"], measured_max_sequence_tokens=1000))

    def test_cli_synthetic_bundle_and_default_denial(self):
        from schema_study.execution.resource_plan import build_report
        root = Path(__file__).resolve().parents[1]
        bundle = json.loads((root / "configs/resources/synthetic_example.json").read_text())
        report = build_report(bundle)
        self.assertFalse(report["final_execution_budget_approved"])
        self.assertTrue(report["synthetic"])
        with self.assertRaises(ResourceError): validate_approval(bundle["approval"], now=NOW)
        template = json.loads((root / "configs/resources/approval.template.json").read_text())
        with self.assertRaises(ResourceError): validate_approval(template, now=NOW)

    def test_bridge_does_not_enable_execution(self):
        from schema_study.execution.resource_bridge import stage4c_fields
        fields = stage4c_fields(proposal(self.a, self.w), "synthetic-reservation", self.a)
        self.assertFalse(fields["executable"])
        self.assertEqual(fields["limits"]["max_total_input_tokens"], 100)

    def test_changing_model_adapter_or_tokenizer_invalidates_reuse(self):
        receipt = {"unit-0": {"accepted": True, "unit_sha256": digest(self.w["units"][0]), "artifact_sha256": "d" * 64}}
        for field in ("model", "adapter", "tokenizer", "decoding"):
            work = copy.deepcopy(self.w)
            work["units"][0]["identity"][field] = "different"
            approval = copy.deepcopy(self.a)
            approval["matrix_sha256"] = digest(work)
            approval["identities"].append(work["units"][0]["identity"])
            with self.subTest(field=field), self.assertRaises(ResourceError): plan_waves(work, approval, scenario(), receipt)


class AccountingParserTests(unittest.TestCase):
    def line(self, **updates):
        fields = dict(JobIDRaw="123", Cluster="synthetic-cluster", Account="synthetic-account", Partition="synthetic-partition",
                      State="CANCELLED by 1000", Submit="2030-01-01T00:00:00", Start="2030-01-01T01:00:00", End="2030-01-01T01:02:00",
                      ElapsedRaw="120", ReqTRES="cpu=4,gres/gpu=1", AllocTRES="cpu=4,gres/gpu=1,gres/gpu:synthetic=1,billing=17", Comment="synthetic-token", Restarts="0")
        fields.update(updates)
        return "|".join(fields.values())

    def test_tres_not_double_counted_and_billing_separate(self):
        row = parse_sacct(self.line())[0]
        self.assertEqual(row["allocated_gpus"], 1)
        self.assertEqual(row["billing_tres"], "17")
        self.assertEqual(allocated_cost(row, now=timestamp(NOW)), 120)

    def test_steps_excluded(self):
        self.assertEqual(len(parse_sacct(self.line() + "\n" + self.line(JobIDRaw="123.batch"))), 1)

    def test_arrays_duplicates_truncated_states_rejected(self):
        for value in (self.line(JobIDRaw="123_1"), self.line() + "\n" + self.line(), self.line(State="CANCELLED+")):
            with self.subTest(value=value), self.assertRaises(ResourceError): parse_sacct(value)

    def test_gpu_tres_inconsistency(self):
        with self.assertRaises(ResourceError): gpu_count({"gres/gpu": "1", "gres/gpu:a100": "2"})
        self.assertIsNone(gpu_count({"cpu": "4"}))

    def test_queue_parser(self):
        row = parse_squeue("123|PENDING|token|account|partition|gpu:synthetic:1", "cluster")[0]
        self.assertTrue(row["has_gpu"])

    def test_read_only_adapter_injected_runner(self):
        commands = []
        def runner(argv):
            commands.append(argv)
            return self.line() if argv[0] == "sacct" else ""
        result = SlurmAccounting({"cluster": "synthetic-cluster"}, runner).snapshot(since=CREATED, user="synthetic")
        self.assertTrue(result["complete"])
        self.assertEqual([c[0] for c in commands], ["sacct", "squeue"])
        self.assertFalse(any("sbatch" in c for c in commands))


if __name__ == "__main__":
    unittest.main()
