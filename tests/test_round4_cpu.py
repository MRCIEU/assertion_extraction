"""CPU checks for the round-4 job entry, credential rule, and resume state."""

import os
import subprocess
import sys
from pathlib import Path

from schema_study.legacy.generation_ledger import completed_ids, mark_generation, mark_score, read_json, remaining_steps, select_pending
from schema_study.extraction_evaluation.predictions import parse_prediction_text
from schema_study.representation.schemas import load_schema

CODE = Path(__file__).resolve().parents[1]


def _clean_env() -> dict[str, str]:
    return {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "USER": os.environ.get("USER", "user")}


def test_project_token_switch_is_not_a_credential():
    allowed = _clean_env()
    allowed["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    allowed["TOKENIZERS_PARALLELISM"] = "false"
    completed = subprocess.run(
        [sys.executable, str(CODE / "scripts/slurm/inspect_env.py"), "cpu"],
        check=False,
        capture_output=True,
        text=True,
        env=allowed,
    )
    assert "credential_check=pass" in completed.stdout
    blocked = dict(allowed)
    blocked["HF_TOKEN"] = "dummy"
    failed = subprocess.run(
        [sys.executable, str(CODE / "scripts/slurm/inspect_env.py"), "cpu"],
        check=False,
        capture_output=True,
        text=True,
        env=blocked,
    )
    assert "credential_check=stop" in failed.stdout
    assert "dummy" not in failed.stdout


def test_resume_skips_completed_requests():
    requests = [{"request_id": f"r{i}"} for i in range(4)]
    done = {"r0", "r1"}
    assert [row["request_id"] for row in select_pending(requests, done, "resume", 2)] == ["r2", "r3"]
    assert select_pending(requests, done, "first", 2) == []


def test_score_failure_keeps_completed_generation(tmp_path):
    mark_generation(tmp_path, {"complete": True, "completed_nonrepeat": 48, "model_called": False})
    mark_score(tmp_path, {"complete": False, "error_type": "NameError"})
    assert remaining_steps(tmp_path) == ["score"]
    assert read_json(tmp_path / "status_generation.json")["complete"] is True


def test_complete_answer_ledger_dispatches_to_scoring_only(tmp_path, monkeypatch):
    source = (CODE / "src/schema_study/legacy/smoke_qwen.py").read_text(encoding="utf-8")
    assert "_read_requests" not in source
    from schema_study.legacy import smoke_qwen
    from schema_study.legacy.generation_ledger import mark_score
    rows = [dict(request_id=str(i),status='completed') for i in range(48)]
    rows += [dict(rows[i],repeat_check=True) for i in range(2)]
    monkeypatch.setattr(smoke_qwen, 'config', lambda: {'output_dir':str(tmp_path)})
    monkeypatch.setattr(smoke_qwen, 'read_jsonl', lambda path: rows)
    def forbidden(stage):
        raise AssertionError("Saved predictions must not trigger generation")
    monkeypatch.setattr(smoke_qwen, 'generate', forbidden)
    monkeypatch.setattr(smoke_qwen, 'score_saved', lambda path: mark_score(path, {'complete':True}))
    smoke_qwen.settle(tmp_path)
    generation = read_json(tmp_path / "status_generation.json")
    score = read_json(tmp_path / "status_score.json")
    assert generation["complete"] is True
    assert generation["model_called"] is False
    assert score["complete"] is True
    assert completed_ids([]) == set()


def test_job_script_stays_on_dev_and_uses_nil_batch():
    script = (CODE / "scripts/slurm/gpu_smoke.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --export=NIL" in script
    assert "\nsrun" not in script
    assert "/environments/training/bin/python" in script
    from schema_study.legacy.smoke_qwen import config

    settings = config()
    assert settings["splits"] == ["train", "dev"]
    assert "test" not in settings["splits"]
    import os, pytest
    if not os.environ.get("SCHEMA_STUDY_TEST_QWEN"):
        pytest.skip("Fixed offline Qwen snapshot not supplied")
    model = Path(os.environ["SCHEMA_STUDY_TEST_QWEN"])
    assert model.name == "b968826d9c46dd6066d109eabc6255188de91218"
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        assert (model / name).is_file()


def test_empty_prediction_is_valid_and_distinct_from_unparsed_text():
    schema = load_schema(CODE / "configs/schemas/biored.yaml")
    empty = parse_prediction_text('{"candidate_id":"c","labels":[]}', expected_candidate_id="c", schema=schema, level="P4")
    broken = parse_prediction_text("not json", expected_candidate_id="c", schema=schema, level="P4")
    assert empty["output_status"] == "valid" and empty["predicted_labels"] == []
    assert broken["output_status"] == "missing"
