"""Synthetic, network-free tests; no neural model is constructed or loaded."""
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from schema_study import model_preparation as assets
from schema_study import prepared_qwen as prepared


def synthetic_metadata():
    rows = []
    for name in assets.FILES:
        data = b"synthetic"
        rows.append({"rfilename": name, "size": len(data),
                     "blobId": hashlib.sha1(b"blob 9\0" + data).hexdigest()})
    return {"id": assets.MODEL_ID, "sha": assets.REVISION, "siblings": rows}


class SyntheticTokenizer:
    pad_token_id = 0
    eos_token_id = ord("!")

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert enable_thinking is False
        text = "".join(m["role"] + ":" + m["content"] + "!" for m in messages)
        if add_generation_prompt:
            text += "assistant:"
        return self.encode(text) if tokenize else text


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.plan = assets.expected_manifest(synthetic_metadata())

    def tearDown(self):
        self.temp.cleanup()

    def config(self):
        return prepared.execution_configuration(self.root, self.root / "receipt.json", seed=13)

    def test_exact_revision_and_inventory(self):
        assets.validate_manifest(self.plan)
        for mutation in ("revision", "extra", "duplicate", "too_large"):
            metadata = synthetic_metadata()
            if mutation == "revision": metadata["sha"] = "main"
            if mutation == "extra": metadata["siblings"].append({"rfilename": "remote.py"})
            if mutation == "duplicate": metadata["siblings"][-1] = metadata["siblings"][0]
            if mutation == "too_large": metadata["siblings"][0]["size"] = assets.MAX_BYTES + 1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                assets.expected_manifest(metadata)

    def test_upstream_git_blob_and_sha256(self):
        path = self.root / "synthetic"
        path.write_bytes(b"synthetic")
        spec = {**self.plan["files"][0], "name": "synthetic"}
        result = assets.verify_file(path, spec)
        self.assertEqual(result["sha256"], hashlib.sha256(b"synthetic").hexdigest())
        spec.update(upstream_algorithm="sha256", upstream_digest=result["sha256"])
        assets.verify_file(path, spec)
        path.write_bytes(b"tampered!")
        with self.assertRaises(ValueError): assets.verify_file(path, spec)

    def test_symlink_and_repository_paths_rejected(self):
        other = self.root / "other"
        other.mkdir()
        link = self.root / "link"
        link.symlink_to(other)
        with self.assertRaises(ValueError): assets.external_directory(link / "child")
        (other / ".git").write_text("gitdir: elsewhere")
        with self.assertRaises(ValueError): assets.external_directory(other / "assets")

    def test_exclusive_lock(self):
        with assets.destination_lock(self.root):
            with self.assertRaises(BlockingIOError):
                with assets.destination_lock(self.root): pass
        with assets.destination_lock(self.root): pass

    def test_existing_file_is_verified_without_network(self):
        spec = self.plan["files"][0]
        (self.root / spec["name"]).write_bytes(b"synthetic")
        with patch.object(assets.urllib.request, "urlopen", side_effect=AssertionError("network")):
            self.assertEqual(assets.download_one(self.root, spec, 0)["acquisition"], "reused")
            (self.root / spec["name"]).write_bytes(b"tampered!")
            with self.assertRaises(ValueError): assets.download_one(self.root, spec, 0)

    def test_download_is_bounded_and_published_after_verification(self):
        spec = self.plan["files"][0]
        class Response(io.BytesIO):
            url = "https://huggingface.co/synthetic"
        for content in (b"oversized synthetic", b"short", b"tampered!"):
            with self.subTest(content=content), patch.object(assets.urllib.request, "urlopen", return_value=Response(content)):
                with self.assertRaises(ValueError): assets.download_one(self.root, spec, time.monotonic() + 10)
                self.assertFalse((self.root / spec["name"]).exists())
                self.assertFalse(list(self.root.glob(".partial-*")))
        with patch.object(assets.urllib.request, "urlopen", return_value=Response(b"synthetic")):
            self.assertEqual(assets.download_one(self.root, spec, time.monotonic() + 10)["acquisition"], "downloaded")
        self.assertEqual((self.root / spec["name"]).read_bytes(), b"synthetic")

    def test_acquisition_rejects_unreviewed_destination(self):
        (self.root / "someone-elses-download").write_text("occupied")
        with self.assertRaises(ValueError): assets.acquire(self.plan, self.root)

    def test_manifest_total_and_algorithm(self):
        for field, value in (("expected_bytes", 0), ("format", "other")):
            bad = {**self.plan, field: value}
            with self.assertRaises(ValueError): assets.validate_manifest(bad)
        bad = copy.deepcopy(self.plan)
        bad["files"][0]["upstream_algorithm"] = "unverified"
        with self.assertRaises(ValueError): assets.validate_manifest(bad)

    def test_configuration_fails_closed(self):
        config = self.config()
        prepared.validate_configuration(config)
        for field, value in (("revision", "main"), ("precision", "fp32"), ("quantization", "4bit"),
                             ("enable_thinking", True), ("local_files_only", False),
                             ("trust_remote_code", True), ("seed", [13, 42]), ("seed", True),
                             ("checkpoint_path", "relative"), ("tokenizer_path", "/different")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                prepared.validate_configuration({**config, field: value})

    def test_lora_matches_existing_contract(self):
        tree = ast.parse((Path(prepared.__file__).parents[1] / "legacy" / "learning_conditions.py").read_text())
        targets = next(n.value for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LORA_TARGET_MODULES" for t in n.targets))
        self.assertEqual(list(ast.literal_eval(targets)), self.config()["lora"]["target_modules"])
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "lora_configuration")
        result = next(n.value for n in ast.walk(func) if isinstance(n, ast.Return))
        old = {ast.literal_eval(k): ast.literal_eval(v) for k, v in zip(result.keys, result.values) if isinstance(v, ast.Constant)}
        for key, value in self.config()["lora"].items():
            if key != "target_modules": self.assertEqual(value, old[key])

    def test_no_implicit_loader_invocation_or_network_flags(self):
        # Inspect the future loader instead of calling it, even with a mock.
        tree = ast.parse(Path(prepared.__file__).read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_verified_model")
        call = next(n for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "from_pretrained")
        flags = {k.arg: ast.literal_eval(k.value) for k in call.keywords if isinstance(k.value, ast.Constant)}
        self.assertTrue(flags["local_files_only"])
        self.assertFalse(flags["trust_remote_code"])
        self.assertTrue(flags["use_safetensors"])
        self.assertIsNone(flags["device_map"])
        with self.assertRaises(FileNotFoundError): prepared.verified_identity(self.config(), tokenizer_only=True)

    def test_render_counts_and_training_boundary(self):
        tokenizer = SyntheticTokenizer()
        messages = [{"role": "system", "content": "synthetic"}, {"role": "user", "content": "alpha"}]
        prompt = prepared.render_tokens(tokenizer, messages)
        row = prepared.render_tokens(tokenizer, messages, "beta")
        self.assertEqual(row["input_ids"][:row["prompt_tokens"]], prompt["input_ids"])
        self.assertEqual(row["target_tokens"], len("beta!"))
        self.assertEqual(row["input_ids"][-1], tokenizer.eos_token_id)

    def test_no_guessed_prefix_boundary(self):
        class Broken(SyntheticTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                result = super().apply_chat_template(messages, **kwargs)
                if not kwargs["add_generation_prompt"]: return [99] + result
                return result
        with self.assertRaises(ValueError):
            prepared.render_tokens(Broken(), [{"role": "user", "content": "synthetic"}], "answer")

    def test_zero_shot_and_content_validation(self):
        for messages in ([], [{"role": "assistant", "content": "demo"}],
                         [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}],
                         [{"role": "user", "content": 5}]):
            with self.assertRaises(ValueError): prepared.validate_messages(messages)

    def test_manifest_counts_without_text_in_output(self):
        source = self.root / "input.jsonl"
        output = self.root / "counts.jsonl"
        row = {"request_id": "synthetic-1", "messages": [{"role": "user", "content": "synthetic text"}], "assistant": "answer"}
        source.write_text(json.dumps(row) + "\n")
        summary = prepared.count_manifest(SyntheticTokenizer(), source, output, {"synthetic": True})
        self.assertEqual(summary["totals"]["records"], 1)
        self.assertNotIn("synthetic text", output.read_text())
        self.assertNotIn("answer", output.read_text())
        with self.assertRaises(FileExistsError): prepared.count_manifest(SyntheticTokenizer(), source, output, {})

    def test_failed_count_does_not_publish_partial_output(self):
        source = self.root / "duplicates.jsonl"
        row = {"request_id": "synthetic", "messages": [{"role": "user", "content": "a"}]}
        source.write_text((json.dumps(row) + "\n") * 2)
        output = self.root / "counts.jsonl"
        with self.assertRaises(ValueError): prepared.count_manifest(SyntheticTokenizer(), source, output, {})
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".pending-*")))


if __name__ == "__main__":
    unittest.main()
