import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runner import current, models, results
from runner.__main__ import build_parser


class DecodingTests(unittest.TestCase):
    def test_cli_flags_are_exclusive_and_default_to_off(self):
        parser = build_parser()
        for prefix in (["current", "serve"], ["current", "verify"], ["current", "bench"], ["verify"], ["bench"]):
            args = [*prefix, "glm-5.2-fp8"]
            self.assertEqual(parser.parse_args(args).spec, "off")
            for name in ("mtp", "dspark"):
                for spelling in ("--use-" + name, "--use_" + name):
                    self.assertEqual(parser.parse_args([*args, spelling]).spec, name)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([*args, "--use-mtp", "--use-dspark"])

    def test_each_checkpoint_gets_the_requested_engine_method(self):
        for model in models.all_models():
            with self.subTest(model=model.key):
                self.assertNotIn("--speculative-config", current.engine_args(model, "off"))
                for method in ("mtp", "dspark"):
                    if method not in model.decoding_methods():
                        with self.assertRaises(ValueError):
                            current.engine_args(model, method)
                        continue
                    args = current.engine_args(model, method)
                    config = json.loads(args[args.index("--speculative-config") + 1])
                    self.assertEqual(config["method"], method)
                    self.assertGreater(config["num_speculative_tokens"], 0)
                self.assertEqual(current.engine_args(model, "on"), current.engine_args(model, model.decoding_methods()[0]))

    def test_explicit_method_on_top_level_commands_uses_current_runtime(self):
        parser = build_parser()
        for command in ("bench", "verify"):
            args = parser.parse_args([command, "glm-5.2-fp8", "--use-dspark"])
            with patch.object(current, "run", return_value=0) as run:
                self.assertEqual(args.func(args), 0)
                run.assert_called_once_with(args)
            self.assertEqual((args.action, args.spec), (command, "dspark"))

    def test_dspark_target_and_external_weights(self):
        deepseek = models.get("deepseek-v4-pro-fp8")
        self.assertEqual(current._target(deepseek, "mtp").weights, deepseek.weights)
        self.assertEqual(current._target(deepseek, "dspark").weights.name, "DeepSeek-V4-Pro-DSpark")
        for key, (draft_repo, _) in current.DSPARK_DRAFTS.items():
            args = current.engine_args(models.get(key), "dspark")
            config = json.loads(args[args.index("--speculative-config") + 1])
            self.assertEqual(Path(config["model"]).name, draft_repo.split("/")[-1])

    def test_historical_on_result_belongs_to_only_one_method(self):
        model = models.get("glm-5.2-fp8")
        with tempfile.TemporaryDirectory() as tmp, patch.object(models, "REPO_ROOT", Path(tmp)):
            previous = current.result_dir(model, "on")
            previous.mkdir(parents=True)
            meta = {"spec": "on", "engine_args": ["--speculative-config", '{"method":"mtp"}']}
            (previous / "smoke.json").write_text(json.dumps(meta))
            self.assertEqual(current.saved_result_dir(model, "mtp"), previous)
            self.assertNotEqual(current.saved_result_dir(model, "dspark"), previous)
            self.assertNotEqual(current.result_dir(model, "dspark"), current.result_dir(model, "mtp"))
        self.assertEqual(results.decoding_method({"serve_env": {"NO_SPEC_DECODING": "0"}}), "mtp")
