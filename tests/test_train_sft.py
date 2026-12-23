"""只测试训练前的数据与控制逻辑，不构造模型或运行梯度更新。"""
from dataclasses import replace
from pathlib import Path
import unittest

from datapilot.benchmark import MODEL, REVISION, SEED, TRAIN_DATA_VERSION, training_tasks
from datapilot.sft.eval_epochs import best_epochs, epoch_path
from datapilot.prompts import VERSION
from datapilot.sft.train_sft import (OUTPUTS, Settings, expected_parameters, pad_batch, parse_args,
                                  prepare, select_samples, trainer_options)


class Tokenizer:
    """以字符码代替真实 token，末尾模拟 EOS 和模板换行。"""
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        prefix = [1, 2, 3]
        if add_generation_prompt:
            return prefix
        return prefix + list(map(ord, messages[-1]["content"])) + [0, 10]

    def decode(self, ids):
        return "".join(map(chr, ids))


class TrainingPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Settings(MODEL, REVISION, TRAIN_DATA_VERSION, VERSION, SEED, ["q_proj", "v_proj"],
                           8, 16, 0.0, 1e-4, 1, 8, 1, 512, 16, 4)
        cls.tasks = training_tasks()

    def test_default_is_preflight_only(self):
        self.assertIsNone(parse_args([]).train)
        self.assertIsNone(parse_args(["--config", "other.yaml"]).train)
        self.assertEqual(parse_args(["--train", "smoke"]).train, "smoke")
        self.assertEqual(parse_args(["--train", "full"]).train, "full")

    def test_config_guards(self):
        for patch in (dict(data_version="d2-v2"), dict(data_version="d2-v1"), dict(revision="old"),
                      dict(smoke_samples=2), dict(rank=0), dict(gradient_accumulation=0),
                      dict(learning_rate=float("nan")), dict(target_modules=["q_proj", "q_proj"]),
                      dict(target_modules=["wrong"])):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                replace(self.cfg, **patch)

    def test_target_dimensions(self):
        shapes = {"model.layers.0.self_attn.q_proj.weight": [1536, 1536],
                  "model.layers.0.self_attn.v_proj.weight": [256, 1536]}
        self.assertEqual(expected_parameters(self.cfg, 1, shapes), 38912)
        with self.assertRaises(ValueError):
            expected_parameters(self.cfg, 2, shapes)
        with self.assertRaises(ValueError):
            expected_parameters(replace(self.cfg, rank=512), 1, shapes)

    def test_select_modes(self):
        smoke = select_samples(self.tasks, self.cfg, "smoke")
        self.assertEqual(len({t["template"] for t in smoke}), 16)
        self.assertEqual(smoke, select_samples(self.tasks, self.cfg, "smoke"))
        self.assertEqual(select_samples(self.tasks, self.cfg, "full"), self.tasks)
        with self.assertRaises(ValueError):
            select_samples([dict(self.tasks[0], split="dev")], self.cfg, "full")

    def test_padding_preserves_eos_even_when_pad_equals_eos(self):
        samples, info = prepare(self.tasks[:1] + self.tasks[12:13], Tokenizer(), self.cfg)
        batch = pad_batch(samples, 0)
        self.assertEqual(info["truncation_rate"], 0)
        self.assertNotEqual(len(samples[0]["input_ids"]), len(samples[1]["input_ids"]))
        for i, sample in enumerate(samples):
            n = len(sample["input_ids"])
            padding = info["max_tokens"] - n
            self.assertEqual(batch["attention_mask"][i], [1] * n + [0] * padding)
            self.assertEqual(batch["labels"][i][:4], [-100, -100, -100, ord("S")])
            self.assertEqual(batch["labels"][i][n-1:], [0] + [-100] * padding)
            self.assertEqual(batch["input_ids"][i][n:], [0] * padding)

    def test_overflow_stops_before_truncation(self):
        with self.assertRaisesRegex(ValueError, "超长"):
            prepare(self.tasks[:1], Tokenizer(), replace(self.cfg, max_length=4))
        with self.assertRaises(ValueError):
            pad_batch([], 0)

    def test_trainer_plan(self):
        self.assertNotEqual(OUTPUTS["smoke"], OUTPUTS["full"])
        self.assertEqual(OUTPUTS["smoke"], Path("artifacts/sft-smoke-v2"))
        self.assertEqual(OUTPUTS["full"], Path("artifacts/sft-v2"))
        opts = trainer_options(self.cfg, "full", Path("unused"))
        self.assertEqual(opts["num_train_epochs"], 1)
        self.assertTrue(opts["dataset_kwargs"]["skip_prepare_dataset"])
        self.assertEqual(opts["per_device_train_batch_size"] * opts["gradient_accumulation_steps"], 8)
        self.assertFalse(opts["packing"])
        self.assertEqual(trainer_options(self.cfg, "smoke", OUTPUTS["smoke"])["num_train_epochs"], 4)

    def test_epoch_run(self):
        args = parse_args(["--train", "full", "--epoch-run", "artifacts/sft-v3"])
        self.assertEqual(epoch_path(args.epoch_run, 2), Path("artifacts/sft-v3/sft-v3-e2"))
        self.assertIsNone(parse_args(["--train", "full"]).epoch_run)
        with self.assertRaises(SystemExit):
            parse_args(["--train", "smoke", "--epoch-run", "artifacts/oops"])

    def test_epoch_tie(self):
        rows = [dict(epoch=i, correct=n) for i, n in enumerate([77, 82, 82, 80], 1)]
        self.assertEqual(best_epochs(rows), [2, 3])
        self.assertEqual(best_epochs(rows[:2]), [2])
