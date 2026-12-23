"""Regression tests for training and the data consumed by the browser."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

import train


class SequenceTests(unittest.TestCase):
    def test_targets_are_shifted_along_one_direction(self):
        tokens, targets = train.dataset(24, 2, length=13).tensors
        self.assertEqual(tokens.shape, (24, 12))
        torch.testing.assert_close(tokens[:, 1:], targets[:, :-1])
        directions = (targets - tokens) % 3
        self.assertEqual(directions.unique().tolist(), [1, 2])
        self.assertTrue(torch.all(directions == directions[:, :1]))

    def test_future_symbols_do_not_change_earlier_predictions(self):
        model = train.SequenceRNN().eval()
        sequences = torch.tensor([[0, 1, 2, 0], [0, 1, 0, 2]])
        logits, hidden = model(sequences, return_hidden=True)
        self.assertEqual(hidden.shape, (2, 4, 16))
        torch.testing.assert_close(logits[0, :2], logits[1, :2])
        torch.testing.assert_close(logits, model(sequences))

    def test_accuracy_excludes_only_the_ambiguous_first_step(self):
        targets = torch.tensor([[1, 2, 0]])
        predictions = torch.tensor([[0, 2, 0]])
        logits = torch.nn.functional.one_hot(predictions, num_classes=3).float()
        self.assertEqual(train.next_step_accuracy(logits, targets), 1.0)
        logits[0, 2] = torch.tensor([0, 1, 0])
        self.assertEqual(train.next_step_accuracy(logits, targets), 0.5)

    def check_report(self, report):
        self.assertTrue(0 <= report["accuracy"] <= 1)
        self.assertTrue(report["loss"])
        self.assertTrue(
            all(math.isfinite(loss) and loss >= 0 for loss in report["loss"])
        )
        self.assertTrue(report["examples"])
        for example in report["examples"]:
            self.assertGreater(report["test_steps"], report["train_steps"])
            self.assertEqual(len(example["tokens"]), report["test_steps"])
            self.assertEqual(example["tokens"][1:], example["target"][:-1])
            hidden = torch.tensor(example["hidden"])
            self.assertEqual(hidden.shape, (report["test_steps"], 16))
            self.assertTrue(torch.all(hidden.abs() <= 1))
            probabilities = torch.tensor(example["probabilities"])
            self.assertEqual(probabilities.shape, (report["test_steps"], 3))
            self.assertTrue(torch.all(probabilities >= 0))
            torch.testing.assert_close(
                probabilities.sum(-1), torch.ones_like(probabilities[..., 0])
            )
            self.assertEqual(probabilities.argmax(-1).tolist(), example["prediction"])

    def test_demo_data_is_consistent(self):
        path = Path(__file__).with_name("results.json")
        self.check_report(json.loads(path.read_text(encoding="utf-8")))

    def test_train_and_export_to_custom_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            train.main(["--epochs", "2", "--output", str(path)])
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(report["loss"]), 2)
        self.assertLess(report["loss"][-1], report["loss"][0])
        self.check_report(report)

    def test_invalid_epoch_count_preserves_prior_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            path.write_text("{}", encoding="utf-8")
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                train.main(["--epochs", "0", "--output", str(path)])
            self.assertEqual(path.read_text(encoding="utf-8"), "{}")


if __name__ == "__main__":
    unittest.main()
