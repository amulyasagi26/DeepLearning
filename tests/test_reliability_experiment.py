"""Checks for the partial-reliability marker intervention."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from data import SHADES
from reliability_experiment import ReliabilityDataset
import reliability_experiment as extension


class ReliabilityTests(unittest.TestCase):
    def test_changed_checkpoint_is_rejected_before_test_data_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            training = output / "training"
            training.mkdir()
            checkpoint = output / "model.pt"
            checkpoint.write_bytes(b"original checkpoint")
            extension.base.write_json(training / "protocol.json", extension.base.marker_specification())
            extension.base.write_json(training / "completed.json", {"models": {
                "clean": {"path": str(checkpoint), "sha256": extension.checkpoint_hash(checkpoint)}
            }})
            checkpoint.write_bytes(b"changed checkpoint")
            with patch.object(extension, "load_test_data") as load_test:
                with self.assertRaisesRegex(ValueError, "Frozen checkpoint changed"):
                    extension.evaluate(output, output / "report", "unused", "cpu")
                load_test.assert_not_called()
            self.assertFalse((output / "report").exists())

    def test_exact_nested_reproducible_assignments_and_unchanged_labels(self):
        images = torch.rand(100, 1, 28, 28)
        original = images.clone()
        source = TensorDataset(images, torch.arange(100) % 10)
        low = ReliabilityDataset(source, .5, 1042)
        high = ReliabilityDataset(source, .75, 1042)
        repeated = ReliabilityDataset(source, .5, 1042)
        self.assertEqual(int(low.matching.sum()), 50)
        self.assertEqual(int(high.matching.sum()), 75)
        self.assertTrue(torch.all(~low.matching | high.matching))
        self.assertTrue(torch.equal(low.matching, repeated.matching))
        self.assertTrue(torch.equal(low.offsets, repeated.offsets))
        self.assertTrue(torch.equal(low.offsets, high.offsets))
        for view in (low, high, ReliabilityDataset(source, 0, 3042), ReliabilityDataset(source, 1, 3042)):
            for i in range(len(view)):
                image, label = view[i]
                marker = view.marker_class(i, label)
                self.assertEqual(int(label), i % 10)
                self.assertEqual(marker == int(label), bool(view.matching[i]))
                self.assertTrue(torch.all(image[:, :4, :4] == SHADES[marker]))
                self.assertTrue(torch.equal(image[:, 4:, :], original[i, :, 4:, :]))
                self.assertTrue(torch.equal(image[:, :4, 4:], original[i, :, :4, 4:]))
                self.assertTrue(torch.equal(image, view[i][0]))
        self.assertTrue(torch.equal(images, original))


if __name__ == "__main__":
    unittest.main()
