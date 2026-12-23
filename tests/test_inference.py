"""Check the files and intensity scale used by both inference entry points."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

from dataloader import load_subject
from inference import Inference
from model.factory import checkpoint_paths
from preprocessing import block_indices


class FixedPrediction(torch.nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, inputs, mask):
        values = torch.arange(self.channels, dtype=inputs.dtype) - 1.5
        return torch.cat((values.expand(*mask.shape[:-1], -1), mask), dim=-1)


class InferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.subject = self.root / "sample"
        self.subject.mkdir()
        self.affine = np.diag([1.5, 1.5, 2.0, 1.0])
        self.mask = np.ones((18, 18, 18), dtype=np.float32)
        self.mask[5:8, 5:8, 5:8] = 0
        self.save("bmask_clean", self.mask)
        self.image = np.arange(self.mask.size, dtype=np.float32).reshape(self.mask.shape)
        self.dwi = np.repeat(self.image[..., None], 7, axis=-1)
        for name in ("dti_set1_L1", "dti_set1_L2", "dti_set1_L3", "diff_meandwi_corrected"):
            self.save("sample_" + name, self.image)
        self.save("sample_dwi6_set1", self.dwi)

    def save(self, name, data):
        nib.save(nib.Nifti1Image(data, self.affine), self.subject / f"{name}.nii.gz")

    def test_inference_uses_only_diffusion_inputs_and_preserves_predictions(self):
        subjects = self.root / "subjects.txt"
        subjects.write_text("sample\n", encoding="utf-8")
        for cnn in (False, True):
            with self.subTest(cnn=cnn):
                output = self.root / ("cnn" if cnn else "hummid")
                for path in checkpoint_paths(self.root, cnn):
                    torch.save({}, path)
                models = FixedPrediction(1), FixedPrediction(7)
                with patch.object(Inference, "model_pair", return_value=models), patch.object(
                    Inference, "block_indices", lambda mask: block_indices(mask, block_size=16)
                ):
                    Inference.main(cnn=cnn, argv=[
                        "--data-root", str(self.root), "--subjects", str(subjects),
                        "--model-dir", str(self.root), "--output-dir", str(output),
                        "--device", "cpu", "--batch-size", "4",
                    ])
                for name, channels in (("t1w", 1), ("dwi", 7)):
                    result = nib.load(output / "sample" / name / f"sample_pred_shared_{name}.nii.gz")
                    np.testing.assert_array_equal(result.affine, self.affine)
                    expected = self.mask[..., None] * (np.arange(channels) - 1.5)
                    np.testing.assert_array_equal(result.get_fdata(), expected)

    def test_training_still_requires_both_targets(self):
        with self.assertRaises(FileNotFoundError):
            load_subject(self.root, "sample")
        self.save("sample_t1w_conform", self.image)
        with self.assertRaises(FileNotFoundError):
            load_subject(self.root, "sample")
        self.save("sample_dwi6_ref", self.dwi)
        volumes = load_subject(self.root, "sample")
        np.testing.assert_array_equal(volumes.reference_t1w, self.image[..., None])
        np.testing.assert_array_equal(volumes.reference_dwi, self.dwi)
