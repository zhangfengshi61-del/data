import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from lars_ntb.artifacts import profiles
from lars_ntb.joint import coefficients_to_sid
from lars_ntb.ordering import reorder, target_counts
from lars_ntb.solver import lasso_code


class EncoderTests(unittest.TestCase):
    def test_target_counts_exclude_first_interaction_and_reject_interleaving(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.txt"
            path.write_text("USER\tITEM\n0\t2\n0\t1\n0\t2\n1\t1\n1\t0\n", encoding="utf-8")
            np.testing.assert_array_equal(target_counts(path, 3), [1, 1, 1])
            with path.open("a", encoding="utf-8") as stream:
                stream.write("0\t1\n")
            with self.assertRaises(ValueError):
                target_counts(path, 3)

    def test_exact_lasso_soft_threshold_for_orthogonal_atoms(self):
        response = torch.tensor([[1.0, -.25, .05], [.1, 0., -.35]], dtype=torch.float64)
        result = lasso_code(response, torch.eye(3, dtype=torch.float64), penalty=.1)
        expected = response.sign() * (response.abs() - .1).clamp_min(0)
        torch.testing.assert_close(result.coefficients, expected)
        self.assertLess(result.max_kkt_violation, 1e-10)

    def test_code_selection_ties_and_pad(self):
        coefficients = torch.tensor([[-.5, .5, .2, .01], [0., .2, .05, 0.]], dtype=torch.float64)
        codes = coefficients_to_sid(coefficients, 3, tolerance=.05)
        self.assertEqual(codes.tolist(), [[0, 1, 2], [1, 4, 4]])

    def test_ntb_strict_improvement_and_eligibility(self):
        coefficients = np.array([[1., .9, .8], [1., .9, .2], [1., .9, 0.]])
        base = coefficients_to_sid(torch.from_numpy(coefficients), 3).numpy()
        reordered, audit = reorder(base, coefficients, np.array([0, 1, 2]), rho=.8)
        np.testing.assert_array_equal(reordered, [[0, 2, 1], [0, 1, 2], [0, 1, 3]])
        np.testing.assert_array_equal(base, [[0, 1, 2], [0, 1, 2], [0, 1, 3]])
        self.assertEqual(audit["eligible_items"], 1)
        self.assertEqual(audit["reordered_items"], 1)
        self.assertEqual((audit["c2_before"], audit["c2_after"]), (36, 26))

    def test_manuscript_and_archive_profiles_are_distinct(self):
        paper, archive = profiles("v41"), profiles("archive")
        self.assertEqual(set(paper), set(archive))
        self.assertTrue(all(p["dictionary_size"] == 768 and p["epsilon"] == 1e-8 for p in paper.values()))
        self.assertEqual(paper["microlens-tiger"]["beam"], 30)
        self.assertEqual(archive["microlens-tiger"]["beam"], 20)
        self.assertEqual(archive["beauty-tiger"]["epsilon"], .03)
        for name in ("toys-rpg", "microlens-rpg"):
            self.assertEqual(paper[name]["lars_lr"], paper[name]["ntb_lr"])
            self.assertNotEqual(archive[name]["lars_lr"], archive[name]["ntb_lr"])

    def test_pad_bucket_is_fixed_and_accounted_for(self):
        coefficients = np.array([[1., .9, .8], [1., .9, .2], [1., .9, 0.], [1., 0., 0.]])
        base = coefficients_to_sid(torch.from_numpy(coefficients), 3).numpy()
        counts = np.array([0, 1, 2, 4])
        excluded, e = reorder(base, coefficients, counts)
        included, i = reorder(base, coefficients, counts, include_pad=True)
        np.testing.assert_array_equal(excluded, included)
        self.assertEqual(e["excluded_pad_weight"], 5)
        self.assertEqual(i["excluded_pad_weight"], 0)
        self.assertEqual(i["c2_before"] - e["c2_before"], 25)
        self.assertEqual(i["c2_after"] - e["c2_after"], 25)

    def test_cli_writes_matching_tiger_and_rpg_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            np.save(path / "embedding.npy", np.array([[1., .7, .6], [1., .7, .3], [1., .7, 0.]]))
            np.save(path / "dictionary.npy", np.eye(3))
            (path / "train.txt").write_text("USER\tITEM\n0\t0\n0\t1\n0\t2\n0\t2\n", encoding="utf-8")
            output = path / "encoded"
            command = [sys.executable, "-m", "lars_ntb", "--embeddings", str(path / "embedding.npy"),
                       "--dictionary", str(path / "dictionary.npy"), "--dictionary-size", "3",
                       "--train", str(path / "train.txt"), "--solver-jobs", "1", "--output", str(output)]
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for method in ("lars", "ntb"):
                codes = np.load(output / method / "codes.npy", allow_pickle=False)
                vocab = json.loads((output / method / "sid_vocab.json").read_text(encoding="utf-8"))
                self.assertEqual(codes.tolist(), [[int(token[7:-1]) for token in vocab[f"item_{i}"]]
                                                  for i in range(len(codes))])
            self.assertEqual(json.loads((output / "MANIFEST.json").read_text())["training_targets"], 3)
            second = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("Output already exists", second.stderr)


if __name__ == "__main__":
    unittest.main()
