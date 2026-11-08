import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch

from motivation.models import MLP
from motivation.monitor import get_jacobian, get_interlayer_singular_values, log_jacobians


class MonitorTests(unittest.TestCase):
    def test_first_mlp_jacobian_and_unchanged_parameter_gradients(self):
        torch.manual_seed(0)
        model = MLP(3, "CIFAR10", width=4).double()
        model(torch.randn(3, 3, 32, 32, dtype=torch.double)).square().sum().backward(retain_graph=True)
        gradients = [p.grad.clone() for p in model.parameters()]
        spectra = get_interlayer_singular_values(model.activations)
        self.assertEqual(len(spectra), 2)
        for i, (a_in, a_out) in enumerate(zip(model.activations[:-1], model.activations[1:])):
            expected = model.hidden[i + 1].weight * (a_in[0] > 0)[None, :]
            actual = get_jacobian(a_in, a_out)
            self.assertEqual(actual.shape, (4, 4))
            torch.testing.assert_close(actual, expected)
            self.assertFalse(actual.requires_grad)
            np.testing.assert_allclose(spectra[f"layer_{i}_to_{i + 1}"],
                                       torch.linalg.svdvals(expected).detach().numpy())
        for p, before in zip(model.parameters(), gradients):
            torch.testing.assert_close(p.grad, before)

    def test_archive_contains_first_example_spectrum(self):
        x = torch.tensor([[1., -2.], [3., 4.], [-1., -1.]], requires_grad=True)
        y = x.relu() * torch.tensor([2., 3.])
        y.sum().backward(retain_graph=True)
        before = x.grad.clone()
        with tempfile.TemporaryDirectory() as directory:
            path = log_jacobians([x, y], Path(directory) / "step_0.zip")
            self.assertTrue(zipfile.is_zipfile(path))
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(archive.files, ["layer_0_to_1"])
                np.testing.assert_allclose(archive["layer_0_to_1"], [2, 0])
        torch.testing.assert_close(x.grad, before)

    def test_rectangular_jacobian(self):
        x = torch.randn(2, 3, requires_grad=True)
        weights = torch.tensor([[1., 0., 0.], [0., 2., 0.]])
        y = x @ weights.T
        torch.testing.assert_close(get_jacobian(x, y), weights)
        spectra = get_interlayer_singular_values([x, y])["layer_0_to_1"]
        np.testing.assert_allclose(spectra, [2, 1])

    def test_training_batchnorm(self):
        x = torch.tensor([[1., 2.], [3., -1.], [-2., 4.]], dtype=torch.double, requires_grad=True)
        bn = torch.nn.BatchNorm1d(2, track_running_stats=False).double().train()
        full = torch.autograd.functional.jacobian(bn, x)
        expected = full[0, :, 0, :]
        y = bn(x)
        y.square().sum().backward(retain_graph=True)
        before = x.grad.clone()
        torch.testing.assert_close(get_jacobian(x, y, chunk_size=1), expected)
        torch.testing.assert_close(get_jacobian(x, y, chunk_size=3), expected)
        torch.testing.assert_close(x.grad, before)


if __name__ == "__main__":
    unittest.main()
