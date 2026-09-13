"""CPU regressions for the gradient mask used by the occlusion correction.

Execute the assignment from train.py without importing its CUDA-only dependencies.
Run with: python -m unittest discover -s tests -v
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from utils.dual_loss_utils import DualLoss2View

ROOT = Path(__file__).resolve().parents[1]


def training_gradient_mask(gradients, sort_order=None):
    tree = ast.parse((ROOT / 'train.py').read_text())
    assignments = [node for node in ast.walk(tree)
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'grad_counts'
                           for target in node.targets)]
    if len(assignments) != 1:
        raise AssertionError('Expected the single training grad_counts assignment')
    tensors = []
    for gradient in gradients:
        tensor = torch.zeros_like(gradient, requires_grad=True)
        tensor.grad = gradient
        tensors.append(tensor)
    env = {'torch': torch, 'viewspace_point_tensor_list': tensors,
           'sort_t': torch.arange(len(tensors)) if sort_order is None else sort_order}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(ROOT / 'train.py'), 'exec'), env)
    return env['grad_counts']


def correction():
    return DualLoss2View(SimpleNamespace(
        l1_hidden_from_iter=20000, l1_occlusion_from_iter=20000, num_frames=100,
        hidden_steepness=3, occlusion_steepness=3, use_equality=True))


class GradientActivityTest(unittest.TestCase):
    def test_negative_and_cancelling_gradients_are_active(self):
        gradients = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [1., -1., 0.],
                                  [0., -1., 0.], [0., 0., 0.], [1e-10, 0., 0.]])
        actual = training_gradient_mask([gradients])
        self.assertEqual(actual.tolist(), [[True, True, True, True, False, False]])

    def test_activity_is_invariant_to_screen_axis_sign(self):
        gradients = torch.tensor([[2., 1., 0.], [1., 2., 0.], [0., 0., 0.]])
        original = training_gradient_mask([gradients])
        for signs in ([1., -1., 1.], [-1., 1., 1.], [-1., -1., 1.]):
            with self.subTest(signs=signs):
                self.assertTrue(torch.equal(original, training_gradient_mask([gradients * torch.tensor(signs)])))

    def test_mask_retains_time_sorting(self):
        later = torch.tensor([[-1., 0., 0.], [0., 0., 0.]])
        earlier = torch.tensor([[0., 0., 0.], [1., -1., 0.]])
        self.assertEqual(training_gradient_mask([later, earlier], torch.tensor([1, 0])).tolist(),
                         [[False, True], [True, False]])

    def test_both_active_views_do_not_trigger_occlusion_correction(self):
        gradients = [torch.tensor([[-1., 0., 0.]]), torch.tensor([[1., 0., 0.]])]
        deforms = torch.stack([torch.ones(1, 58), torch.zeros(1, 58)]).requires_grad_()
        loss, fraction = correction().compute_occlusion_loss(
            1000, torch.tensor([0., .5]), deforms, torch.ones(2, 1, dtype=torch.bool),
            training_gradient_mask(gradients), 0.)
        self.assertIsNone(loss)
        self.assertEqual(fraction.item(), 0.)

    def test_truly_inactive_first_view_still_receives_correction(self):
        gradients = [torch.zeros(1, 3), torch.tensor([[-1., 0., 0.]])]
        deforms = torch.stack([torch.ones(1, 58), torch.zeros(1, 58)]).requires_grad_()
        loss, _ = correction().compute_occlusion_loss(
            1000, torch.tensor([0., .5]), deforms, torch.ones(2, 1, dtype=torch.bool),
            training_gradient_mask(gradients), 0.)
        self.assertIsNotNone(loss)
        self.assertGreater(loss.item(), 0.)
        loss.backward()
        self.assertGreater(deforms.grad[0].abs().sum().item(), 0.)
        self.assertEqual(deforms.grad[1].abs().sum().item(), 0.)


if __name__ == '__main__':
    unittest.main()
