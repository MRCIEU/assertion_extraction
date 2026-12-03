"""Synthetic tensor arithmetic only: no neural model constructed or loaded."""
from types import SimpleNamespace
import unittest
from schema_study.extraction.assistant_loss import assistant_position_loss


class AssistantLossTests(unittest.TestCase):
    def test_selected_loss_and_gradient_equal_dense_causal_ce(self):
        import torch
        import torch.nn.functional as F
        for dtype in (torch.float32,torch.bfloat16):
            torch.manual_seed(13)
            dense=torch.randn(2,9,17,dtype=dtype,requires_grad=True)
            selected=dense.detach().clone().requires_grad_()
            labels=torch.tensor([[-100]*5+[3,4,5,6],[-100]*3+[2,8,9]+[-100]*3])
            batch={'input_ids':torch.zeros_like(labels),'labels':labels,'attention_mask':torch.tensor([[1]*9,[1]*6+[0]*3])}
            calls=[]
            def tensor_fixture(**kwargs):
                self.assertNotIn('labels',kwargs)
                self.assertFalse(kwargs['use_cache'])
                positions=kwargs['logits_to_keep'];calls.append(positions.tolist())
                return SimpleNamespace(logits=selected[:,positions,:])
            expected=F.cross_entropy(dense[:,:-1,:].float().reshape(-1,17),labels[:,1:].reshape(-1),ignore_index=-100)
            observations=[]
            actual=assistant_position_loss(tensor_fixture,batch,observer=observations.append)
            self.assertEqual(observations[0]["selected_positions"],6)
            self.assertEqual(observations[0]["supervised_tokens"],7)
            self.assertFalse(observations[0]["dense_logits_fallback"])
            torch.testing.assert_close(actual,expected)
            expected.backward();actual.backward();torch.testing.assert_close(dense.grad,selected.grad)
            self.assertEqual(calls,[[2,3,4,5,6,7]])

    def test_no_supervision_fails_before_forward(self):
        import torch
        labels=torch.full((1,4),-100)
        def forbidden(**kwargs):raise AssertionError('Forward forbidden')
        with self.assertRaisesRegex(ValueError,'supervised'):
            assistant_position_loss(forbidden,{'input_ids':labels,'labels':labels,'attention_mask':torch.ones_like(labels)})

    def test_backend_ignoring_selection_fails(self):
        import torch
        labels=torch.tensor([[-100,-100,1,2]])
        with self.assertRaisesRegex(ValueError,'honour'):
            assistant_position_loss(lambda **kw:SimpleNamespace(logits=torch.zeros(1,4,3)),{'input_ids':labels,'labels':labels,'attention_mask':torch.ones_like(labels)})
