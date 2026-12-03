"""Selected/dense loss and gradients for unequal-length examples; tensors only."""
from types import SimpleNamespace
import unittest
from schema_study.extraction.assistant_loss import assistant_position_loss


class FormalLossTests(unittest.TestCase):
    def test_accumulation_preserves_equal_example_objective(self):
        import torch
        import torch.nn.functional as F
        for dtype in (torch.float32,torch.bfloat16):
            torch.manual_seed(13)
            dense=torch.randn(16,11,19,dtype=dtype,requires_grad=True)
            selected=dense.detach().clone().requires_grad_()
            labels=torch.full((16,11),-100)
            for i in range(16):
                boundary=2+i%7;labels[i,boundary:10]=torch.arange(10-boundary)%18
                labels[i,9]=18  # Synthetic EOS target; final position is padding.
            reference=sum(F.cross_entropy(dense[i:i+1,:-1,:].float().reshape(-1,19),labels[i:i+1,1:].reshape(-1),ignore_index=-100) for i in range(16))/16
            actual=0
            for i in range(16):
                lab=labels[i:i+1]
                def tensor_only(**kwargs):return SimpleNamespace(logits=selected[i:i+1,kwargs['logits_to_keep'],:])
                actual=actual+assistant_position_loss(tensor_only,{'input_ids':torch.zeros_like(lab),'attention_mask':torch.tensor([[1]*10+[0]]),'labels':lab})/16
            torch.testing.assert_close(actual,reference);actual.backward();reference.backward()
            torch.testing.assert_close(selected.grad,dense.grad)
            self.assertTrue(bool((dense.grad[:,9:,:]==0).all()))


if __name__=='__main__':unittest.main()
