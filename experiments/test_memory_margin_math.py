"""Small synthetic checks only, no trained model or development data."""
import unittest

import torch


def project(g, h):
    inner = (g*h).sum()
    return g if inner >= 0 else g - inner/h.square().sum()*h


class HeadConstraintTest(unittest.TestCase):
    def test_feasible_and_zero(self):
        g = torch.tensor([1., 2.])
        for h in (g, torch.zeros_like(g)):
            self.assertTrue(torch.equal(project(g, h), g))

    def test_head_gradient_and_bound(self):
        gen = torch.Generator().manual_seed(9001)
        f = torch.randn((32, 8), dtype=torch.float64, generator=gen)
        f[:, -1] = 1
        w = torch.randn((10, 8), dtype=torch.float64, generator=gen, requires_grad=True)
        y = torch.arange(32) % 10
        outside = torch.arange(10)[None, :]//2 != y[:, None]//2

        def objective(v):
            z = f @ v.T
            return (z.logsumexp(1)-z.masked_fill(outside, -torch.inf).logsumexp(1)).mean()

        h, = torch.autograd.grad(objective(w), w)
        z = f @ w.detach().T
        expected = (z.softmax(1)-z.masked_fill(outside, -torch.inf).softmax(1)).T @ f/len(f)
        torch.testing.assert_close(h, expected, atol=1e-12, rtol=1e-12)
        # Force a conflict without making the projected vector zero.
        g = torch.randn(h.shape, dtype=h.dtype, generator=gen)
        g -= ((g*h).sum()/h.square().sum()+1)*h
        d = project(g, h)
        self.assertLess((g*h).sum(), 0)
        self.assertAlmostEqual((d*h).sum().item(), 0, places=12)
        self.assertLess(d.norm(), g.norm())
        L = f.square().sum(1).mean()
        for eta in (1e-4, .01, .1):
            delta = objective(w-eta*d)-objective(w)
            self.assertLessEqual(float(delta.detach()+eta*(h*d).sum()),
                                 float(.5*eta**2*L*d.square().sum())+1e-12)
