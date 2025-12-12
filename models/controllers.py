import torch.nn as nn
import torch.nn.functional as F
from models.nn import FFNet

class NeuralNetworkController(nn.Module):
    def __init__(self, nlayer=3, in_dim=2, out_dim=1, hidden_dim=64, u_lo=None, u_up=None,
                 x_equilibrium=None, u_equilibrium=None, activation='relu', arch='ff',
                 *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.net = FFNet(in_dim, out_dim, nlayer, hidden_dim, activation=activation)

        self.u_lo = u_lo
        self.u_up = u_up
        self.x_equilibrium = x_equilibrium
        self.u_equilibrium = u_equilibrium

        assert x_equilibrium.shape == (in_dim,)
        assert u_equilibrium.shape == (out_dim,)
        assert (u_equilibrium >= self.u_lo).all()
        assert (u_equilibrium <= self.u_up).all()

    def forward(self, x):
        unclipped_output = self.net(x) - self.net(self.x_equilibrium) + self.u_equilibrium
        # Instead of calling clamp direct, we use relu twice.
        # Currently auto_LIRPA doesn't handle clamp.
        f1 = F.relu(unclipped_output - self.u_lo) + self.u_lo
        f = -(F.relu(self.u_up - f1) - self.u_up)
        return f

    def _apply(self, fn):
        """Handles CPU/GPU transfer and type conversion."""
        super()._apply(fn)
        self.x_equilibrium = fn(self.x_equilibrium)
        self.u_equilibrium = fn(self.u_equilibrium)
        self.u_lo = fn(self.u_lo)
        self.u_up = fn(self.u_up)
        return self
