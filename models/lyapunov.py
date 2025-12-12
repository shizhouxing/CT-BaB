import math
import typing

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.nn import FFNet


class QuadraticLyapunov(nn.Module):
    """
    A quadratic Lyapunov function.
    This neural network output is V(x) = (x-x*)^T(εI+RᵀR)(x-x*),
    R is the parameters to be optimized.
    """

    def __init__(self, x_dim: int, R_rows: int, R_scale: float = 1.0, eps: float = 1e-4,
                 R: typing.Optional[torch.Tensor] = None, x_scale: float = 1.0,
                 *args, **kwargs):
        """
        Args:
          x_dim: The dimension of state
          R_rows: The number of rows in matrix R.
          V(x) = x^T(εI+RᵀR)x (goal_state assumed to be 0)
          x_scale: Scale factor for x in the Lyapunov function
        """
        super().__init__(*args, **kwargs)
        self.x_dim = x_dim
        self.R_rows = R_rows
        self.R_scale = R_scale
        self.eps = eps
        self.x_scale = x_scale
        assert eps >= 0
        if R is None:
            R = (torch.rand((R_rows, self.x_dim)) - 0.5) * R_scale
        self.register_parameter(name="R", param=torch.nn.Parameter(R))

    def get_Q(self, R):
        """Compute Q = εI + R^T R"""
        return self.eps * torch.eye(self.x_dim, device=R.device) + R.T @ R

    def forward(self, x):
        x = x * self.x_scale
        lyap = torch.sum(x * (x @ self.get_Q(self.R)), axis=1, keepdim=True)
        return lyap

    def V_and_dV(self, x, x_next, dx, kappa=0):
        x = x * self.x_scale
        x_next = x_next * self.x_scale
        dx = dx * self.x_scale

        xR = x @ self.R.T
        dxR = dx @ self.R.T

        V = (
            (x ** 2).sum(dim=-1, keepdim=True) * self.eps
            + (xR ** 2).sum(dim=-1, keepdim=True)
        )

        dV = (((2 * xR + dxR) * dxR ).sum(dim=-1, keepdim=True)
            + self.eps * ((2 * x + dx) * dx).sum(dim=-1, keepdim=True))

        if kappa > 0:
            dV = dV + kappa * V
        return V, dV

    def diff(self, x, x_next, kappa=0, lyapunov_x=None):
        x = x * self.x_scale
        x_next = x_next * self.x_scale
        # Legacy code
        # V(x) = (x_t - x_*)^T Q (x_t - x_*)
        # V(x_next) = (x_next - x_*)^T Q (x_next - x_*)
        # dV = (x_next - x_*)^T Q (x_next - x_*) - (1-kappa) (x_t - x_*)^T Q (x_t - x_*)
        #    = x_next^T Q x_next
        #        - (1-kappa) x_t^T Q x_t
        #        - 2 (x_next - (1-kappa) x_t)^T Q x_*
        #        + kappa * x_*^T Q x_*
        #    = (x_next - sqrt(1-kappa) x_t)^T Q (x_next + sqrt(1-kappa) x_t)
        #        - 2 (x_next - (1-kappa)x_t)^T Q x_*
        #        + kappa * x_*^T Q x_*
        if kappa == 0:
            x_d1 = x_next - x
            x_s = x_next + x
        else:
            sqrt_1_minus_kappa = math.sqrt(1 - kappa)
            x_d1 = x_next - sqrt_1_minus_kappa * x
            x_s = x_next + sqrt_1_minus_kappa * x
        Q = self.get_Q(self.R)
        dV = torch.sum(x_d1 * (x_s @ Q), axis=-1, keepdim=True)
        return dV


class NeuralNetworkLyapunov(QuadraticLyapunov):

    def __init__(self, x_dim: int, R_rows: int, R_scale: float, eps: float,
                 width: int, depth: int, V_psd_form: str = "L1", scale=1.0, activation='relu',
                 nn_scale=1.0, quad_scale=1.0, x_scale: float = 1.0, *args, **kwargs
    ):
        super().__init__(x_dim, R_rows, R_scale, eps, x_scale=x_scale)

        # goal_state assumed to be 0
        self.register_buffer('goal_state', torch.zeros(x_dim))

        self.V_psd_form = V_psd_form
        self.scale = scale
        self.nn_scale = nn_scale
        self.quad_scale = quad_scale

        self.net = FFNet(self.x_dim, 1, depth, width, activation=activation)

    def forward(self, x):
        V_psd = self._psd(x)
        V_net1 = self._net1(x)
        V = V_psd + V_net1 * self.nn_scale
        V = V * self.scale
        return V

    def _psd(self, x):
        if self.V_psd_form == 'quadratic':
            return super().forward(x)
        else:
            return self._psd_l1(x, self.R)

    def _net1(self, x):
        """The first network with bias."""
        V_net1 = self.net(x) - self.net(self.goal_state)
        V_net1 = F.relu(V_net1) + F.relu(-V_net1)
        return V_net1

    def _psd_l1(self, x, R):
        """|(εI+RᵀR)(x-x*)|₁"""
        x = x - self.goal_state
        Rx = x @ self.get_Q(R)
        output = (F.relu(Rx) + F.relu(-Rx)).sum(dim=-1, keepdim=True)
        return output

    def V_and_dV(self, x, x_next, dx, kappa=0):
        if self.V_psd_form == "quadratic":
            V_psd = super().forward(x)
            dV_psd = super().diff(x, x_next, kappa)

            V_net = self._net1(x) * self.nn_scale
            V_net_next = self._net1(x_next) * self.nn_scale
            dV = V_net_next - V_net * (1 - kappa)

            V = V_net + V_psd
            dV = dV + dV_psd
        else:
            V = self.forward(x)
            V_next = self.forward(x_next)
            dV = V_next - V * (1 - kappa)

        return V, dV
