import torch
from torch.nn import functional as F


class PVTOLDynamics:

    def __init__(
        self, mass=4.0, inertia=0.0475, dist=0.25, gravity=9.8, max_force=39.2,
        *args, **kwargs
    ):
        self.nx = 6
        self.nq = 3
        self.nu = 2
        self.mass = mass
        self.inertia = inertia
        self.dist = dist
        self.gravity = gravity
        self.x_dim = 6

    def forward(self, state, u):
        """
        Compute the continuous-time dynamics (batched, pytorch).
        This is the actual computation that will be bounded using auto_LiRPA.
        """
        x = state[:, 0:1]
        y = state[:, 1:2]
        theta = state[:, 2:3]
        x_d = state[:, 3:4]
        y_d = state[:, 4:5]
        theta_d = state[:, 5:6]

        u_1 = u[:, 0:1]
        u_2 = u[:, 1:2]

        sin_theta = torch.sin(theta)
        cos_theta = torch.cos(theta)
        x_change = x_d * cos_theta - y_d * sin_theta
        y_change = x_d * sin_theta + y_d * cos_theta
        theta_change = theta_d
        x_d_change = y_d * theta_d - self.gravity * sin_theta
        y_d_change = -x_d * theta_d - self.gravity * cos_theta + (u_1 + u_2) / self.mass
        theta_d_change = (u_1 - u_2) * self.dist / self.inertia

        return torch.concat([
            x_change, y_change, theta_change,
            x_d_change, y_d_change, theta_d_change
        ], dim=-1)

    @property
    def x_equilibrium(self):
        return torch.zeros((6,))

    @property
    def u_equilibrium(self):
        return torch.full((2,), (self.mass * self.gravity) / 2)

    @property
    def u_lo(self):
        return torch.tensor([0., 0.])

    @property
    def u_up(self):
        return self.u_equilibrium * 2