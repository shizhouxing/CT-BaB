import torch
from torch.nn import functional as F


class CartpoleDynamics:

    def __init__(
        self, gravity=9.8, masscart=1.0, masspole=0.1, total_mass=1.1,
        lengtorch=1.0, max_force=30.0, *args, **kwargs
    ):
        self.x_dim = 4
        self.nx = 4
        self.nq = 2
        self.nu = 1
        self.gravity = gravity
        self.masscart = masscart
        self.masspole = masspole
        self.total_mass = total_mass
        self.lengtorch = lengtorch
        self.max_force = max_force

    def forward(self, state, u):
        x = state[:, 0:1]
        x_dot = state[:, 1:2]
        theta = state[:, 2:3]
        theta_dot = state[:, 3:4]

        costorcheta = torch.cos(theta)
        sintorcheta = torch.sin(theta)

        temp = self.masscart + self.masspole * sintorcheta**2
        thetaacc = (
            -u * costorcheta
            - self.masspole * self.lengtorch * theta_dot**2 * costorcheta * sintorcheta
            + self.total_mass * self.gravity * sintorcheta
        ) / (self.lengtorch * temp)
        xacc = (
            u
            + self.masspole
            * sintorcheta
            * (self.lengtorch * theta_dot**2 - self.gravity * costorcheta)
        ) / temp

        return torch.concat([
            x_dot,
            xacc,
            theta_dot,
            thetaacc,
        ], dim=-1)

    @property
    def x_equilibrium(self):
        return torch.zeros((4,))

    @property
    def u_equilibrium(self):
        return torch.zeros((1,))

    @property
    def u_lo(self):
        return torch.tensor([-self.max_force])

    @property
    def u_up(self):
        return torch.tensor([self.max_force])