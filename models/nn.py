import torch.nn as nn


def get_activation(activation):
    if activation == 'relu':
        activation = nn.ReLU()
    elif activation == 'leaky_relu':
        activation = nn.LeakyReLU()
    elif activation == 'none':
        activation = nn.Identity()
    else:
        raise NotImplementedError
    return activation


class FFNet(nn.Module):
    def __init__(self, in_dim, out_dim, depth, width, bias=True, last_bias=True, activation='relu'):
        super().__init__()
        self.depth = depth
        assert depth > 0
        if isinstance(width, int):
            width = [width]
        if len(width) == 1:
            width = width * (depth - 1)
        self.width = width
        if not bias:
            last_bias = False
        activation = get_activation(activation)
        if depth == 1:
            layers = [nn.Linear(in_dim, out_dim, bias=last_bias)]
        else:
            layers = [nn.Linear(in_dim, width[0], bias=bias)]
            layers.append(activation)
            for i in range(depth - 2):
                layers.append(nn.Linear(width[i], width[i + 1], bias=bias))
                layers.append(activation)
            layers.append(nn.Linear(width[-1], out_dim, bias=last_bias))
        self.project_layer = layers[-1]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
