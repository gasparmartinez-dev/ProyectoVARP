# MLP y CNN


# MLP
from torch import nn


class MLP(nn.Module):
    def __init__(self, tam, ocultas=(256, 64), clases=2):
        super().__init__()
        capas, n_in = [nn.Flatten()], 3 * tam * tam
        for n in ocultas:
            capas += [nn.Linear(n_in, n), nn.ReLU()]
            n_in = n
        capas.append(nn.Linear(n_in, clases))
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(x)