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


# CNN
class CNN(nn.Module):
    def __init__(self, canales=(16, 32, 64), clases=2):
        super().__init__()
        capas, c_in = [], 3
        for c in canales:
            capas += [nn.Conv2d(c_in, c, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        capas += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, clases)]
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(x)