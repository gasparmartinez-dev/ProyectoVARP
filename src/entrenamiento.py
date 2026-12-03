# entrena() y curvas de aprendizaje

import copy

import matplotlib.pyplot as plt
import torch
from torch import nn


def dispositivo():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def a_tensores(X, y):
    """(N, H, W, 3) numpy -> (N, 3, H, W) tensor, que es lo que espera PyTorch."""
    return torch.from_numpy(X).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y).long()


@torch.no_grad()
def _evaluar(modelo, X, y, perdida, dev, tam_lote=256):
    modelo.eval()
    total, aciertos = 0.0, 0
    for i in range(0, len(X), tam_lote):
        xb, yb = X[i:i + tam_lote].to(dev), y[i:i + tam_lote].to(dev)
        salida = modelo(xb)
        total += perdida(salida, yb).item() * len(xb)
        aciertos += (salida.argmax(1) == yb).sum().item()
    return total / len(X), aciertos / len(X)


def entrena(modelo, Xtr, ytr, Xva, yva, epocas=30, lr=1e-3, tam_lote=64,
            weight_decay=0.0, paciencia=None, restaurar_mejor=False, semilla=42):
    dev = dispositivo()
    modelo.to(dev)
    perdida = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(semilla)

    hist = {"loss_train": [], "loss_val": [], "acc_train": [], "acc_val": []}
    mejor_loss, mejor_estado, sin_mejora = float("inf"), None, 0

    for epoca in range(epocas):
        modelo.train()
        orden = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), tam_lote):
            idx = orden[i:i + tam_lote]
            xb, yb = Xtr[idx].to(dev), ytr[idx].to(dev)
            opt.zero_grad()
            perdida(modelo(xb), yb).backward()
            opt.step()

        l_tr, a_tr = _evaluar(modelo, Xtr, ytr, perdida, dev)
        l_va, a_va = _evaluar(modelo, Xva, yva, perdida, dev)
        for k, v in zip(hist, (l_tr, l_va, a_tr, a_va)):
            hist[k].append(v)
        print(f"{epoca + 1:3d} | loss {l_tr:.4f} / {l_va:.4f} | acc {a_tr:.3f} / {a_va:.3f}")

        if l_va < mejor_loss:
            mejor_loss, sin_mejora = l_va, 0
            mejor_estado = copy.deepcopy(modelo.state_dict())
            hist["mejor_epoca"] = epoca + 1
        else:
            sin_mejora += 1
            if paciencia is not None and sin_mejora >= paciencia:
                print("Parada temprana")
                break

    if restaurar_mejor and mejor_estado is not None:
        modelo.load_state_dict(mejor_estado)
    return hist


@torch.no_grad()
def predecir_proba(modelo, X, tam_lote=256):
    """Probabilidad de la clase 1 (infectada) para cada imagen."""
    dev = next(modelo.parameters()).device
    modelo.eval()
    p = [torch.softmax(modelo(X[i:i + tam_lote].to(dev)), 1)[:, 1].cpu()
         for i in range(0, len(X), tam_lote)]
    return torch.cat(p).numpy()


def curvas(hist, titulo=""):
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, clave, nombre in zip(ejes, ("loss", "acc"), ("Pérdida", "Acierto")):
        ax.plot(hist[f"{clave}_train"], label="train")
        ax.plot(hist[f"{clave}_val"], label="val")
        ax.set_title(f"{nombre} {titulo}"); ax.set_xlabel("época"); ax.legend(); ax.grid(alpha=.3)