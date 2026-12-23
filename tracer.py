import sys

import numpy as np
import torch


def _fmt(t):
  a = t.numpy()
  stats = f"shape={a.shape}  mean={a.mean():+.4f} std={a.std():.4f} min={a.min():+.4f} max={a.max():+.4f}"
  values = np.array2string(a, precision=4, suppress_small=True, max_line_width=160, threshold=sys.maxsize)
  return f"{stats}\n{values}"

class Tracer:
  """Scrive su file input, output, pesi e variazioni solo nelle epoche scelte."""

  def __init__(self, X, target, epoche, path="trace_epochs.txt"):
    self.X = X.detach().clone()
    self.target = target.detach().clone()
    self.epoche = set(epoche)
    self.path = path
    self.precedente = {}  # valori dell'ultima epoca tracciata
    self.epoca_precedente = None
    open(path, "w").close()  # svuota il file a ogni esecuzione

  def __call__(self, epoca, model, loss=None):
    if epoca not in self.epoche:
      return

    records, handles, chiamate = [], [], {}

    def hook_per(nome):
      def hook(module, inputs, output):
        chiamate[nome] = chiamate.get(nome, 0) + 1
        chiave = f"{nome}#{chiamate[nome]}"
        for tipo, valori in (("in", inputs), ("out", output)):
          valori = valori if isinstance(valori, (tuple, list)) else (valori,)
          for i, v in enumerate(valori):
            if torch.is_tensor(v):
              records.append((f"{chiave} {tipo}[{i}]", v.detach().cpu().clone()))
      return hook

    for nome, module in model.named_modules():
      if nome and not list(module.children()):
        handles.append(module.register_forward_hook(hook_per(nome)))

    era_in_training = model.training
    try:
      model.eval()
      with torch.no_grad():
        device = next(model.parameters()).device
        X = self.X.to(device)
        pred = model(X).cpu()
    finally:
      for h in handles:
        h.remove()
      model.train(era_in_training)

    pesi = [(f"peso {n}", p.detach().cpu().clone()) for n, p in model.named_parameters()]

    with open(self.path, "a", encoding="utf-8") as f:
      titolo = f"=== Epoca {epoca}"
      if loss is not None:
        titolo += f" (loss training {loss:.5f})"
      print(titolo + " ===", file=f)
      print(f"Predizione: {pred.flatten().tolist()}   target: {self.target.flatten().tolist()}", file=f)

      voci = [("input.X", self.X.cpu())] + records + pesi
      for i, (nome, valore) in enumerate(voci):
        print(f"\n#{i:03d} {nome}\n{_fmt(valore)}", file=f)
        prima = self.precedente.get(nome)
        if prima is not None and prima.shape == valore.shape:
          delta = valore - prima
          if delta.abs().max() > 0:
            print(f"differenza dall'epoca {self.epoca_precedente}:\n{_fmt(delta)}", file=f)
          else:
            print(f"invariato dall'epoca {self.epoca_precedente}", file=f)

      print("\n" + "-" * 100 + "\n", file=f)

    self.precedente = dict(voci)
    self.epoca_precedente = epoca