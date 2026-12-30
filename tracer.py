import sys

import numpy as np
import torch


def _fmt(t):
  a = t.numpy()
  stats = f"shape={a.shape}  mean={a.mean():+.4f} std={a.std():.4f} min={a.min():+.4f} max={a.max():+.4f}"
  values = np.array2string(a, precision=4, suppress_small=True, max_line_width=160, threshold=sys.maxsize)
  return f"{stats}\n{values}"


class Tracer:
  """Scrive su file solo le differenze (epoca finale - epoca iniziale) di attivazioni e pesi."""

  def __init__(self, X, titolo, epoca_iniziale=0, epoca_finale=50, path="trace_epochs.txt"):
    self.X = X.detach().clone()
    self.titolo = titolo
    self.epoca_iniziale = epoca_iniziale
    self.epoca_finale = epoca_finale
    self.path = path
    self.iniziali = None
    self.scritto = False

  def __call__(self, epoca, model, loss=None):
    if epoca == self.epoca_iniziale:
      self.iniziali = self._cattura(model)
    elif epoca == self.epoca_finale:
      self._scrivi(self._cattura(model))

  def _cattura(self, model):
    records, handles, chiamate = {}, [], {}

    def hook_per(nome):
      def hook(module, inputs, output):
        chiamate[nome] = chiamate.get(nome, 0) + 1
        chiave = f"{nome}#{chiamate[nome]}"
        for tipo, valori in (("in", inputs), ("out", output)):
          valori = valori if isinstance(valori, (tuple, list)) else (valori,)
          for i, v in enumerate(valori):
            if torch.is_tensor(v):
              records[f"{chiave} {tipo}[{i}]"] = v.detach().cpu().clone()
      return hook

    for nome, module in model.named_modules():
      if nome and not list(module.children()):
        handles.append(module.register_forward_hook(hook_per(nome)))

    era_in_training = model.training
    try:
      model.eval()
      with torch.no_grad():
        device = next(model.parameters()).device
        model(self.X.to(device))
    finally:
      for h in handles:
        h.remove()
      model.train(era_in_training)

    for n, p in model.named_parameters():
      records[f"peso {n}"] = p.detach().cpu().clone()
    return records

  def _scrivi(self, finali):
    if self.iniziali is None:
      raise RuntimeError(f"Epoca {self.epoca_iniziale} mai tracciata: impossibile calcolare le differenze")

    with open(self.path, "a", encoding="utf-8") as f:
      print(f"=== {self.titolo} | differenze epoca {self.epoca_finale} - epoca {self.epoca_iniziale} ===", file=f)
      for i, (nome, finale) in enumerate(finali.items()):
        iniziale = self.iniziali.get(nome)
        print(f"\n#{i:03d} {nome}", file=f)
        if iniziale is None or iniziale.shape != finale.shape:
          print("non confrontabile", file=f)
          continue
        delta = finale - iniziale
        print(_fmt(delta) if delta.abs().max() > 0 else "invariato", file=f)
      print("\n" + "-" * 100 + "\n", file=f)

    self.scritto = True