import numpy as np

from .base import Controller


class BiefCtrl(Controller):
    """Garde l'historique des débits amont ; débit aval = somme pondérée de cet historique."""

    def __init__(self, element, dt, hist=None, q_init=0.0):
        super().__init__(element, dt)
        self.w = element.reponse(dt)
        if hist is not None and len(hist) != len(self.w):
            raise ValueError(f"Historique du bief {element.source}>{element.aval} incompatible : autre pas de temps ?")
        self.hist = np.full(len(self.w), float(q_init)) if hist is None else np.asarray(hist, float)  # hist[k] = Q(t − k·dt)

    def step(self, q_amont):
        """Q_aval(t) = Σ_k w_k · Q_amont(t − k·dt)"""
        self.hist = np.roll(self.hist, 1)
        self.hist[0] = q_amont
        return float(self.w @ self.hist)
