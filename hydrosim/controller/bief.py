import numpy as np

from ..physique import exiger

from .base import Controller


class BiefCtrl(Controller):
    """Garde l'historique des débits amont ; débit aval = somme pondérée de cet historique.

    Temps de trajet variable : chaque débit entré garde les poids de son propre temps de trajet,
    donc toute l'eau entrée finit par sortir (volume conservé).
    """

    def __init__(self, element, dt, hist=None, q_init=0.0):
        """hist : historique repris d'un Etat (m³/s) ; sinon débit q_init (m³/s) sur tout l'historique."""
        super().__init__(element, dt)
        n = element.longueur(dt)
        exiger(hist is None or len(hist) == n, f"Historique du bief {element.source}>{element.aval} incompatible : autre pas de temps ?")
        self.hist = np.full(n, float(q_init)) if hist is None else np.asarray(hist, float)  # hist[k] = Q(t − k·dt)
        self.w = element.reponse(dt) if element.q_tau is None else None
        self._cache = {}

    def _poids(self, q):
        """Poids w_k (−) d'un débit amont q (m³/s), complétés de zéros ; mis en cache par temps de trajet."""
        tau = round(self.el.tau(q))
        if tau not in self._cache:
            w = self.el.reponse(self.dt, q)
            self._cache[tau] = np.pad(w, (0, len(self.hist) - len(w)))
        return self._cache[tau]

    def step(self, q_amont):
        """Q_aval(t) = Σ_k w_k · Q_amont(t − k·dt), avec w calculé au débit de chaque instant passé si τ dépend de Q."""
        self.hist = np.roll(self.hist, 1)
        self.hist[0] = q_amont
        if self.w is not None:
            return float(self.w @ self.hist)
        return float(sum(q * self._poids(q)[k] for k, q in enumerate(self.hist)))
