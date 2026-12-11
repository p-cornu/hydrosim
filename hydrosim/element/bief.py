from dataclasses import dataclass

import numpy as np

from ..physique import hayami, retard_pur, table


@dataclass
class Bief:
    """Tronçon de rivière qui amène un débit amont (ex. HAUT-QGEN) jusqu'à une retenue aval.

    tau_s : temps de trajet moyen de l'eau (s).
    peclet : étalement de l'onde (Hayami) ; None = l'onde arrive sans se déformer (retard pur).
    q_tau → tau_q : temps de trajet selon le débit amont (l'onde va plus vite à fort débit) ; remplace tau_s.
    """
    source: str  # débit amont, ex. "HAUT-QGEN"
    aval: str    # retenue aval, ex. "MILIEU"
    tau_s: float = 0.0
    peclet: float | None = None
    q_tau: np.ndarray | None = None  # m³/s, croissant
    tau_q: np.ndarray | None = None  # s

    def __post_init__(self):
        """Vérifie la table τ(Q) (voir physique.table), τ ≥ 0, et τ > 0 et Pe > 0 si un étalement est donné."""
        nom = f"Bief {self.source}>{self.aval}"
        self.q_tau, self.tau_q = table(f"{nom} τ(Q)", self.q_tau, self.tau_q, positif=True)
        taus = [self.tau_s] if self.q_tau is None else self.tau_q
        if min(taus) < 0 or self.peclet is not None and self.peclet <= 0:
            raise ValueError(f"{nom} : τ ≥ 0 et peclet > 0")
        if self.peclet is not None and min(taus) <= 0:
            raise ValueError(f"Bief {self.source}>{self.aval} : l'étalement (peclet) demande un temps de trajet > 0")

    def tau(self, q=0.0):
        """Temps de trajet τ (s) pour un débit amont q (m³/s)."""
        return self.tau_s if self.q_tau is None else float(np.interp(q, self.q_tau, self.tau_q))

    def reponse(self, dt: float, q=0.0):
        """Poids w_k tels que Q_aval(t) = Σ w_k·Q_amont(t − k·dt) (voir physique.py), pour un débit amont q."""
        return self._poids(self.tau(q), dt)

    def longueur(self, dt: float) -> int:
        """Nombre de pas d'historique nécessaires : réponse au temps de trajet le plus long."""
        return len(self._poids(self.tau_s if self.q_tau is None else self.tau_q.max(), dt))

    def _poids(self, tau, dt):
        """Poids du retard pur, ou de Hayami si un étalement est donné, pour le temps de trajet tau (s)."""
        return retard_pur(tau, dt) if self.peclet is None else hayami(tau, self.peclet, dt)
