from dataclasses import dataclass

from ..physique import hayami, retard_pur


@dataclass
class Bief:
    """Tronçon de rivière qui amène un débit amont (ex. HAUT-QGEN) jusqu'à une retenue aval.

    tau_s : temps de trajet moyen de l'eau (s).
    peclet : étalement de l'onde (Hayami) ; None = l'onde arrive sans se déformer (retard pur).
    """
    source: str  # débit amont, ex. "HAUT-QGEN"
    aval: str    # retenue aval, ex. "MILIEU"
    tau_s: float = 0.0
    peclet: float | None = None

    def __post_init__(self):
        if self.peclet is not None and self.tau_s <= 0:
            raise ValueError(f"Bief {self.source}>{self.aval} : l'étalement (peclet) demande un temps de trajet > 0")

    def reponse(self, dt: float):
        """Poids w_k tels que Q_aval(t) = Σ w_k·Q_amont(t − k·dt) (voir physique.py)."""
        return retard_pur(self.tau_s, dt) if self.peclet is None else hayami(self.tau_s, self.peclet, dt)
