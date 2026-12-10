from dataclasses import dataclass

import numpy as np

from ..physique import chute_nette, interp2, puissance


@dataclass
class Usine:
    """Usine qui turbine l'eau de la retenue `reservoir`.

    Chute fixe     : courbe puissance ↔ débit (pc0, q), mesurée à hauteur de chute constante.
    Chute variable : P = CE·Q, CE tabulé selon la chute (h, ce) ou selon la chute et le débit
                     (h, q_ce, ce[i, j] = CE(h[i], q_ce[j])) ; voir physique.py.
    Niveau aval    : cote fixe (cote_aval = 253.0), retenue aval (cote_aval = "BAS"),
                     ou rivière dont le niveau monte avec le débit rejeté (courbe tarage_q → tarage_z).
    p_max, q_max   : puissance et débit maximaux de la machine (chute fixe : bornes de la courbe par défaut).
    vitesse_max    : variation max de puissance de la machine (MW par minute) ; None = instantanée.
    """
    nom: str
    reservoir: str
    pc0: np.ndarray | None = None       # MW, croissant
    q: np.ndarray | None = None         # m³/s
    h: np.ndarray | None = None         # m, croissant
    ce: np.ndarray | None = None        # MW/(m³/s), 1D (selon h) ou 2D (selon h et q_ce)
    q_ce: np.ndarray | None = None      # m³/s, croissant
    cote_aval: float | str | None = None
    tarage_q: np.ndarray | None = None  # m³/s, croissant
    tarage_z: np.ndarray | None = None  # m NGF
    k_pertes: float = 0.0               # s²/m⁵, pertes d'énergie dans les conduites
    p_max: float | None = None          # MW
    q_max: float | None = None          # m³/s
    vitesse_max: float | None = None    # MW/min

    def __post_init__(self):
        for k in ("pc0", "q", "h", "ce", "q_ce", "tarage_q", "tarage_z"):
            if getattr(self, k) is not None:
                setattr(self, k, np.asarray(getattr(self, k), float))
        if self.ce is None and self.pc0 is None:
            raise ValueError(f"{self.nom} : il faut une courbe P/Q ou une courbe CE")
        if self.chute_variable and type(self) is Usine and self.cote_aval is None and self.tarage_q is None:
            raise ValueError(f"{self.nom} : chute variable sans niveau aval (cote_aval ou tarage)")
        if not self.chute_variable:
            self.p_max = self.pc0[-1] if self.p_max is None else min(self.p_max, self.pc0[-1])
            self.q_max = self.q[-1] if self.q_max is None else min(self.q_max, self.q[-1])

    @property
    def chute_variable(self) -> bool:
        return self.ce is not None

    def chute(self, z_amont, z_aval, q):
        """Chute nette : Z_amont − Z_aval − k·Q² ; Z_aval lu sur la courbe de tarage si elle existe."""
        if self.tarage_q is not None:
            z_aval = np.interp(q, self.tarage_q, self.tarage_z)
        return chute_nette(z_amont - z_aval, self.k_pertes, q)

    def _ce(self, hn, q):
        """CE lu dans la table ; hors de la table, CE ∝ H (CE = ρ·g·H·η, η gardé) ; nul si la chute est nulle."""
        h = min(max(hn, self.h[0]), self.h[-1])
        ce = interp2(h, q, self.h, self.q_ce, self.ce) if self.ce.ndim == 2 else np.interp(h, self.h, self.ce)
        return max(ce * hn / h, 0.0)

    def q_de(self, p, z_amont=None, z_aval=None):
        """Débit qui donne la puissance p ; si p est inatteignable, débit de la puissance maximale.

        Avec pertes de charge, P(Q) = CE(H − k·Q²)·Q passe par un maximum : on le cherche sur une grille,
        puis on résout P(Q) = p par dichotomie sur la partie croissante.
        """
        if not self.chute_variable:
            return float(np.interp(p, self.pc0, self.q))
        h0 = self.chute(z_amont, z_aval, 0.0)
        ce0 = self._ce(h0, 0.0)
        if ce0 <= 0 or p <= 0:
            return 0.0  # pas de chute ou rien demandé : la machine ne produit rien
        turbine_avec_pertes = self.k_pertes > 0 and not isinstance(self, Pompe)
        q_lim = self.q_max or (np.sqrt(h0 / self.k_pertes) if turbine_avec_pertes else 4 * p / ce0)
        grille = np.linspace(0, q_lim, 201)
        q_pmax = grille[np.argmax([self.p_de(q, z_amont, z_aval) for q in grille])]
        if self.p_de(q_pmax, z_amont, z_aval) <= p:
            return float(q_pmax)
        bas, haut = 0.0, q_pmax
        for _ in range(50):
            q = (bas + haut) / 2
            bas, haut = (q, haut) if self.p_de(q, z_amont, z_aval) < p else (bas, q)
        return float((bas + haut) / 2)

    def p_de(self, q, z_amont=None, z_aval=None):
        if not self.chute_variable:
            return float(np.interp(q, self.q, self.pc0))
        return float(puissance(self._ce(self.chute(z_amont, z_aval, q), q), q))


@dataclass
class Pompe(Usine):
    """Pompe : prend l'eau dans `reservoir` (retenue basse) et la remonte dans `destination` (retenue haute).

    P = CE·Q avec la hauteur à franchir H = Z_destination − Z_reservoir + k·Q² (les pertes s'ajoutent).
    """
    destination: str = None

    def chute(self, z_amont, z_aval, q):
        return z_amont - z_aval + self.k_pertes * q**2
