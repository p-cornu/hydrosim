from dataclasses import dataclass

import numpy as np

from ..physique import interp2, table


@dataclass
class Reservoir:
    """Retenue : courbe cote = f(volume), volumes minimal et maximal, déversoir optionnel.

    Retenue longue (au fil de l'eau) : la surface n'est pas plate, la cote au barrage dépend aussi du
    débit qui traverse ; cote est alors un tableau cote[i, j] = Z(vol[i], q_cote[j]).

    vol_min : en dessous, on ne peut plus turbiner (prise d'eau dénoyée).
    vol_max : au-dessus, l'eau en trop déborde vers l'aval.
    deversoir = "seuil"  : l'eau passe par-dessus le seuil, débit selon la cote, tabulé (z_dev, q_dev),
                           ex. loi Q = C·ℓ·(Z − Z_seuil)^1,5 ; sans z_dev, pas de déversoir.
    deversoir = "vannes" : vannes pilotées ; débit donné en entrée (<r>-QBAR) et/ou ouverture qui maintient
                           la cote sous z_consigne (constante, ou série <r>-COT-CONS en entrée) ;
                           q_vannes_max : débit des vannes grandes ouvertes.
    Au-dessus de vol_max, l'eau déborde dans tous les cas.
    """
    nom: str
    vol: np.ndarray                  # m³, croissant
    cote: np.ndarray                 # m NGF, 1D (selon vol) ou 2D (selon vol et q_cote)
    vol_min: float | None = None     # m³
    vol_max: float | None = None     # m³
    z_dev: np.ndarray | None = None  # m NGF, croissant
    q_dev: np.ndarray | None = None  # m³/s
    q_cote: np.ndarray | None = None  # m³/s, croissant : débit traversant la retenue
    deversoir: str = "seuil"         # "seuil" ou "vannes"
    z_consigne: float | None = None  # m NGF
    q_vannes_max: float | None = None  # m³/s

    def __post_init__(self):
        """Vérifie les tables et les bornes (voir physique.table), fixe vol_min et vol_max par défaut."""
        n = self.nom
        if self.deversoir not in ("seuil", "vannes"):
            raise ValueError(f"{n} : deversoir = 'seuil' ou 'vannes', pas {self.deversoir!r}")
        self.vol, self.cote = table(f"{n} cote(vol)", self.vol, self.cote, monte=True)
        if self.cote.ndim == 2:
            self.q_cote, _ = table(f"{n} cote(q_cote)", self.q_cote, self.cote.T)
        self.z_dev, self.q_dev = table(f"{n} déversoir", self.z_dev, self.q_dev, positif=True)
        self.vol_min = self.vol[0] if self.vol_min is None else self.vol_min
        self.vol_max = self.vol[-1] if self.vol_max is None else self.vol_max
        if not self.vol[0] <= self.vol_min < self.vol_max <= self.vol[-1]:
            raise ValueError(f"{n} : il faut vol[0] ≤ vol_min < vol_max ≤ vol[-1]")
        if self.q_vannes_max is not None and self.q_vannes_max < 0:
            raise ValueError(f"{n} : q_vannes_max < 0")

    def cote_de(self, v, q=0.0):
        """Cote au barrage pour le volume v et le débit traversant q."""
        if self.cote.ndim == 2:
            return interp2(v, q, self.vol, self.q_cote, self.cote)
        return np.interp(v, self.vol, self.cote)

    def vol_de(self, z, q=0.0):
        """Volume pour la cote z (inverse de cote_de) au débit traversant q."""
        cotes = self.cote if self.cote.ndim == 1 else [self.cote_de(v, q) for v in self.vol]
        return float(np.interp(z, cotes, self.vol))

    def deverse(self, z) -> float:
        """Débit du déversoir à seuil (m³/s) à la cote z (m NGF) ; 0 sous le seuil ou sans déversoir."""
        return 0.0 if self.z_dev is None else float(np.interp(z, self.z_dev, self.q_dev, left=0.0))
