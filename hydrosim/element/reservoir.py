from dataclasses import dataclass

import numpy as np


@dataclass
class Reservoir:
    """Retenue : courbe cote = f(volume), volumes minimal et maximal, déversoir optionnel.

    vol_min : en dessous, on ne peut plus turbiner (prise d'eau dénoyée).
    vol_max : au-dessus, l'eau en trop déborde vers l'aval.
    Déversoir (évacuation des crues) : débit évacué selon la cote, tabulé (z_dev, q_dev),
    ex. loi Q = C·L·(Z − Z_seuil)^1,5.
    """
    nom: str
    vol: np.ndarray                  # m³, croissant
    cote: np.ndarray                 # m NGF
    vol_min: float | None = None     # m³
    vol_max: float | None = None     # m³
    z_dev: np.ndarray | None = None  # m NGF, croissant
    q_dev: np.ndarray | None = None  # m³/s

    def __post_init__(self):
        self.vol, self.cote = np.asarray(self.vol, float), np.asarray(self.cote, float)
        self.vol_min = self.vol[0] if self.vol_min is None else self.vol_min
        self.vol_max = self.vol[-1] if self.vol_max is None else self.vol_max

    def cote_de(self, v):
        return np.interp(v, self.vol, self.cote)

    def deverse(self, z) -> float:
        return 0.0 if self.z_dev is None else float(np.interp(z, self.z_dev, self.q_dev, left=0.0))
