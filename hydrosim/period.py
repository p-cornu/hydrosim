from dataclasses import dataclass

import pandas as pd


@dataclass
class Period:
    """Horizon de simulation : début, nombre de pas, pas de temps en secondes."""
    start: pd.Timestamp
    nb_pas: int
    resolution_s: float = 1800

    def __post_init__(self):
        """Convertit start en pd.Timestamp ; refuse un nombre de pas < 1 ou un pas de temps ≤ 0."""
        self.start = pd.Timestamp(self.start)
        if not (int(self.nb_pas) == self.nb_pas >= 1 and self.resolution_s > 0):
            raise ValueError(f"Period : il faut nb_pas entier ≥ 1 et resolution_s > 0 (reçu {self.nb_pas}, {self.resolution_s})")
        self.nb_pas = int(self.nb_pas)

    @property
    def index(self) -> pd.DatetimeIndex:
        """Instants de début des nb_pas pas de temps."""
        return pd.date_range(self.start, periods=self.nb_pas, freq=pd.Timedelta(seconds=self.resolution_s))
