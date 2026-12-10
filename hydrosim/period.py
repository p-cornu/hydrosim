from dataclasses import dataclass

import pandas as pd


@dataclass
class Period:
    """Horizon de simulation : début, nombre de pas, pas de temps en secondes."""
    start: pd.Timestamp
    nb_pas: int
    resolution_s: float = 1800

    def __post_init__(self):
        self.start = pd.Timestamp(self.start)

    @property
    def index(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start, periods=self.nb_pas, freq=pd.Timedelta(seconds=self.resolution_s))
