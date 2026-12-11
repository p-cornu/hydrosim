class Controller:
    """Base : un controller porte l'état d'un élément et le fait avancer d'un pas dt (s)."""

    def __init__(self, element, dt: float):
        """element : paramètres de l'objet ; dt : pas de temps (s)."""
        self.el, self.dt = element, dt

    def step(self, **entrees) -> dict:
        """Avance d'un pas ; renvoie les résultats nommés <RESERVOIR>-<GRANDEUR> (ex. {"BAS-VOL": …})."""
        raise NotImplementedError
