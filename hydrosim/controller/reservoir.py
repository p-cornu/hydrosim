from ..physique import bilan_volume
from .base import Controller


class ReservoirCtrl(Controller):
    """Fait évoluer le volume d'une retenue, pas après pas."""

    def __init__(self, element, dt, vol_init):
        super().__init__(element, dt)
        self.V = vol_init

    @property
    def z(self):
        return float(self.el.cote_de(self.V))

    def step(self, q_in, q_gen, q_bar=0.0, q_out=0.0):
        """Bilan de volume (physique.bilan_volume), avec les limites physiques :

        - une retenue ne descend jamais sous 0 : un apport négatif, un déversé ou un prélèvement
          imposés sont réduits à l'eau réellement disponible ;
        - le déversoir évacue un débit qui dépend de la cote en fin de pas (stable même à grand pas) ;
        - sous vol_min, on ne peut plus turbiner : le débit turbiné est réduit ;
        - au-dessus de vol_max, l'eau en trop déborde vers l'aval (ajoutée à QBAR).
        """
        n, dt = self.el.nom, self.dt
        q_in = max(q_in, -self.V / dt)  # un apport négatif ne peut pas prendre plus que l'eau présente
        sorties = q_bar + q_out
        if sorties > self.V / dt + q_in:  # sorties imposées réduites au prorata de l'eau disponible
            r = max(self.V / dt + q_in, 0.0) / sorties
            q_bar, q_out = q_bar * r, q_out * r
        dispo = (self.V - self.el.vol_min) / dt + q_in - q_bar - q_out
        q_turb = min(q_gen, max(dispo, 0.0))
        if self.el.z_dev is not None:
            q_bar += self._deversoir(q_in - q_turb - q_bar - q_out)
        self.V = bilan_volume(self.V, dt, q_in, q_turb + q_bar + q_out)
        debord = max(self.V - self.el.vol_max, 0.0) / dt
        self.V -= debord * dt
        return {f"{n}-QIN": q_in, f"{n}-QTURB": q_turb, f"{n}-QBAR": q_bar + debord,
                f"{n}-QOUT-AM": q_turb + q_bar + debord,
                f"{n}-QOUT": q_out, f"{n}-VOL": self.V, f"{n}-COT": self.z}

    def _deversoir(self, apport_net):
        """Débit Qd tel que Qd = f(Z(V + dt·(apport_net − Qd))) : cote de fin de pas, résolu par dichotomie."""
        bas, haut = 0.0, self.el.deverse(self.el.cote_de(self.V + self.dt * max(apport_net, 0.0)))
        for _ in range(50):
            q = (bas + haut) / 2
            if q < self.el.deverse(self.el.cote_de(self.V + self.dt * (apport_net - q))):
                bas = q
            else:
                haut = q
        return (bas + haut) / 2
