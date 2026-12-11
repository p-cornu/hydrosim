import math

from ..physique import bilan_volume
from .base import Controller


class ReservoirCtrl(Controller):
    """Fait évoluer le volume d'une retenue, pas après pas."""

    def __init__(self, element, dt, vol_init, q_am_init=0.0):
        """vol_init : volume initial (m³) ; q_am_init : débit rendu à l'aval au pas précédent (m³/s)."""
        super().__init__(element, dt)
        if not element.vol[0] <= vol_init <= element.vol[-1]:
            raise ValueError(f"{element.nom} : vol_init hors de la table cote-volume")
        self.V = vol_init
        self.q_am = q_am_init  # débit rendu à l'aval au dernier pas (cote d'une retenue longue)

    @property
    def z(self):
        """Cote actuelle (m NGF), selon le volume et le débit traversant."""
        return float(self.el.cote_de(self.V, self.q_am))

    def step(self, q_in, q_gen, q_bar=0.0, q_out=0.0, z_consigne=None):
        """Bilan de volume (physique.bilan_volume), avec les limites physiques :

        - une retenue ne descend jamais sous 0 : un apport négatif, un déversé ou un prélèvement
          imposés sont réduits à l'eau réellement disponible ;
        - seuil : le déversoir évacue un débit qui dépend de la cote en fin de pas (stable même à grand pas) ;
        - vannes : elles s'ouvrent pour que la cote de fin de pas ne dépasse pas la consigne, dans la limite
          de leur débit max (au-delà, la retenue monte) ;
        - sous vol_min, on ne peut plus turbiner : le débit turbiné est réduit ;
        - au-dessus de vol_max, l'eau en trop déborde vers l'aval (ajoutée à QBAR).
        """
        n, dt = self.el.nom, self.dt
        q_in, q_bar, q_out, dispo = self._limiter(q_in, q_bar, q_out)
        q_turb = min(q_gen, dispo)
        el = self.el
        if el.deversoir == "seuil" and el.z_dev is not None:
            q_bar += self._deversoir(q_in - q_turb - q_bar - q_out)
        elif el.deversoir == "vannes":
            z_c = el.z_consigne if z_consigne is None or math.isnan(z_consigne) else z_consigne
            if z_c is not None:
                v_fin = self.V + dt * (q_in - q_turb - q_bar - q_out)
                q_bar += max(v_fin - el.vol_de(z_c, self.q_am), 0.0) / dt
            if el.q_vannes_max is not None:
                q_bar = min(q_bar, el.q_vannes_max)
        self.V = bilan_volume(self.V, dt, q_in, q_turb + q_bar + q_out)
        debord = max(self.V - self.el.vol_max, 0.0) / dt
        self.V -= debord * dt
        self.q_am = q_turb + q_bar + debord
        return {f"{n}-QIN": q_in, f"{n}-QTURB": q_turb, f"{n}-QBAR": q_bar + debord,
                f"{n}-QOUT-AM": q_turb + q_bar + debord,
                f"{n}-QOUT": q_out, f"{n}-VOL": self.V, f"{n}-COT": self.z}

    def turbinable(self, q_in, q_bar=0.0, q_out=0.0):
        """Débit maximal turbinable ce pas-ci sans descendre sous vol_min."""
        return self._limiter(q_in, q_bar, q_out)[3]

    def _limiter(self, q_in, q_bar, q_out):
        """Apport négatif et sorties imposées réduits à l'eau présente ; renvoie aussi le débit turbinable."""
        dt = self.dt
        q_in = max(q_in, -self.V / dt)  # un apport négatif ne peut pas prendre plus que l'eau présente
        sorties = q_bar + q_out
        if sorties > self.V / dt + q_in:  # sorties imposées réduites au prorata de l'eau disponible
            r = max(self.V / dt + q_in, 0.0) / sorties
            q_bar, q_out = q_bar * r, q_out * r
        dispo = max((self.V - self.el.vol_min) / dt + q_in - q_bar - q_out, 0.0)
        return q_in, q_bar, q_out, dispo

    def _deversoir(self, apport_net):
        """Débit Qd tel que Qd = f(Z(V + dt·(apport_net − Qd))) : cote de fin de pas, résolu par dichotomie."""
        cote = lambda v: self.el.cote_de(v, self.q_am)
        bas, haut = 0.0, self.el.deverse(cote(self.V + self.dt * max(apport_net, 0.0)))
        for _ in range(50):
            q = (bas + haut) / 2
            if q < self.el.deverse(cote(self.V + self.dt * (apport_net - q))):
                bas = q
            else:
                haut = q
        return (bas + haut) / 2
