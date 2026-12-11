import math

from ..element.usine import Pompe
from .base import Controller


class UsineCtrl(Controller):
    """Suit une consigne de puissance PC0 (MW) ou de débit (m³/s) ; cotes prises en début de pas.

    Choisit aussi le nombre de groupes en marche : celui qui approche le mieux la consigne,
    à débit minimal (meilleur rendement), sans faire tourner un groupe sous son minimum technique.
    """

    def __init__(self, element, dt, pc0_init=None):
        """pc0_init : puissance du pas précédent (MW), pour la vitesse de variation."""
        super().__init__(element, dt)
        self.pc0 = pc0_init  # puissance du pas précédent, pour la vitesse de variation

    def step(self, z_amont=None, z_aval=None, pc0=None, q=None):
        """Un pas : consigne pc0 (MW) ou débit q (m³/s), cotes amont / aval de début de pas (m NGF) ; renvoie PC0, QGEN, NB-GROUPES, CHUTE."""
        el, n_ = self.el, self.el.nom
        z = (z_amont, z_aval)
        if q is None:
            n, q = self._repartir(self._borner(pc0), *z)
        else:
            n, q = self._groupes_pour(max(q, 0.0), *z)
        p = el.p_de(q, *z, n)
        self.pc0 = p
        out = {f"{n_}-PC0": p, f"{n_}-QGEN": q, f"{n_}-NB-GROUPES": n}
        if el.chute_variable:
            out[f"{n_}-CHUTE"] = float(el.chute(*z, q))
        return out

    def _borner(self, pc0):
        """La consigne reste dans [0, n_groupes·p_max] et varie à vitesse finie."""
        el = self.el
        pc0 = max(pc0, 0.0)
        if el.p_max is not None:
            pc0 = min(pc0, el.n_groupes * el.p_max)
        if el.vitesse_max is not None and self.pc0 is not None:
            pas = el.vitesse_max * self.dt / 60
            pc0 = min(max(pc0, self.pc0 - pas), self.pc0 + pas)
        return pc0

    def _repartir(self, pc0, z_amont, z_aval):
        """(nombre de groupes, débit total) pour une consigne de puissance."""
        el = self.el
        if isinstance(el, Pompe) and el.vitesse_fixe:  # tout ou rien : nombre entier de groupes à débit imposé
            q1 = el.q_groupe(z_amont, z_aval)
            p1 = el.p_de(q1, z_amont, z_aval, 1)
            n = min(round(pc0 / p1), el.n_groupes) if p1 > 0 else 0
            return n, n * q1
        options = self._options(lambda n: el.q_de(max(pc0, n * el.p_min), z_amont, z_aval, n), z_amont, z_aval)
        n, q, _ = min(options, key=lambda o: (abs(o[2] - pc0), o[1]))  # au plus près de la consigne, à débit minimal
        return n, q

    def _groupes_pour(self, q, z_amont, z_aval):
        """(nombre de groupes, débit total ≤ q) pour un débit imposé, ex. retenue trop basse ou consigne en débit."""
        el = self.el
        if isinstance(el, Pompe) and el.vitesse_fixe:
            q1 = el.q_groupe(z_amont, z_aval)
            n = min(math.floor(q / q1 + 1e-9), el.n_groupes) if q1 > 0 else 0
            return n, n * q1
        meilleur, *options = self._options(lambda n: q, z_amont, z_aval)
        for o in options:  # la plus forte puissance pour cette eau
            if o[2] > meilleur[2] + 1e-9:
                meilleur = o
        return meilleur[0], meilleur[1]

    def _options(self, q_voulu, z_amont, z_aval):
        """[(groupes, débit, puissance)] : l'arrêt, puis n = 1…n_groupes avec le débit q_voulu(n) ramené au maximum
        de n groupes à la chute du moment ; une option qui ferait tourner un groupe sous son minimum est écartée."""
        el, qm = self.el, self.el.qmax(z_amont, z_aval)
        options = [(0, 0.0, 0.0)]
        for n in range(1, el.n_groupes + 1):
            q = q_voulu(n) if qm is None else min(q_voulu(n), n * qm)
            p = el.p_de(q, z_amont, z_aval, n)
            if p >= n * el.p_min - 1e-9:
                options.append((n, q, p))
        return options
