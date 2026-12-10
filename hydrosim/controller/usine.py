from .base import Controller


class UsineCtrl(Controller):
    """Suit une consigne de puissance PC0 (MW) ou de débit (m³/s) ; cotes prises en début de pas."""

    def __init__(self, element, dt, pc0_init=None):
        super().__init__(element, dt)
        self.pc0 = pc0_init  # puissance du pas précédent, pour la vitesse de variation

    def step(self, z_amont=None, z_aval=None, pc0=None, q=None):
        el, n = self.el, self.el.nom
        if q is None:  # la machine ne peut pas suivre une consigne hors de ses limites
            pc0 = max(pc0, 0.0) if el.p_max is None else min(max(pc0, 0.0), el.p_max)
            if el.vitesse_max is not None and self.pc0 is not None:  # elle monte et descend à vitesse finie
                pas = el.vitesse_max * self.dt / 60
                pc0 = min(max(pc0, self.pc0 - pas), self.pc0 + pas)
            q = el.q_de(pc0, z_amont, z_aval)
        else:
            q = max(q, 0.0)
        if el.q_max is not None and q > el.q_max:
            q = el.q_max
        pc0 = el.p_de(q, z_amont, z_aval)
        self.pc0 = pc0
        out = {f"{n}-PC0": pc0, f"{n}-QGEN": q}
        if el.chute_variable:
            out[f"{n}-CHUTE"] = float(el.chute(z_amont, z_aval, q))
        return out
