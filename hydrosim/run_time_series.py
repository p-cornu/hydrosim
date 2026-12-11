"""Boucle temporelle. À chaque pas : les pompes, puis chaque retenue de l'amont vers l'aval
(arrivées des biefs, turbines, bilan de volume). Les équations sont dans physique.py, l'état dans les controllers."""
import numpy as np
import pandas as pd

from .controller.bief import BiefCtrl
from .controller.reservoir import ReservoirCtrl
from .controller.usine import UsineCtrl
from .element.usine import Pompe
from .physique import exiger
from .vallee import Etat, verifier


def run_time_series(vallee, period, entrees: pd.DataFrame, etat: Etat) -> tuple[pd.DataFrame, Etat]:
    """Simule la vallée sur la période ; renvoie (résultats par pas, état final pour reprendre). Entrées : voir verifier."""
    verifier(vallee, entrees, etat)
    sim = Simulation(vallee, period.resolution_s, etat)
    lignes = [sim.pas(e) for _, e in aligner(entrees, period).iterrows()]
    return pd.DataFrame(lignes, index=period.index), sim.etat()


class Simulation:
    """Un controller par élément de la vallée, et l'avancée d'un pas de temps."""

    def __init__(self, vallee, dt, etat):
        """Crée les controllers à partir de l'état de départ."""
        self.v = vallee
        self.res = {r: ReservoirCtrl(el, dt, etat.vol[r], etat.q.get(f"{r}-QOUT-AM", 0.0)) for r, el in vallee.reservoirs.items()}
        self.usi = {u: UsineCtrl(el, dt, etat.pc0.get(u)) for u, el in vallee.usines.items()}
        self.bie = [BiefCtrl(b, dt, etat.hist.get(f"{b.source}>{b.aval}"), etat.q.get(b.source, 0.0)) for b in vallee.biefs]
        self.arrivees = {r: [bc for bc in self.bie if bc.el.aval == r] for r in self.res}  # biefs qui arrivent dans r
        self.pompes = [u for u, el in vallee.usines.items() if isinstance(el, Pompe)]
        self.turbines = {r: [u for u, el in vallee.usines.items() if el.reservoir == r and u not in self.pompes] for r in self.res}
        self.ordre = vallee.ordre()  # retenues de l'amont vers l'aval

    def pas(self, e):
        """Un pas ; e : entrées du pas. Renvoie les résultats nommés <OUVRAGE>-<GRANDEUR>."""
        self.z = {r: rc.z for r, rc in self.res.items()}               # cotes en début de pas
        self.q_in = {r: e.get(f"{r}-PAF", 0.0) for r in self.res}      # apports, + biefs et pompes
        self.q_out = {r: e.get(f"{r}-QOUT", 0.0) for r in self.res}    # prélèvements imposés, + pompages
        self.q_bar = {r: e.get(f"{r}-QBAR", 0.0) for r in self.res}    # débits au barrage imposés (hors usine)
        out = {}
        for p in self.pompes:
            out |= self._pomper(p, e)
        for r in self.ordre:
            for bc in self.arrivees[r]:  # débit amont calculé plus haut dans la vallée, sinon donné en entrée
                self.q_in[r] += bc.step(out.get(bc.el.source, e.get(bc.el.source, 0.0)))
            out |= self._turbiner(r, e)
            q_gen = sum(out[f"{u}-QGEN"] for u in self.turbines[r])
            out |= self.res[r].step(self.q_in[r], q_gen, self.q_bar[r], self.q_out[r], e.get(f"{r}-COT-CONS"))
        return out

    def _dispo(self, r):
        """Débit que la retenue r peut encore lâcher ce pas sans descendre sous vol_min (m³/s)."""
        return self.res[r].turbinable(self.q_in[r], self.q_bar[r], self.q_out[r])

    def _pomper(self, p, e):
        """La pompe suit sa consigne, sans prendre l'eau sous vol_min en bas ; l'eau passe de bas en haut."""
        el, uc = self.v.usines[p], self.usi[p]
        haut, bas = el.destination, el.reservoir
        out = uc.step(self.z[haut], self.z[bas], **consigne(e, p))
        if out[f"{p}-QGEN"] > (dispo := self._dispo(bas)):
            out = uc.step(self.z[haut], self.z[bas], q=dispo)
        self.q_out[bas] += out[f"{p}-QGEN"]
        self.q_in[haut] += out[f"{p}-QGEN"]
        return out

    def _turbiner(self, r, e):
        """Les turbines de r suivent leur consigne ; retenue trop basse : débits réduits au prorata."""
        z_aval = {u: self.z.get(self.v.usines[u].cote_aval, self.v.usines[u].cote_aval) for u in self.turbines[r]}
        out = {}
        for u in self.turbines[r]:
            out |= self.usi[u].step(self.z[r], z_aval[u], **consigne(e, u))
        q_gen = sum(out[f"{u}-QGEN"] for u in self.turbines[r])
        if q_gen > (dispo := self._dispo(r)):  # un groupe peut alors s'arrêter (sous son minimum)
            for u in self.turbines[r]:
                out |= self.usi[u].step(self.z[r], z_aval[u], q=out[f"{u}-QGEN"] * dispo / q_gen)
        return out

    def etat(self):
        """État en fin de simulation, pour reprendre (voir Etat)."""
        return Etat({r: rc.V for r, rc in self.res.items()}, q={f"{r}-QOUT-AM": rc.q_am for r, rc in self.res.items()},
                    hist={f"{bc.el.source}>{bc.el.aval}": bc.hist.copy() for bc in self.bie},
                    pc0={u: uc.pc0 for u, uc in self.usi.items()})


def consigne(e: pd.Series, u: str) -> dict:
    """Consigne de l'usine u : <u>-PC0-PROG, sinon <u>-PC0, sinon <u>-QGEN."""
    for col, cle in [(f"{u}-PC0-PROG", "pc0"), (f"{u}-PC0", "pc0"), (f"{u}-QGEN", "q")]:
        if col in e:
            return {cle: e[col]}
    raise KeyError(f"Pas de consigne pour {u}")


def aligner(entrees: pd.DataFrame, period) -> pd.DataFrame:
    """Valeur moyenne de chaque entrée sur chaque pas de la simulation.

    Une entrée vaut sa dernière valeur jusqu'à la suivante. Si elle change au milieu d'un pas,
    on fait la moyenne pondérée par la durée : les volumes sont conservés (ex. apports 5 min, simulation 30 min).
    """
    debuts = period.index
    fin = debuts[-1] + pd.Timedelta(seconds=period.resolution_s)
    t = entrees.index.union(debuts).union([fin])        # tous les instants où une entrée change ou un pas commence
    valeur = entrees.reindex(t).ffill().iloc[:-1]        # valeur sur chaque morceau [t_i, t_i+1[
    duree = pd.Series(np.diff(t.asi8) / 1e9, index=valeur.index)                     # durée de chaque morceau (s)
    pas = pd.Series(debuts, index=debuts).reindex(valeur.index, method="ffill")       # pas qui contient le morceau
    garde = pas.notna()                                  # morceaux avant le début : ignorés
    valeur, duree, pas = valeur[garde], duree[garde], pas[garde]
    manque = valeur.columns[valeur.isna().any()].tolist()
    exiger(not manque, f"Entrées absentes sur une partie de la période (commencent trop tard ?) : {manque}")
    return valeur.mul(duree, axis=0).groupby(pas).sum().div(duree.groupby(pas).sum(), axis=0).rename_axis(None)
