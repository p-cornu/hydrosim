import numpy as np
import pandas as pd

from .controller.bief import BiefCtrl
from .controller.reservoir import ReservoirCtrl
from .controller.usine import UsineCtrl
from .element.usine import Pompe
from .vallee import Etat


def aligner(entrees: pd.DataFrame, period) -> pd.DataFrame:
    """Ramène les entrées au pas de la simulation : moyenne sur chaque pas, pondérée par la durée.

    Une entrée vaut sa dernière valeur jusqu'à la suivante (comme APP). Moyenner conserve les volumes
    quand les données sont plus fines que la simulation (ex. apports au pas 5 min, simulation à 30 min).
    """
    idx = period.index
    fin = idx[-1] + pd.Timedelta(seconds=period.resolution_s)
    t = entrees.index.union(idx).union([fin])
    v = entrees.reindex(t).ffill().iloc[:-1]
    if v.loc[idx[0]:].isna().any().any():
        manque = v.columns[v.loc[idx[0]:].isna().any()].tolist()
        raise ValueError(f"Entrées absentes sur une partie de la période (commencent trop tard ?) : {manque}")
    duree = np.diff(t.asi8) / 1e9
    pas = np.searchsorted(idx.asi8, t.asi8[:-1], side="right") - 1
    garde = pas >= 0
    ponderee = v[garde].mul(duree[garde], axis=0).groupby(pas[garde]).sum()
    return ponderee.div(pd.Series(duree[garde]).groupby(pas[garde]).sum().values, axis=0).set_axis(idx)


def consigne(e: pd.Series, u: str) -> dict:
    """Consigne de l'usine u : <u>-PC0-PROG, sinon <u>-PC0, sinon <u>-QGEN."""
    for col, cle in [(f"{u}-PC0-PROG", "pc0"), (f"{u}-PC0", "pc0"), (f"{u}-QGEN", "q")]:
        if col in e:
            return {cle: e[col]}
    raise KeyError(f"Pas de consigne pour {u}")


def verifier(vallee, entrees: pd.DataFrame, etat: Etat):
    """Refuse avant de simuler ce qui fausserait le résultat sans erreur : nom inconnu (faute de frappe),
    doublon, état initial incomplet, entrée non finie, manquante ou de signe impossible."""
    res, usines = vallee.reservoirs.keys(), vallee.usines
    def refuse(quoi, noms):
        if len(noms):
            raise ValueError(f"{quoi} : {sorted(noms)}")
    retenues = {el.reservoir for el in usines.values()} | {b.aval for b in vallee.biefs}
    retenues |= {el.cote_aval for el in usines.values() if isinstance(el.cote_aval, str)}
    retenues |= {el.destination for el in usines.values() if isinstance(el, Pompe)}
    refuse("Retenues inconnues (faute de frappe ?)", retenues - res)
    liens = [(b.source, b.aval) for b in vallee.biefs]
    refuse("Biefs en double (débit compté deux fois)", {l for l in liens if liens.count(l) > 1})
    refuse("Volume initial manquant (Etat.vol)", res - etat.vol.keys())
    refuse("Volume initial d'une retenue inconnue (Etat.vol)", etat.vol.keys() - res)
    if not isinstance(entrees.index, pd.DatetimeIndex) or not entrees.index.is_unique:
        raise ValueError("Entrées : l'index doit être fait de dates, sans doublon")
    connues = {f"{r}-{s}" for r in res for s in ("PAF", "QBAR", "QOUT", "COT-CONS")}
    connues |= {f"{u}-{s}" for u in usines for s in ("PC0-PROG", "PC0", "QGEN")} | {b.source for b in vallee.biefs}
    refuse("Colonnes d'entrée inconnues (faute de frappe ?)", set(entrees.columns) - connues)
    refuse("Apports manquants (mettre 0 si aucun)", {f"{r}-PAF" for r in res} - set(entrees.columns))
    refuse("Débits amont ni calculés ni fournis en entrée", {b.source for b in vallee.biefs} - vallee.calculees().keys() - set(entrees.columns))
    x = entrees.apply(pd.to_numeric)
    refuse("Valeurs infinies", list(x.columns[np.isinf(x).any()]))
    refuse("Valeurs manquantes (NaN) ; seule <r>-COT-CONS peut en avoir", [c for c in x if not c.endswith("-COT-CONS") and x[c].isna().any()])
    refuse("Débits imposés négatifs (créeraient de l'eau)", [c for c in x if c.endswith(("-QBAR", "-QOUT")) and (x[c] < 0).any()])


def run_time_series(vallee, period, entrees: pd.DataFrame, etat: Etat) -> tuple[pd.DataFrame, Etat]:
    """Simule la vallée sur la période ; renvoie les résultats et l'état final (pour reprendre).

    entrees : <res>-PAF, consignes (<usine>-PC0-PROG…), et si besoin <res>-QBAR, <res>-QOUT imposés,
              <res>-COT-CONS (cote maintenue par les vannes, variable dans le temps).
    """
    verifier(vallee, entrees, etat)
    dt = period.resolution_s
    res = {r: ReservoirCtrl(el, dt, etat.vol[r], etat.q.get(f"{r}-QOUT-AM", 0.0)) for r, el in vallee.reservoirs.items()}
    usi = {u: UsineCtrl(el, dt, etat.pc0.get(u)) for u, el in vallee.usines.items()}
    bie = [BiefCtrl(b, dt, etat.hist.get(f"{b.source}>{b.aval}"), etat.q.get(b.source, 0.0)) for b in vallee.biefs]
    pompes = [u for u, el in vallee.usines.items() if isinstance(el, Pompe)]
    ordre = vallee.ordre()
    lignes = []
    for t, e in aligner(entrees, period).iterrows():
        z = {r: rc.z for r, rc in res.items()}  # cotes en début de pas
        out, q_in, q_out = {}, {r: e.get(f"{r}-PAF", 0.0) for r in res}, {r: e.get(f"{r}-QOUT", 0.0) for r in res}
        for p in pompes:  # pompage : l'eau remonte de la retenue basse vers la haute
            el = vallee.usines[p]
            out |= usi[p].step(z[el.destination], z[el.reservoir], **consigne(e, p))
            dispo = res[el.reservoir].turbinable(q_in[el.reservoir], e.get(f"{el.reservoir}-QBAR", 0.0), q_out[el.reservoir])
            if out[f"{p}-QGEN"] > dispo:  # comme une turbine, la pompe ne prend pas l'eau sous vol_min
                out |= usi[p].step(z[el.destination], z[el.reservoir], q=dispo)
            q_out[el.reservoir] += out[f"{p}-QGEN"]
            q_in[el.destination] += out[f"{p}-QGEN"]
        for r in ordre:
            for bc in bie:
                if bc.el.aval == r:  # source calculée plus en amont, sinon lue dans les entrées
                    q_in[r] += bc.step(out.get(bc.el.source, e.get(bc.el.source, 0.0)))
            turb = [u for u, el in vallee.usines.items() if el.reservoir == r and u not in pompes]
            z_av = {u: z.get(vallee.usines[u].cote_aval, vallee.usines[u].cote_aval) for u in turb}
            for u in turb:
                out |= usi[u].step(z[r], z_av[u], **consigne(e, u))
            q_gen = sum(out[f"{u}-QGEN"] for u in turb)
            dispo = res[r].turbinable(q_in[r], e.get(f"{r}-QBAR", 0.0), q_out[r])
            if q_gen > dispo:  # retenue trop basse : débits réduits au prorata (un groupe peut alors s'arrêter)
                for u in turb:
                    out |= usi[u].step(z[r], z_av[u], q=out[f"{u}-QGEN"] * dispo / q_gen)
                q_gen = sum(out[f"{u}-QGEN"] for u in turb)
            out |= res[r].step(q_in[r], q_gen, e.get(f"{r}-QBAR", 0.0), q_out[r], e.get(f"{r}-COT-CONS"))
        lignes.append(out)

    fin = Etat({r: rc.V for r, rc in res.items()}, q={f"{r}-QOUT-AM": rc.q_am for r, rc in res.items()},
               hist={f"{bc.el.source}>{bc.el.aval}": bc.hist.copy() for bc in bie},
               pc0={u: uc.pc0 for u, uc in usi.items()})
    return pd.DataFrame(lignes, index=period.index), fin
