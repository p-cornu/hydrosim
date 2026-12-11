"""Après simulation : contraintes dépassées, résumé, calage d'un bief sur des mesures, tracé."""
import numpy as np
import pandas as pd

from .element.bief import Bief
from .run_time_series import aligner


def depassements(out: pd.DataFrame, bornes: dict, period) -> pd.DataFrame:
    """Écart aux contraintes déclarées ; 0 si respectée (la simulation ne bloque rien, elle signale).

    Clés de `bornes` (valeur constante, ou Series indexée par le temps pour une borne qui varie) :
      <var>-MIN / <var>-MAX     borne basse / haute (ex. BAS-COT-MAX, BAS-QOUT-AM-MIN = débit réservé)
      <var>-VAR-MAX             variation max en valeur absolue, par heure (ex. démodulation)
      <var>-END                 valeur cible en fin d'horizon (écart = cible − valeur finale si > 0)
      <var>-INTERDIT            zones interdites [(a, b), …] (1 si a < valeur < b)
      <var>-DUREE-MIN           durée min (s) entre deux changements de valeur (1 au changement trop tôt)
      EXCLUSION                 paires [(var1, var2), …] qui ne doivent pas être > 0 en même temps
    """
    dt = period.resolution_s
    series = {k: v for k, v in bornes.items() if isinstance(v, (int, float, pd.Series))}
    b = aligner(pd.DataFrame({k: v if isinstance(v, pd.Series) else pd.Series(v, period.index[:1])
                              for k, v in series.items()}), period) if series else pd.DataFrame(index=out.index)
    e = {}
    for cle, val in bornes.items():
        var, type_ = _decouper(cle)
        if cle == "EXCLUSION":
            for v1, v2 in val:
                e[f"EXCLUSION {v1} & {v2}"] = ((out[v1] > 0) & (out[v2] > 0)).astype(float)
        elif var not in out:
            continue
        elif type_ == "MIN":
            e[cle] = (b[cle] - out[var]).clip(lower=0)
        elif type_ == "MAX":
            e[cle] = (out[var] - b[cle]).clip(lower=0)
        elif type_ == "VAR-MAX":
            e[cle] = (out[var].diff().abs() * 3600 / dt - b[cle]).clip(lower=0).fillna(0)
        elif type_ == "END":
            e[cle] = pd.Series(0.0, out.index)
            e[cle].iloc[-1] = max(b[cle].iloc[-1] - out[var].iloc[-1], 0.0)
        elif type_ == "INTERDIT":
            e[cle] = sum(((out[var] > a) & (out[var] < z)).astype(float) for a, z in val)
        elif type_ == "DUREE-MIN":
            chgt = out[var].diff().fillna(0).ne(0)
            dernier = pd.Series(out.index.where(chgt), out.index).ffill().shift()
            e[cle] = (chgt & ((out.index - dernier).dt.total_seconds() < val)).astype(float)
    return pd.DataFrame(e, index=out.index)


def resume(ecarts: pd.DataFrame) -> pd.DataFrame:
    """Par contrainte : nombre de pas en dépassement et écart maximal."""
    return pd.DataFrame({"nb_pas": (ecarts > 0).sum(), "ecart_max": ecarts.max()})


def _decouper(cle: str):
    """Sépare une clé en (variable, type), ex. "BAS-COT-MAX" → ("BAS-COT", "MAX")."""
    for type_ in ("VAR-MAX", "DUREE-MIN", "INTERDIT", "MIN", "MAX", "END"):
        if cle.endswith("-" + type_):
            return cle.removesuffix("-" + type_), type_
    return cle, ""


def caler_bief(q_amont, q_aval, dt, taus, peclets=(None, 2, 5, 10, 20, 50, 100)):
    """Cherche le temps de trajet τ et l'étalement Pe qui reproduisent le mieux le débit aval mesuré.

    q_amont, q_aval : séries au pas dt (s), q_aval = contribution du bief seul (apports retirés).
    Renvoie (tau_s, peclet, rmse).
    """
    q_amont, q_aval = np.asarray(q_amont, float), np.asarray(q_aval, float)
    meilleur = (None, None, np.inf)
    for tau in taus:
        for pe in peclets:
            if pe is not None and tau == 0:
                continue
            w = Bief("", "", tau, pe).reponse(dt)
            sim = np.convolve(q_amont, w)[: len(q_amont)]
            n = len(w)  # on ignore le début, où l'historique manque
            rmse = np.sqrt(np.mean((sim[n:] - q_aval[n:]) ** 2))
            if rmse < meilleur[2]:
                meilleur = (tau, pe, rmse)
    return meilleur


def trace(df, *colonnes, titre=""):
    """Colonnes de df sur un seul graphique, en escalier (valeur constante sur chaque pas) ; toutes si aucune donnée."""
    import plotly.graph_objects as go

    fig = go.Figure([go.Scatter(x=df.index, y=df[c], name=c, line_shape="hv") for c in colonnes or df.columns])
    return fig.update_layout(title=titre, xaxis_title="temps")
