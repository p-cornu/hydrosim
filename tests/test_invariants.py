"""Lois physiques vérifiées sur des centaines de scénarios tirés au hasard, y compris extrêmes."""
import numpy as np
import pandas as pd
import pytest

from hydrosim import Etat, Period, run_time_series
from hydrosim.element.usine import Pompe
from hydrosim.exemples import vallee_fictive

COLS = ["HAUT-PAF", "MILIEU-PAF", "BAS-PAF", "HAUT-PC0-PROG", "HAUT-POMP-PC0-PROG", "MILIEU-PC0-PROG", "BAS-PC0-PROG"]


def scenario(graine):
    """Vallée, période, entrées et état initial au hasard : apports négatifs, consignes absurdes, retenues vides…"""
    rng = np.random.default_rng(graine)
    dt = rng.choice([300, 1800, 3600])
    v = vallee_fictive(peclet=rng.choice([None, 5, 50]))
    v.usines["HAUT"].k_pertes = rng.choice([0, 1e-4, 1e-3])
    v.usines["HAUT"].q_max = rng.choice([None, 150.0])
    v.usines["HAUT"].cote_aval = "MILIEU" if rng.random() < 0.5 else 420.0  # 420 m : chute parfois nulle ou négative
    v.usines["MILIEU"].vitesse_max = rng.choice([None, 0.5])
    if rng.random() < 0.5:  # groupes discrets, minimum technique
        v.usines["MILIEU"].n_groupes, v.usines["MILIEU"].p_min = 2, 8.0
    if rng.random() < 0.5:  # débit max selon la chute
        v.usines["HAUT"].h_qmax, v.usines["HAUT"].qmax_h = np.array([90.0, 130.0]), np.array([80.0, 200.0])
    if rng.random() < 0.5:  # pompe à vitesse fixe, tout ou rien
        pompe = v.usines["HAUT-POMP"]
        pompe.h_pompe, pompe.q_pompe, pompe.n_groupes = np.array([90.0, 130.0]), np.array([60.0, 30.0]), 2
    if rng.random() < 0.5:  # retenue longue : cote selon le débit traversant
        bas = v.reservoirs["BAS"]
        bas.cote, bas.q_cote = np.stack([bas.cote, bas.cote - 1.0], axis=1), np.array([0.0, 400.0])
    if rng.random() < 0.4:  # vannes : cote maintenue, débit des vannes limité
        mil = v.reservoirs["MILIEU"]
        mil.deversoir, mil.z_consigne, mil.q_vannes_max = "vannes", rng.choice([None, 304.5]), rng.choice([None, 100.0])
    if rng.random() < 0.5:  # célérité variable
        for b in v.biefs[1:]:
            b.q_tau, b.tau_q = np.array([0.0, 300.0]), np.array([5400.0, 1800.0])
    idx = pd.date_range("2026-01-01", periods=48, freq="30min")
    e = pd.DataFrame(rng.uniform(-300, 600, (48, len(COLS))), index=idx, columns=COLS)
    e[[c for c in COLS if "PAF" in c]] *= rng.uniform(0, 1)
    if rng.random() < 0.3:
        e["BAS-QBAR"], e["MILIEU-QOUT"] = rng.uniform(0, 400, 48), rng.uniform(0, 400, 48)
    etat = Etat({r: rng.uniform(0, 1) * res.vol_max for r, res in v.reservoirs.items()},
                q={"MILIEU-QGEN": rng.uniform(0, 200)})
    return v, Period(idx[0], int(86400 / dt), dt), e, etat


@pytest.mark.parametrize("graine", range(300))
def test_invariants(graine):
    """Lois physiques vérifiées à chaque pas d'un scénario tiré au hasard."""
    v, per, e, etat = scenario(graine)
    out, _ = run_time_series(v, per, e, etat)
    dt = per.resolution_s
    assert np.isfinite(out.select_dtypes("number").to_numpy()).all()  # ni valeur manquante ni infinie
    for r, res in v.reservoirs.items():
        vol = out[f"{r}-VOL"]
        assert (vol >= -1e-6).all() and (vol <= res.vol_max + 1e-6).all()  # 0 ≤ V ≤ Vmax
        dv = vol.diff().fillna(vol.iloc[0] - etat.vol[r])
        flux = dt * (out[f"{r}-QIN"] - out[f"{r}-QTURB"] - out[f"{r}-QBAR"] - out[f"{r}-QOUT"])
        assert np.allclose(dv, flux, atol=1e-3)  # bilan de masse à chaque pas
        assert (out[[f"{r}-QTURB", f"{r}-QBAR", f"{r}-QOUT"]] >= -1e-9).all().all()  # pas de débit sortant négatif
        turb = [u for u, el in v.usines.items() if el.reservoir == r and not isinstance(el, Pompe)]
        assert np.allclose(out[[f"{u}-QGEN" for u in turb]].sum(axis=1), out[f"{r}-QTURB"])  # le bief reçoit l'eau turbinée, pas plus
    for u, el in v.usines.items():
        p, q, n = out[f"{u}-PC0"], out[f"{u}-QGEN"], out[f"{u}-NB-GROUPES"]
        assert (p >= -1e-9).all() and (q >= -1e-9).all()  # puissance et débit positifs
        assert ((n >= 0) & (n <= el.n_groupes)).all() and (q[n == 0] == 0).all()
        if el.q_max is not None:
            assert (q <= el.n_groupes * el.q_max + 1e-9).all()
        if el.p_max is not None:
            assert (p <= el.n_groupes * el.p_max + 1e-9).all()
        assert (p[n > 0] >= n[n > 0] * el.p_min - 1e-6).all()  # aucun groupe sous son minimum technique
        if getattr(el, "h_pompe", None) is not None:  # vitesse fixe : chaque groupe pompe un débit de sa courbe
            q1 = q[n > 0] / n[n > 0]
            assert ((q1 >= el.q_pompe.min() - 1e-9) & (q1 <= el.q_pompe.max() + 1e-9)).all()
        if f"{u}-CHUTE" in out:
            assert (p[out[f"{u}-CHUTE"] <= 0] == 0).all()  # pas de chute, pas de puissance
