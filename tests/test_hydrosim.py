import numpy as np
import pandas as pd
import pytest

from hydrosim import Etat, Period, caler_bief, depassements, resume, run_time_series
from hydrosim.element.bief import Bief
from hydrosim.element.usine import Usine
from hydrosim.exemples import vallee_fictive

IDX = pd.date_range("2026-01-01", periods=48, freq="30min")
ETAT = Etat({"HAUT": 150e6, "MILIEU": 2e6, "BAS": 1e6})


def entrees(**consignes):
    e = {"HAUT-PAF": 60.0, "MILIEU-PAF": 15.0, "BAS-PAF": 5.0, "HAUT-PC0-PROG": 80.0,
         "HAUT-POMP-PC0-PROG": 0.0, "MILIEU-PC0-PROG": 15.0, "BAS-PC0-PROG": 12.0}
    return pd.DataFrame(e | consignes, index=IDX)


def simu(e=None, etat=ETAT, dt=1800, pe=None, nb=None):
    return run_time_series(vallee_fictive(pe), Period(IDX[0], nb or int(86400 / dt), dt), entrees() if e is None else e, etat)


@pytest.mark.parametrize("tau, dt", [(1800, 1800), (1800, 300), (2700, 1800), (0, 300)])
def test_retard_pur(tau, dt):
    w = Bief("A-QGEN", "B", tau).reponse(dt)
    assert w.sum() == pytest.approx(1)
    assert (np.arange(len(w)) * dt) @ w == pytest.approx(tau)  # retard moyen = tau


@pytest.mark.parametrize("pe", [5, 20, 100])
def test_hayami(pe):
    w = Bief("A-QGEN", "B", 1800, pe).reponse(300)
    assert w.sum() == pytest.approx(1)
    assert (np.arange(len(w)) * 300) @ w == pytest.approx(1800, rel=0.05)  # retard moyen ≈ τ


@pytest.mark.parametrize("dt, pe", [(1800, None), (300, None), (300, 20)])
def test_bilan_de_masse(dt, pe):
    out, _ = simu(entrees(**{"HAUT-POMP-PC0-PROG": 50.0}), dt=dt, pe=pe)
    for r, v0 in ETAT.vol.items():
        flux = dt * (out[f"{r}-QIN"] - out[f"{r}-QTURB"] - out[f"{r}-QBAR"] - out[f"{r}-QOUT"]).sum()
        assert out[f"{r}-VOL"].iloc[-1] - v0 == pytest.approx(flux, abs=1)


def test_pompe():
    out, _ = simu(entrees(**{"HAUT-POMP-PC0-PROG": 50.0}))
    assert np.allclose(out["MILIEU-QOUT"], out["HAUT-POMP-QGEN"])  # eau prise dans MILIEU…
    assert out["HAUT-QIN"].iloc[0] == pytest.approx(60 + out["HAUT-POMP-QGEN"].iloc[0])  # … remontée dans HAUT


def test_chute_variable_et_pertes():
    v = vallee_fictive()
    u = v.usines["HAUT"]
    q = u.q_de(100.0, z_amont=425, z_aval=305)  # chute brute 120 m
    assert u.p_de(q, 425, 305) == pytest.approx(100.0)  # P = CE(H − k·Q²)·Q
    assert q > 100.0 / np.interp(120, u.h, u.ce)  # les pertes de charge demandent plus de débit
    out, _ = simu(entrees(**{"HAUT-PC0-PROG": 200.0}), etat=Etat(ETAT.vol | {"HAUT": 20e6}))
    assert out["HAUT-CHUTE"].is_monotonic_decreasing and out["HAUT-QGEN"].is_monotonic_increasing


def test_rendement_selon_debit():
    """CE(H, Q) : à chute égale, 1 m³/s produit moins à faible charge qu'à pleine charge."""
    u = Usine("U", "R", h=[90, 130], q_ce=[20, 160, 200], ce=[[0.70, 0.83, 0.80], [1.00, 1.20, 1.15]], cote_aval=300)
    assert u.p_de(20, 410, 300) / 20 == pytest.approx(0.85)    # H = 110 m, Q = 20 : CE = (0.70 + 1.00)/2
    assert u.p_de(160, 410, 300) / 160 == pytest.approx(1.015)
    assert u.p_de(u.q_de(150, 410, 300), 410, 300) == pytest.approx(150)


def test_niveau_aval_selon_debit():
    """Courbe de tarage : plus l'usine rejette, plus le niveau aval monte, plus la chute baisse."""
    u = Usine("U", "R", h=[50, 100], ce=[0.4, 0.8], tarage_q=[0, 200], tarage_z=[200, 202])
    assert u.chute(300, None, 0) == pytest.approx(100) and u.chute(300, None, 200) == pytest.approx(98)
    assert u.p_de(200, 300) == pytest.approx(np.interp(98, u.h, u.ce) * 200)


def test_vitesse_de_variation():
    v = vallee_fictive()
    v.usines["MILIEU"].vitesse_max = 0.5  # MW/min, soit 15 MW par pas de 30 min
    e = entrees(**{"MILIEU-PC0-PROG": np.where(IDX.hour >= 1, 40.0, 10.0)})
    out, fin = run_time_series(v, Period(IDX[0], 48), e, ETAT)
    assert out["MILIEU-PC0"].iloc[1:5].tolist() == [10.0, 25.0, 40.0, 40.0]
    assert fin.pc0["MILIEU"] == out["MILIEU-PC0"].iloc[-1]  # gardée pour reprendre


def test_volume_minimal():
    out, _ = simu(entrees(**{"BAS-PC0-PROG": 30.0, "BAS-PAF": 0.0, "MILIEU-PC0-PROG": 0.0}))
    assert out["BAS-VOL"].min() >= 0.2e6 - 1
    assert out["BAS-QGEN"].iloc[-1] < 200 and out["BAS-PC0"].iloc[-1] < 30  # consigne non tenue


def test_deversoir():
    out, _ = simu(etat=Etat(ETAT.vol | {"MILIEU": 3.5e6}))
    assert out["MILIEU-QBAR"].iloc[0] > 0


def test_reprise():
    """48 pas d'un coup = 24 pas + 24 pas repris depuis l'état sauvegardé."""
    d1, _ = simu(pe=20, dt=300)
    a, etat = simu(pe=20, dt=300, nb=144)
    b, _ = run_time_series(vallee_fictive(20), Period(IDX[0] + pd.Timedelta("12h"), 144, 300), entrees(), etat)
    pd.testing.assert_frame_equal(pd.concat([a, b]), d1)


def test_depassements():
    pc0 = np.where(IDX.hour < 2, 2.0, np.where(IDX.minute == 30, 40.0, 10.0))  # zone interdite + changements trop rapides
    e = entrees(**{"MILIEU-PC0-PROG": pc0, "HAUT-POMP-PC0-PROG": 50.0, "BAS-PC0-PROG": 2.0})
    per = Period(IDX[0], 48)
    out, _ = run_time_series(vallee_fictive(), per, e, ETAT)
    bornes = vallee_fictive().bornes | {"BAS-COT-MAX": 252.0, "MILIEU-QGEN-MIN": 0.0}
    d = depassements(out, bornes, per)
    assert (d["BAS-COT-MAX"] == (out["BAS-COT"] - 252).clip(lower=0)).all()
    assert (d["MILIEU-QGEN-MIN"] == 0).all()
    assert d["MILIEU-PC0-INTERDIT"].iloc[:4].eq(1).all() and d["MILIEU-PC0-INTERDIT"].iloc[4:].eq(0).all()
    assert d["MILIEU-PC0-DUREE-MIN"].sum() > 0
    both = (out["HAUT-QGEN"] > 0) & (out["HAUT-POMP-QGEN"] > 0)
    assert both.sum() > 0 and (d["EXCLUSION HAUT-QGEN & HAUT-POMP-QGEN"] == both).all()
    assert d["BAS-QOUT-AM-VAR-MAX"].max() > 0  # créneaux de ±150 m³/s en 30 min
    assert d["HAUT-COT-END"].iloc[:-1].eq(0).all()
    r = resume(d)
    assert r.loc["MILIEU-PC0-INTERDIT", "nb_pas"] == 4


def test_consigne_hors_abaque():
    out, _ = simu(entrees(**{"BAS-PC0-PROG": 50.0}))  # abaque BAS : 30 MW max
    assert out["BAS-PC0"].max() == 30.0


def test_limites_machine():
    """Consignes négatives ou trop fortes : la machine reste entre 0 et son maximum, chute fixe ou variable."""
    v = vallee_fictive()
    v.usines["HAUT"].q_max = 300.0
    e = entrees(**{"HAUT-PC0-PROG": 5000.0, "HAUT-POMP-PC0-PROG": -50.0, "MILIEU-PC0-PROG": -10.0})
    out, _ = run_time_series(v, Period(IDX[0], 4), e, ETAT)
    assert (out["HAUT-QGEN"] == 300).all() and (out["HAUT-PC0"] < 400).all()
    assert (out[["HAUT-POMP-QGEN", "MILIEU-QGEN", "MILIEU-PC0"]] == 0).all().all()


def test_retenue_jamais_negative():
    """Apport négatif, déversé ou prélèvement imposés : la retenue se vide mais ne passe jamais sous 0."""
    for e in [{"BAS-PAF": -200.0, "BAS-PC0-PROG": 0.0}, {"BAS-QBAR": 300.0, "BAS-PC0-PROG": 0.0}, {"BAS-QOUT": 300.0}]:
        out, _ = simu(entrees(**e))
        assert out["BAS-VOL"].min() >= -1e-6


def test_chute_nulle_ou_hors_table():
    u = Usine("U", "R", h=[90, 130], ce=[0.75, 1.05], cote_aval=300)
    assert u.p_de(100, 300, 300) == 0 and u.p_de(100, 290, 300) == 0 and u.q_de(50, 300, 300) == 0
    assert u.p_de(100, 345, 300) / 100 == pytest.approx(0.75 * 45 / 90)  # sous la table : CE ∝ H


def test_puissance_maximale_avec_pertes():
    """Avec pertes de charge, une consigne impossible donne la puissance maximale atteignable, pas 0."""
    u = Usine("U", "R", h=[90, 130], ce=[0.75, 1.05], cote_aval=300, k_pertes=1e-4)
    q = u.q_de(5000, 420, 300)
    p_max = max(u.p_de(x, 420, 300) for x in np.linspace(0, 1095, 2000))
    assert u.p_de(q, 420, 300) == pytest.approx(p_max, rel=1e-3)
    assert u.p_de(u.q_de(100, 420, 300), 420, 300) == pytest.approx(100)


def test_calage():
    rng = np.random.default_rng(0)
    q_amont = 100 + 50 * (rng.random(300) > 0.7)
    q_aval = np.convolve(q_amont, Bief("", "", 3600, 20).reponse(600))[:300]
    tau, pe, rmse = caler_bief(q_amont, q_aval, 600, taus=range(0, 7201, 600))
    assert (tau, pe) == (3600, 20) and rmse < 1e-9


def test_pompe_ne_vide_pas_la_retenue_basse():
    e = entrees(**{"HAUT-POMP-PC0-PROG": 200.0, "MILIEU-PAF": 0.0, "HAUT-PC0-PROG": 0.0})
    out, _ = simu(e)
    assert out["MILIEU-VOL"].min() >= -1 and out["HAUT-POMP-QGEN"].iloc[-1] < out["HAUT-POMP-QGEN"].iloc[0]


def test_deversoir_stable_a_grand_pas():
    v = vallee_fictive()
    v.reservoirs["MILIEU"].q_dev = np.array([0, 3000.0])  # gros déversoir, petite retenue, pas d'1 h
    out, _ = run_time_series(v, Period(IDX[0], 12, 3600), entrees(**{"MILIEU-PAF": 500.0}), Etat(ETAT.vol | {"MILIEU": 3.6e6}))
    assert out["MILIEU-COT"].min() >= 305 - 1e-6  # ne passe pas sous le seuil
    assert out["MILIEU-COT"].iloc[4:].std() < 1e-3  # niveau stable, sans oscillation
    q = out.iloc[-1]
    assert q["MILIEU-QBAR"] == pytest.approx(q["MILIEU-QIN"] - q["MILIEU-QTURB"], rel=1e-4)  # régime établi : sortie = entrée


def test_entrees_plus_fines_moyennees():
    """Apports au pas 5 min (180 m³/s 1 pas sur 6), simulation à 30 min : on voit la moyenne, 30 m³/s."""
    i5 = pd.date_range(IDX[0], periods=288, freq="5min")
    e = entrees().reindex(i5, method="ffill")
    e["HAUT-PAF"] = np.where(i5.minute % 30 == 0, 180.0, 0.0)
    out, _ = simu(e)
    assert out["HAUT-QIN"].mean() == pytest.approx(30.0)


def test_erreurs_explicites():
    with pytest.raises(ValueError, match="commencent trop tard"):
        run_time_series(vallee_fictive(), Period(IDX[0] - pd.Timedelta("1h"), 4), entrees(), ETAT)
    v = vallee_fictive()
    v.biefs.append(Bief("AMONT-QGEN", "HAUT", 1800))
    with pytest.raises(ValueError, match="AMONT-QGEN"):
        run_time_series(v, Period(IDX[0], 4), entrees(), ETAT)
    _, etat = simu(pe=20, dt=300, nb=24)
    with pytest.raises(ValueError, match="autre pas de temps"):
        run_time_series(vallee_fictive(20), Period(IDX[0] + pd.Timedelta("2h"), 4, 1800), entrees(), etat)
    with pytest.raises(ValueError, match="temps de trajet"):
        Bief("A-QGEN", "B", 0, 20)
    v = vallee_fictive()
    v.usines["HAUT"].cote_aval = "MILEU"
    with pytest.raises(ValueError, match="MILEU"):
        run_time_series(v, Period(IDX[0], 4), entrees(), ETAT)


def test_ordre():
    assert vallee_fictive().ordre() == ["HAUT", "MILIEU", "BAS"]
