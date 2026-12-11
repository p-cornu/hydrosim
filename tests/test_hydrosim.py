import numpy as np
import pandas as pd
import pytest

from hydrosim import Etat, Period, caler_bief, create_usine, depassements, resume, run_time_series
from hydrosim.controller.bief import BiefCtrl
from hydrosim.element.bief import Bief
from hydrosim.controller.usine import UsineCtrl
from hydrosim.element.reservoir import Reservoir
from hydrosim.element.usine import Pompe, Usine
from hydrosim.exemples import vallee_fictive

IDX = pd.date_range("2026-01-01", periods=48, freq="30min")
ETAT = Etat({"HAUT": 150e6, "MILIEU": 2e6, "BAS": 1e6})


def entrees(**consignes):
    """Entrées de la vallée fictive (apports m³/s, consignes MW), modifiables par mot-clé."""
    e = {"HAUT-PAF": 60.0, "MILIEU-PAF": 15.0, "BAS-PAF": 5.0, "HAUT-PC0-PROG": 80.0,
         "HAUT-POMP-PC0-PROG": 0.0, "MILIEU-PC0-PROG": 15.0, "BAS-PC0-PROG": 12.0}
    return pd.DataFrame(e | consignes, index=IDX)


def simu_v(v, e=None):
    """Simule la vallée v sur 24 h au pas de 30 min."""
    return run_time_series(v, Period(IDX[0], 48), entrees() if e is None else e, ETAT)


def simu(e=None, etat=ETAT, dt=1800, pe=None, nb=None):
    """Simule la vallée fictive (pas dt en s, étalement pe, nb pas)."""
    return run_time_series(vallee_fictive(pe), Period(IDX[0], nb or int(86400 / dt), dt), entrees() if e is None else e, etat)


@pytest.mark.parametrize("tau, dt", [(1800, 1800), (1800, 300), (2700, 1800), (0, 300)])
def test_retard_pur(tau, dt):
    """Poids du retard pur : somme 1, retard moyen = τ, même entre deux pas."""
    w = Bief("A-QGEN", "B", tau).reponse(dt)
    assert w.sum() == pytest.approx(1)
    assert (np.arange(len(w)) * dt) @ w == pytest.approx(tau)  # retard moyen = tau


@pytest.mark.parametrize("pe", [5, 20, 100])
def test_hayami(pe):
    """Poids de Hayami : somme 1, retard moyen ≈ τ."""
    w = Bief("A-QGEN", "B", 1800, pe).reponse(300)
    assert w.sum() == pytest.approx(1)
    assert (np.arange(len(w)) * 300) @ w == pytest.approx(1800, rel=0.05)  # retard moyen ≈ τ


@pytest.mark.parametrize("dt, pe", [(1800, None), (300, None), (300, 20)])
def test_bilan_de_masse(dt, pe):
    """Variation de volume = somme des débits entrants − sortants, pour chaque retenue."""
    out, _ = simu(entrees(**{"HAUT-POMP-PC0-PROG": 50.0}), dt=dt, pe=pe)
    for r, v0 in ETAT.vol.items():
        flux = dt * (out[f"{r}-QIN"] - out[f"{r}-QTURB"] - out[f"{r}-QBAR"] - out[f"{r}-QOUT"]).sum()
        assert out[f"{r}-VOL"].iloc[-1] - v0 == pytest.approx(flux, abs=1)


def test_pompe():
    """L'eau pompée quitte la retenue basse et arrive dans la haute."""
    out, _ = simu(entrees(**{"HAUT-POMP-PC0-PROG": 50.0}))
    assert np.allclose(out["MILIEU-QOUT"], out["HAUT-POMP-QGEN"])  # eau prise dans MILIEU…
    assert out["HAUT-QIN"].iloc[0] == pytest.approx(60 + out["HAUT-POMP-QGEN"].iloc[0])  # … remontée dans HAUT


def test_chute_variable_et_pertes():
    """Pertes de charge : plus de débit pour la même puissance ; la chute baisse quand la retenue se vide."""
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
    """La puissance monte au plus de v_max·dt par pas ; la dernière puissance est gardée pour reprendre."""
    v = vallee_fictive()
    v.usines["MILIEU"].vitesse_max = 0.5  # MW/min, soit 15 MW par pas de 30 min
    e = entrees(**{"MILIEU-PC0-PROG": np.where(IDX.hour >= 1, 40.0, 10.0)})
    out, fin = run_time_series(v, Period(IDX[0], 48), e, ETAT)
    assert out["MILIEU-PC0"].iloc[1:5].tolist() == [10.0, 25.0, 40.0, 40.0]
    assert fin.pc0["MILIEU"] == out["MILIEU-PC0"].iloc[-1]  # gardée pour reprendre


def test_volume_minimal():
    """Sous vol_min, on ne turbine plus : la consigne n'est pas tenue."""
    out, _ = simu(entrees(**{"BAS-PC0-PROG": 30.0, "BAS-PAF": 0.0, "MILIEU-PC0-PROG": 0.0}))
    assert out["BAS-VOL"].min() >= 0.2e6 - 1
    assert out["BAS-QGEN"].iloc[-1] < 200 and out["BAS-PC0"].iloc[-1] < 30  # consigne non tenue


def test_deversoir():
    """Retenue au-dessus du seuil : le déversoir débite."""
    out, _ = simu(etat=Etat(ETAT.vol | {"MILIEU": 3.5e6}))
    assert out["MILIEU-QBAR"].iloc[0] > 0


def test_reprise():
    """48 pas d'un coup = 24 pas + 24 pas repris depuis l'état sauvegardé."""
    d1, _ = simu(pe=20, dt=300)
    a, etat = simu(pe=20, dt=300, nb=144)
    b, _ = run_time_series(vallee_fictive(20), Period(IDX[0] + pd.Timedelta("12h"), 144, 300), entrees(), etat)
    pd.testing.assert_frame_equal(pd.concat([a, b]), d1)


def test_depassements():
    """Chaque type de contrainte déclarée est détecté et chiffré."""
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
    """Consigne au-delà de l'abaque : puissance maximale de l'abaque."""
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
    """Pas de chute, pas de puissance ; sous la table, CE proportionnel à H."""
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
    """Le calage retrouve τ et Pe d'un débit aval construit avec ces valeurs."""
    rng = np.random.default_rng(0)
    q_amont = 100 + 50 * (rng.random(300) > 0.7)
    q_aval = np.convolve(q_amont, Bief("", "", 3600, 20).reponse(600))[:300]
    tau, pe, rmse = caler_bief(q_amont, q_aval, 600, taus=range(0, 7201, 600))
    assert (tau, pe) == (3600, 20) and rmse < 1e-9


def test_pompe_ne_vide_pas_la_retenue_basse():
    """La pompe ne prend pas plus que l'eau disponible dans la retenue basse."""
    e = entrees(**{"HAUT-POMP-PC0-PROG": 200.0, "MILIEU-PAF": 0.0, "HAUT-PC0-PROG": 0.0})
    out, _ = simu(e)
    assert out["MILIEU-VOL"].min() >= -1 and out["HAUT-POMP-QGEN"].iloc[-1] < out["HAUT-POMP-QGEN"].iloc[0]


def test_deversoir_stable_a_grand_pas():
    """Déversoir implicite : pas d'oscillation au pas d'1 h, sortie = entrée en régime établi."""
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
    """Entrées manquantes, source inconnue, autre pas de temps, nom de retenue faux : erreur claire."""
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
    """Ordre de calcul amont → aval."""
    assert vallee_fictive().ordre() == ["HAUT", "MILIEU", "BAS"]


# --- Groupes discrets, pompe à vitesse fixe, débit max selon la chute, retenue longue, vannes, célérité variable ---

def groupes():
    """Usine de 3 groupes de 10 à 40 MW (minimum technique 10 MW)."""
    return UsineCtrl(Usine("U", "R", pc0=[0, 10, 40], q=[0, 40, 200], n_groupes=3, p_min=10.0), 1800)


def test_groupes_discrets():
    """Chaque groupe : 10 à 40 MW ; la consigne est approchée au débit le plus faible, jamais sous le minimum technique."""
    u = groupes()
    assert u.step(pc0=5.0)["U-NB-GROUPES"] == 0                 # 5 MW : aussi loin de 0 que de 10, arrêt (moins d'eau)
    assert u.step(pc0=7.0)["U-PC0"] == pytest.approx(10.0)      # zone interdite : groupe au minimum technique
    o = u.step(pc0=60.0)
    assert o["U-NB-GROUPES"] == 3 and o["U-PC0"] == pytest.approx(60)  # 3 × 20 MW : 280 m³/s, contre 293 avec 2 × 30 MW
    assert u.step(pc0=150.0)["U-PC0"] == pytest.approx(120)     # 3 × 40 MW au plus


def test_groupes_debit_impose():
    """Débit imposé : nombre de groupes qui produit le plus, aucun sous son minimum."""
    u = groupes()
    assert u.step(q=30.0)["U-QGEN"] == 0  # 30 m³/s : un groupe ne ferait que 7,5 MW, sous son minimum
    o = u.step(q=100.0)
    assert o["U-NB-GROUPES"] == 2 and o["U-PC0"] == pytest.approx(23.75)  # 2 × 50 m³/s rendent plus que 1 × 100


def test_pompe_vitesse_fixe():
    """Tout ou rien : un groupe pompe le débit de sa courbe Q(H), on ne choisit que le nombre de groupes."""
    p = UsineCtrl(Pompe("P", "BAS", destination="HAUT", h=[90, 130], ce=[1.0, 1.4], h_pompe=[90, 130],
                        q_pompe=[40, 20], n_groupes=2), 1800)
    o = p.step(420, 310, pc0=50.0)  # H = 110 m : 30 m³/s et 36 MW par groupe
    assert o["P-QGEN"] == pytest.approx(30) and o["P-PC0"] == pytest.approx(36)
    assert p.step(420, 310, pc0=60.0)["P-QGEN"] == pytest.approx(60)
    assert p.step(420, 310, q=45.0)["P-QGEN"] == pytest.approx(30)  # eau limitée : un seul groupe
    assert p.step(400, 310, pc0=50.0)["P-QGEN"] == pytest.approx(40)  # H = 90 m : 40 m³/s et 40 MW par groupe


def test_debit_max_selon_chute():
    """À faible chute, le débit max d'un groupe baisse."""
    u = Usine("U", "R", h=[90, 130], ce=[0.75, 1.05], cote_aval=300, q_max=200, h_qmax=[90, 130], qmax_h=[100, 200])
    o = UsineCtrl(u, 1800).step(400, 300, pc0=500.0)  # chute 100 m : 125 m³/s au plus
    assert o["U-QGEN"] == pytest.approx(125)


def test_retenue_longue():
    """Retenue au fil de l'eau : à volume égal, la cote au barrage dépend du débit qui traverse."""
    r = Reservoir("R", vol=[0, 1e6, 2e6], cote=[[250, 249], [253, 252], [254, 253.5]], q_cote=[0, 400])
    assert r.cote_de(1e6, 0) == 253 and r.cote_de(1e6, 200) == pytest.approx(252.5)
    v = vallee_fictive()
    v.reservoirs["BAS"] = Reservoir("BAS", r.vol, r.cote, vol_min=0.2e6, q_cote=r.q_cote)
    out, fin = simu_v(v)
    attendu = [r.cote_de(vol, q) for vol, q in zip(out["BAS-VOL"], out["BAS-QOUT-AM"])]
    assert np.allclose(out["BAS-COT"], attendu) and fin.q["BAS-QOUT-AM"] == out["BAS-QOUT-AM"].iloc[-1]


def test_vannes():
    """Vannes pilotées : débit donné en entrée, ou ouverture qui maintient une cote (constante ou variable)."""
    v = vallee_fictive()
    v.reservoirs["MILIEU"].deversoir = "vannes"
    out, _ = simu_v(v, entrees(**{"MILIEU-QBAR": 20.0}))
    assert (out["MILIEU-QBAR"] == 20).all()  # la loi du seuil (z_dev) n'est plus utilisée
    v.reservoirs["MILIEU"].z_consigne = 304.5
    crue = entrees(**{"MILIEU-PAF": 400.0})
    out, _ = simu_v(v, crue)
    assert out["MILIEU-COT"].max() == pytest.approx(304.5) and out["MILIEU-QBAR"].iloc[-1] > 200
    cons = np.where(IDX.hour < 12, 304.5, 304.0)
    out, _ = simu_v(v, crue.assign(**{"MILIEU-COT-CONS": cons}))
    assert out["MILIEU-COT"].iloc[-1] == pytest.approx(304.0)  # consigne abaissée à midi
    v.reservoirs["MILIEU"].q_vannes_max = 50.0
    out, _ = simu_v(v, crue)
    sous_vmax = out["MILIEU-VOL"] < v.reservoirs["MILIEU"].vol_max - 1
    assert (out.loc[sous_vmax, "MILIEU-QBAR"] <= 50 + 1e-9).all() and out["MILIEU-COT"].max() > 304.5  # vannes trop petites : ça monte
    assert out["MILIEU-COT"].max() == pytest.approx(306)  # … jusqu'au débordement (vol_max)
    with pytest.raises(ValueError, match="vannes"):
        Reservoir("R", [0, 1], [0, 1], deversoir="vanne")


def test_celerite_variable():
    """L'onde va plus vite à fort débit ; toute l'eau entrée finit par sortir."""
    b = BiefCtrl(Bief("A-QGEN", "B", q_tau=[0, 100], tau_q=[3600, 1800]), 1800)
    sortie = [b.step(q) for q in [100, 0, 0, 0]]
    assert sortie == [0, 100, 0, 0]  # 100 m³/s : 30 min
    b = BiefCtrl(Bief("A-QGEN", "B", q_tau=[0, 100], tau_q=[3600, 1800]), 1800)
    assert [b.step(q) for q in [1e-9, 0, 0, 0]][2] == pytest.approx(1e-9)  # débit faible : 1 h
    rng = np.random.default_rng(0)
    for pe in (None, 10):
        b = BiefCtrl(Bief("A-QGEN", "B", peclet=pe, q_tau=[0, 300], tau_q=[7200, 1800]), 300)
        q = np.concatenate([rng.uniform(0, 300, 200), np.zeros(200)])
        assert sum(b.step(x) for x in q) == pytest.approx(q.sum())


def test_create_options():
    """Les options passent par les fonctions create_*."""
    from hydrosim import Vallee, create_bief, create_reservoir
    v = Vallee()
    create_reservoir(v, "R", [0, 1e6], [100, 110], deversoir="vannes", z_consigne=105.0, q_cote=None)
    create_bief(v, "A-QGEN", "R", peclet=10, q_tau=[0, 100], tau_q=[3600, 1800])
    assert v.reservoirs["R"].z_consigne == 105 and v.biefs[0].tau(100) == 1800



# Tables de chaque élément : (constructeur, arguments valides, abscisses, valeurs, monte, positif).
U = dict(nom="U", reservoir="R", h=[90, 110, 130], ce=[0.75, 0.9, 1.05], cote_aval=300)
TABLES = [
    (Reservoir, dict(nom="R", vol=[0, 1e6, 2e6], cote=[300, 305, 310]), "vol", "cote", True, False),
    (Reservoir, dict(nom="R", vol=[0, 1e6, 2e6], cote=[[300, 299, 298], [305, 304, 303], [310, 309, 308]], q_cote=[0, 200, 400]),
     "q_cote", None, False, False),
    (Reservoir, dict(nom="R", vol=[0, 1e6, 2e6], cote=[300, 305, 310], z_dev=[308, 309, 310], q_dev=[0, 50, 150]),
     "z_dev", "q_dev", False, True),
    (Usine, dict(nom="U", reservoir="R", q=[0, 50, 200], pc0=[0, 10, 40]), "q", "pc0", True, True),
    (Usine, U, "h", "ce", False, True),
    (Usine, dict(U, ce=[[0.7, 0.8, 0.8], [0.8, 0.9, 0.9], [1.0, 1.1, 1.1]], q_ce=[20, 100, 200]), "q_ce", None, False, False),
    (Usine, dict(U, cote_aval=None, tarage_q=[0, 100, 200], tarage_z=[300, 301, 302]), "tarage_q", "tarage_z", False, False),
    (Usine, dict(U, h_qmax=[90, 110, 130], qmax_h=[100, 150, 200]), "h_qmax", "qmax_h", False, True),
    (Pompe, dict(U, destination="H", h_pompe=[90, 110, 130], q_pompe=[60, 50, 40]), "h_pompe", "q_pompe", False, True),
    (Bief, dict(source="A-QGEN", aval="B", q_tau=[0, 100, 300], tau_q=[3600, 2700, 1800]), "q_tau", "tau_q", False, True),
]


def _defauts(kw, x, y, monte, positif):
    """Toutes les façons de casser la table (x, y) : mal rangée, doublon, longueur, NaN, incomplète, sens, signe."""
    xs = np.asarray(kw[x], float)
    yield dict(kw, **{x: xs[::-1]})                       # abscisses à l'envers
    yield dict(kw, **{x: xs[[1, 0, 2]]})                  # abscisses mal rangées
    yield dict(kw, **{x: xs[[0, 0, 2]]})                  # doublon
    yield dict(kw, **{x: xs[:2]})                         # longueur différente
    yield dict(kw, **{x: np.r_[xs[:2], np.nan]})          # NaN
    if y is None:
        return
    ys = np.asarray(kw[y], float)
    yield dict(kw, **{y: None})                           # table incomplète
    yield dict(kw, **{y: np.r_[ys[:2], np.nan]})          # NaN dans les valeurs
    if monte:
        yield dict(kw, **{y: ys[::-1]})                   # valeurs qui descendent
        yield dict(kw, **{y: ys[[0, 0, 2]]})              # palier
    if positif:
        yield dict(kw, **{y: -ys - 1})                    # valeurs négatives


CAS = [(c, kw, d) for c, kw, x, y, m, p in TABLES for d in _defauts(kw, x, y, m, p)]


@pytest.mark.parametrize("cls, kw", [(c, kw) for c, kw, *_ in TABLES])
def test_tables_valides(cls, kw):
    """Chaque table de référence est acceptée (sinon les tests de défauts ne prouveraient rien)."""
    cls(**kw)


@pytest.mark.parametrize("cls, kw, casse", CAS)
def test_tables_refusees(cls, kw, casse):
    """Chaque défaut de chaque table lève une erreur à la création au lieu d'un résultat faux."""
    with pytest.raises(ValueError):
        cls(**casse)


R = dict(nom="R", vol=[0, 1e6, 2e6], cote=[300, 305, 310])


@pytest.mark.parametrize("cls, kw", [
    (Reservoir, dict(R, vol_min=3e5, vol_max=2e5)),       # vol_min > vol_max
    (Reservoir, dict(R, vol_min=-1)),                     # vol_min hors table
    (Reservoir, dict(R, vol_max=3e6)),                    # vol_max hors table
    (Reservoir, dict(R, q_vannes_max=-1, deversoir="vannes")),
    (Reservoir, dict(R, cote=[[300], [305], [310]])),     # cote 2D sans q_cote
    (Usine, dict(U, n_groupes=0)), (Usine, dict(U, n_groupes=1.5)), (Usine, dict(U, k_pertes=-1e-4)),
    (Usine, dict(U, p_min=-1)), (Usine, dict(U, p_max=0)), (Usine, dict(U, q_max=-5)),
    (Usine, dict(U, vitesse_max=0)), (Usine, dict(U, p_max=10, p_min=20)),
    (Usine, dict(nom="U", reservoir="R", q=[0, 50], pc0=[0, 10], p_min=20)),  # p_min > puissance max de la courbe
    (Usine, dict(U, ce=[[0.7, 0.8], [0.8, 0.9], [1.0, 1.1]], q_ce=[20, 100, 200])),  # forme 2D ≠ (len h, len q_ce)
    (Pompe, dict(U)),                                     # pompe sans destination
    (Bief, dict(source="A", aval="B", tau_s=-1)), (Bief, dict(source="A", aval="B", tau_s=3600, peclet=0)),
])
def test_bornes_refusees(cls, kw):
    """Bornes incohérentes ou physiquement impossibles refusées."""
    with pytest.raises(ValueError):
        cls(**kw)

def test_vol_init_hors_table():
    """Un volume initial hors de la table est refusé."""
    from hydrosim.controller.reservoir import ReservoirCtrl
    with pytest.raises(ValueError):
        ReservoirCtrl(Reservoir("R", [0, 1e6], [300, 310]), 3600, 2e6)


@pytest.mark.parametrize("n", [2, 2.0, np.int64(2)])
def test_n_groupes_lu_dans_un_fichier(n):
    """n_groupes venant d'un XML ou de numpy (2.0, np.int64) est accepté et converti en int."""
    assert Usine(**U, n_groupes=n).n_groupes == 2 and type(Usine(**U, n_groupes=n).n_groupes) is int


def _avec(f):
    """Vallée fictive modifiée par f."""
    v = vallee_fictive()
    f(v)
    return v


def _bief_double(v):
    v.biefs.append(v.biefs[0])


def _aval_faux(v):
    v.biefs[0].aval = "MILEU"


E0 = entrees()
ENTREES_FAUSSES = {
    "colonne mal écrite": E0.rename(columns={"HAUT-PAF": "HAUT-PAFF"}),
    "apport absent": E0.drop(columns="BAS-PAF"),
    "NaN": E0.assign(**{"HAUT-PAF": np.r_[60.0, np.nan, [60.0] * 46]}),
    "inf": E0.assign(**{"HAUT-PAF": np.r_[60.0, np.inf, [60.0] * 46]}),
    "QBAR négatif": E0.assign(**{"BAS-QBAR": -30.0}),
    "QOUT négatif": E0.assign(**{"BAS-QOUT": -30.0}),
    "index dupliqué": pd.concat([E0, E0.iloc[[2]]]),
    "index non daté": E0.reset_index(drop=True),
}


@pytest.mark.parametrize("cas", ENTREES_FAUSSES)
def test_entrees_refusees(cas):
    """Entrée mal écrite, manquante, non finie ou débit imposé négatif : erreur au lieu d'un résultat faux."""
    with pytest.raises(ValueError):
        simu(ENTREES_FAUSSES[cas])


@pytest.mark.parametrize("v, etat", [
    (_avec(_aval_faux), ETAT),                                                       # l'eau disparaîtrait
    (_avec(lambda v: setattr(v.usines["BAS"], "reservoir", "BASS")), ETAT),          # usine jamais simulée
    (_avec(_bief_double), ETAT),                                                     # débit compté deux fois
    (vallee_fictive(), Etat({"HAUT": 150e6, "MILIEU": 2e6})),                        # volume initial manquant
    (vallee_fictive(), Etat(ETAT.vol | {"BASS": 1e6})),                              # retenue inconnue
])
def test_topologie_et_etat_refuses(v, etat):
    """Nom de retenue inconnu, bief en double ou état initial incomplet : erreur avant de simuler."""
    with pytest.raises(ValueError):
        run_time_series(v, Period(IDX[0], 4), entrees(), etat)


@pytest.mark.parametrize("nb, dt", [(0, 1800), (2.5, 1800), (4, 0), (4, -1800)])
def test_period_refusee(nb, dt):
    """Au moins un pas, pas de temps > 0."""
    with pytest.raises(ValueError):
        Period(IDX[0], nb, dt)


def test_create_ne_remplace_pas():
    """create_* refuse un nom déjà utilisé au lieu d'écraser l'ouvrage."""
    with pytest.raises(ValueError):
        create_usine(vallee_fictive(), "BAS", pc0=[0, 10], q=[0, 50])


def test_cote_aval_nan():
    """Une cote aval NaN est refusée à la création."""
    with pytest.raises(ValueError):
        Usine(**U | {"cote_aval": float("nan")})
