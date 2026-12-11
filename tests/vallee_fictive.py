"""Vallée FICTIVE à 3 barrages (chiffres inventés, ronds) pour les tests.

HAUT (grande retenue, chute variable, pompe depuis MILIEU) → MILIEU (déversoir) → BAS ; affluents sur chaque retenue.
"""
import pandas as pd

from hydrosim import Etat, Period, Vallee, create_bief, create_pompe, create_reservoir, create_usine, run_time_series

IDX = pd.date_range("2026-01-01", periods=48, freq="30min")
ETAT = Etat({"HAUT": 150e6, "MILIEU": 2e6, "BAS": 1e6})


def vallee_fictive(peclet=None) -> Vallee:
    """Vallée fictive HAUT → MILIEU → BAS ; peclet : étalement des biefs MILIEU → BAS (None = retard pur)."""
    v = Vallee()
    create_reservoir(v, "HAUT", vol=[0, 100e6, 200e6], cote=[400, 420, 430])
    create_reservoir(v, "MILIEU", vol=[0, 2e6, 4e6], cote=[300, 304, 306], z_dev=[305, 306], q_dev=[0, 300])
    create_reservoir(v, "BAS", vol=[0, 1e6, 2e6], cote=[250, 253, 254], vol_min=0.2e6)
    create_usine(v, "HAUT", h=[90, 110, 130], ce=[0.75, 0.90, 1.05], cote_aval="MILIEU", k_pertes=1e-4)
    create_pompe(v, "HAUT-POMP", "MILIEU", "HAUT", h=[90, 130], ce=[1.0, 1.4])
    create_usine(v, "MILIEU", pc0=[0, 10, 40], q=[0, 50, 200])
    create_usine(v, "BAS", pc0=[0, 8, 30], q=[0, 50, 200])
    create_bief(v, "HAUT-QGEN", "MILIEU", tau_s=0)
    create_bief(v, "MILIEU-QGEN", "BAS", tau_s=3600, peclet=peclet)
    create_bief(v, "MILIEU-QBAR", "BAS", tau_s=3600, peclet=peclet)
    return v


def entrees(**consignes):
    """Entrées de la vallée fictive (apports m³/s, consignes MW), modifiables par mot-clé."""
    e = {"HAUT-PAF": 60.0, "MILIEU-PAF": 15.0, "BAS-PAF": 5.0, "HAUT-PC0-PROG": 80.0,
         "HAUT-POMP-PC0-PROG": 0.0, "MILIEU-PC0-PROG": 15.0, "BAS-PC0-PROG": 12.0}
    return pd.DataFrame(e | consignes, index=IDX)


def simu(e=None, etat=ETAT, dt=1800, pe=None, nb=None, v=None, debut=IDX[0]):
    """Simule v (défaut : vallée fictive d'étalement pe) au pas dt (s) sur nb pas (défaut : 24 h)."""
    v = vallee_fictive(pe) if v is None else v
    return run_time_series(v, Period(debut, nb or int(86400 / dt), dt), entrees() if e is None else e, etat)
