"""Vallée FICTIVE à 3 barrages (chiffres inventés, ronds) pour les tests et la démo.

HAUT (grande retenue, chute variable, pompe depuis MILIEU) → MILIEU (déversoir) → BAS ; affluents sur chaque retenue.
"""
from .create import create_bief, create_pompe, create_reservoir, create_usine
from .vallee import Vallee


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
    v.bornes = {"HAUT-COT-MIN": 405.0, "HAUT-COT-MAX": 428.0, "HAUT-COT-END": 415.0,
                "MILIEU-COT-MIN": 302.0, "MILIEU-COT-MAX": 305.5, "BAS-COT-MIN": 251.0, "BAS-COT-MAX": 253.5,
                "BAS-QOUT-AM-MIN": 10.0, "BAS-QOUT-AM-VAR-MAX": 40.0,  # débit réservé, démodulation (m³/s/h)
                "MILIEU-PC0-INTERDIT": [(0.5, 5.0)], "MILIEU-PC0-DUREE-MIN": 3600,
                "EXCLUSION": [("HAUT-QGEN", "HAUT-POMP-QGEN")]}
    return v
