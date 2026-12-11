"""Construire une vallée : un create_* par ouvrage. Unités : m³, m³/s, m NGF, m, MW, s.

Tables (x → y) : abscisses strictement croissantes. Détail des paramètres : docstring de chaque élément (element/).
"""
from .element.bief import Bief
from .element.reservoir import Reservoir
from .element.usine import Pompe, Usine
from .physique import exiger


def _nouveau(dico, nom):
    """Refuse de remplacer sans le dire un ouvrage déjà créé sous ce nom."""
    exiger(nom not in dico, f"{nom} existe déjà")


def create_reservoir(vallee, nom, vol, cote, **options):
    """Retenue : vol → cote. Options : vol_min, vol_max, q_cote, deversoir ("seuil" | "vannes"),
    z_dev → q_dev, z_consigne, q_vannes_max."""
    _nouveau(vallee.reservoirs, nom)
    vallee.reservoirs[nom] = Reservoir(nom, vol, cote, **options)


def create_usine(vallee, nom, reservoir=None, **abaques):
    """Usine sur `reservoir` (défaut : même nom) : q → pc0 (chute fixe) ou h → ce [+ q_ce] avec cote_aval ou
    tarage_q → tarage_z (chute variable). Options : k_pertes, p_max, q_max, h_qmax → qmax_h, n_groupes, p_min, vitesse_max."""
    _nouveau(vallee.usines, nom)
    vallee.usines[nom] = Usine(nom, reservoir or nom, **abaques)


def create_pompe(vallee, nom, reservoir, destination, **abaques):
    """Pompe de `reservoir` (bas) vers `destination` (haut) ; comme create_usine, + h_pompe → q_pompe (vitesse fixe)."""
    _nouveau(vallee.usines, nom)
    vallee.usines[nom] = Pompe(nom, reservoir, destination=destination, **abaques)


def create_bief(vallee, source, aval, tau_s=0.0, peclet=None, **options):
    """Débit `source` (ex. "HAUT-QGEN") vers la retenue `aval` : temps de trajet tau_s, étalement peclet
    (None : retard pur). Option : q_tau → tau_q (temps de trajet selon le débit)."""
    vallee.biefs.append(Bief(source, aval, tau_s, peclet, **options))
