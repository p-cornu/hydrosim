from .element.bief import Bief
from .element.reservoir import Reservoir
from .element.usine import Pompe, Usine


def create_reservoir(vallee, nom, vol, cote, **options):
    """options : vol_min, vol_max, z_dev + q_dev, deversoir, z_consigne, q_vannes_max, q_cote (voir Reservoir)."""
    vallee.reservoirs[nom] = Reservoir(nom, vol, cote, **options)


def create_usine(vallee, nom, reservoir=None, **abaques):
    """abaques : pc0 + q (chute fixe) ou h + ce + cote_aval (chute variable), k_pertes optionnel."""
    vallee.usines[nom] = Usine(nom, reservoir or nom, **abaques)


def create_pompe(vallee, nom, reservoir, destination, **abaques):
    """reservoir : retenue basse où l'eau est prise ; destination : retenue haute où elle est remontée."""
    vallee.usines[nom] = Pompe(nom, reservoir, destination=destination, **abaques)


def create_bief(vallee, source, aval, tau_s=0.0, peclet=None, **options):
    """options : q_tau + tau_q, temps de trajet selon le débit (voir Bief)."""
    vallee.biefs.append(Bief(source, aval, tau_s, peclet, **options))
