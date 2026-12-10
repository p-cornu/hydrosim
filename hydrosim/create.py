from .element.bief import Bief
from .element.reservoir import Reservoir
from .element.usine import Pompe, Usine


def create_reservoir(vallee, nom, vol, cote, vol_min=None, vol_max=None, z_dev=None, q_dev=None):
    vallee.reservoirs[nom] = Reservoir(nom, vol, cote, vol_min, vol_max, z_dev, q_dev)


def create_usine(vallee, nom, reservoir=None, **abaques):
    """abaques : pc0 + q (chute fixe) ou h + ce + cote_aval (chute variable), k_pertes optionnel."""
    vallee.usines[nom] = Usine(nom, reservoir or nom, **abaques)


def create_pompe(vallee, nom, reservoir, destination, **abaques):
    """reservoir : retenue basse où l'eau est prise ; destination : retenue haute où elle est remontée."""
    vallee.usines[nom] = Pompe(nom, reservoir, destination=destination, **abaques)


def create_bief(vallee, source, aval, tau_s=0.0, peclet=None):
    vallee.biefs.append(Bief(source, aval, tau_s, peclet))
