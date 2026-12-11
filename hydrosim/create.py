from .element.bief import Bief
from .element.reservoir import Reservoir
from .element.usine import Pompe, Usine


def _nouveau(dico, nom):
    """Refuse de remplacer sans le dire un ouvrage déjà créé sous ce nom."""
    if nom in dico:
        raise ValueError(f"{nom} existe déjà")


def create_reservoir(vallee, nom, vol, cote, **options):
    """options : vol_min, vol_max, z_dev + q_dev, deversoir, z_consigne, q_vannes_max, q_cote (voir Reservoir)."""
    _nouveau(vallee.reservoirs, nom)
    vallee.reservoirs[nom] = Reservoir(nom, vol, cote, **options)


def create_usine(vallee, nom, reservoir=None, **abaques):
    """abaques : pc0 + q (chute fixe) ou h + ce + cote_aval (chute variable), k_pertes optionnel."""
    _nouveau(vallee.usines, nom)
    vallee.usines[nom] = Usine(nom, reservoir or nom, **abaques)


def create_pompe(vallee, nom, reservoir, destination, **abaques):
    """reservoir : retenue basse où l'eau est prise ; destination : retenue haute où elle est remontée."""
    _nouveau(vallee.usines, nom)
    vallee.usines[nom] = Pompe(nom, reservoir, destination=destination, **abaques)


def create_bief(vallee, source, aval, tau_s=0.0, peclet=None, **options):
    """options : q_tau + tau_q, temps de trajet selon le débit (voir Bief)."""
    vallee.biefs.append(Bief(source, aval, tau_s, peclet, **options))
