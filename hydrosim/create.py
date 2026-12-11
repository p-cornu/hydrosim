"""Construire une vallée : un create_* par ouvrage. Référence de tous les paramètres (unité, défaut).

Les tables (abscisses, valeurs) sont des listes ou tableaux numpy, abscisses strictement croissantes
(vérifiées à la création, voir physique.table). Le controller de chaque ouvrage est créé par run_time_series.
"""
from .element.bief import Bief
from .element.reservoir import Reservoir
from .element.usine import Pompe, Usine


def _nouveau(dico, nom):
    """Refuse de remplacer sans le dire un ouvrage déjà créé sous ce nom."""
    if nom in dico:
        raise ValueError(f"{nom} existe déjà")


def create_reservoir(vallee, nom, vol, cote, **options):
    """Retenue `nom`.

    vol → cote        courbe cote-volume : volumes (m³) → cotes (m NGF), croissantes.
    Options :
      vol_min, vol_max  volume sous lequel on ne turbine plus, au-dessus duquel l'eau déborde (m³) ;
                        défaut : bornes de la table.
      q_cote            retenue longue : débits traversants (m³/s) ; cote devient cote[i, j] = Z(vol[i], q_cote[j]).
      deversoir         "seuil" (défaut) ou "vannes".
      z_dev → q_dev     seuil : cote (m NGF) → débit déversé (m³/s) ; sans table, pas de déversoir.
      z_consigne        vannes : cote maintenue (m NGF) ; variable dans le temps : entrée <nom>-COT-CONS.
      q_vannes_max      vannes : débit vannes grandes ouvertes (m³/s) ; défaut : illimité.
    Un débit déversé imposé se donne en entrée (<nom>-QBAR) ; au-dessus de vol_max l'eau déborde toujours.
    """
    _nouveau(vallee.reservoirs, nom)
    vallee.reservoirs[nom] = Reservoir(nom, vol, cote, **options)


def create_usine(vallee, nom, reservoir=None, **abaques):
    """Usine `nom`, qui turbine l'eau de la retenue `reservoir` (défaut : même nom).

    Une des deux descriptions :
      q → pc0           chute fixe : débit (m³/s) → puissance (MW), croissantes.
      h → ce            chute variable : chute nette (m) → CE (MW par m³/s), P = CE·Q ;
                        + q_ce : CE selon chute et débit, ce[i, j] = CE(h[i], q_ce[j]).
    Niveau aval (chute variable) :
      cote_aval         cote fixe (m NGF) ou nom de la retenue aval ;
      tarage_q → tarage_z   ou rivière : débit rejeté (m³/s) → cote aval (m NGF).
    Options :
      k_pertes          pertes de charge k (s²/m⁵), Hn = Hb − k·Q² ; défaut 0.
      p_max, q_max      puissance (MW) et débit (m³/s) max d'un groupe ; défaut : bornes de la courbe.
      h_qmax → qmax_h   débit max d'un groupe (m³/s) selon la chute brute (m).
      n_groupes, p_min  groupes identiques (défaut 1) et minimum technique d'un groupe (MW, défaut 0).
      vitesse_max       variation max de puissance de l'usine (MW/min) ; défaut : instantanée.
    Consigne en entrée : <nom>-PC0-PROG ou <nom>-PC0 (MW), sinon <nom>-QGEN (m³/s).
    """
    _nouveau(vallee.usines, nom)
    vallee.usines[nom] = Usine(nom, reservoir or nom, **abaques)


def create_pompe(vallee, nom, reservoir, destination, **abaques):
    """Pompe `nom` : prend l'eau dans `reservoir` (retenue basse), la remonte dans `destination` (retenue haute).

    Mêmes paramètres que create_usine ; la hauteur à franchir est Z_haut − Z_bas + k·Q².
      h_pompe → q_pompe   vitesse fixe : hauteur géométrique (m) → débit d'un groupe (m³/s) ;
                          tout ou rien par groupe, la consigne fixe le nombre de groupes.
    """
    _nouveau(vallee.usines, nom)
    vallee.usines[nom] = Pompe(nom, reservoir, destination=destination, **abaques)


def create_bief(vallee, source, aval, tau_s=0.0, peclet=None, **options):
    """Tronçon de rivière : le débit `source` (ex. "HAUT-QGEN", calculé ou donné en entrée) arrive dans la retenue `aval`.

    tau_s             temps de trajet moyen (s) ; défaut 0 (arrivée immédiate).
    peclet            étalement de l'onde Pe = cL/D (Hayami) ; None (défaut) : retard pur, sans déformation.
    Option :
      q_tau → tau_q   temps de trajet (s) selon le débit amont (m³/s) ; remplace tau_s.
    """
    vallee.biefs.append(Bief(source, aval, tau_s, peclet, **options))
