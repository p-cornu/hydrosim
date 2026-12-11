"""Conteneurs : Vallee (les ouvrages), Period (l'horizon de simulation), Etat (l'état entre deux simulations)."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .element.usine import Pompe
from .physique import exiger


@dataclass
class Vallee:
    """Conteneur : réservoirs, usines et biefs ; calcul dans l'ordre amont → aval."""
    reservoirs: dict = field(default_factory=dict)  # nom -> Reservoir
    usines: dict = field(default_factory=dict)      # nom -> Usine ou Pompe
    biefs: list = field(default_factory=list)       # [Bief]
    bornes: dict = field(default_factory=dict)      # contraintes déclarées, voir bilan.depassements

    def calculees(self) -> dict:
        """Variables calculées par la simulation -> réservoir qui les produit (les autres sont des entrées)."""
        turb = {f"{u}-QGEN": us.reservoir for u, us in self.usines.items() if not isinstance(us, Pompe)}
        return turb | {f"{r}-QBAR": r for r in self.reservoirs}

    def ordre(self) -> list:
        """Tri topologique des réservoirs (un bief HAUT-QGEN → MILIEU impose HAUT avant MILIEU)."""
        prod = self.calculees()
        amont = {r: {prod[b.source] for b in self.biefs if b.aval == r and b.source in prod} for r in self.reservoirs}
        ordre = []
        while len(ordre) < len(amont):
            prets = [r for r, a in amont.items() if r not in ordre and a <= set(ordre)]
            exiger(prets, f"Boucle dans la vallée : {set(amont) - set(ordre)}")
            ordre += sorted(prets)
        return ordre


@dataclass
class Period:
    """Horizon de simulation : début, nombre de pas, pas de temps en secondes."""
    start: pd.Timestamp
    nb_pas: int
    resolution_s: float = 1800

    def __post_init__(self):
        """Convertit start en pd.Timestamp ; refuse un nombre de pas < 1 ou un pas de temps ≤ 0."""
        self.start = pd.Timestamp(self.start)
        exiger(int(self.nb_pas) == self.nb_pas >= 1 and self.resolution_s > 0,
               f"Period : il faut nb_pas entier ≥ 1 et resolution_s > 0 (reçu {self.nb_pas}, {self.resolution_s})")
        self.nb_pas = int(self.nb_pas)

    @property
    def index(self) -> pd.DatetimeIndex:
        """Instants de début des nb_pas pas de temps."""
        return pd.date_range(self.start, periods=self.nb_pas, freq=pd.Timedelta(seconds=self.resolution_s))


@dataclass
class Etat:
    """État de la vallée entre deux simulations (pour enchaîner simu et optim).

    vol  : volume par réservoir (m³).
    q    : débit passé supposé constant par variable amont d'un bief (m³/s), si pas d'historique ;
           aussi <res>-QOUT-AM, débit traversant du dernier pas (cote d'une retenue longue).
    hist : historique exact par bief "source>aval", le plus récent d'abord (même pas de temps).
    pc0  : puissance du dernier pas par usine (MW), utile si une vitesse de variation est déclarée.
    """
    vol: dict
    q: dict = field(default_factory=dict)
    hist: dict = field(default_factory=dict)
    pc0: dict = field(default_factory=dict)


def verifier(vallee, entrees: pd.DataFrame, etat: Etat):
    """Refuse avant de simuler ce qui fausserait le résultat sans erreur (appelé par run_time_series).

    entrees attendues : <r>-PAF pour chaque retenue ; une consigne par usine (<u>-PC0-PROG, <u>-PC0 ou <u>-QGEN) ;
    si besoin <r>-QBAR, <r>-QOUT (débits imposés ≥ 0), <r>-COT-CONS, et les débits amont de biefs non calculés.
    """
    res, usines = vallee.reservoirs.keys(), vallee.usines
    refuse = lambda quoi, noms: exiger(not len(noms), f"{quoi} : {sorted(noms)}")
    retenues = {el.reservoir for el in usines.values()} | {b.aval for b in vallee.biefs}
    retenues |= {el.cote_aval for el in usines.values() if isinstance(el.cote_aval, str)}
    retenues |= {el.destination for el in usines.values() if isinstance(el, Pompe)}
    refuse("Retenues inconnues (faute de frappe ?)", retenues - res)
    liens = [(b.source, b.aval) for b in vallee.biefs]
    refuse("Biefs en double (débit compté deux fois)", {l for l in liens if liens.count(l) > 1})
    refuse("Volume initial manquant (Etat.vol)", res - etat.vol.keys())
    refuse("Volume initial d'une retenue inconnue (Etat.vol)", etat.vol.keys() - res)
    exiger(isinstance(entrees.index, pd.DatetimeIndex) and entrees.index.is_unique, "Entrées : l'index doit être fait de dates, sans doublon")
    connues = {f"{r}-{s}" for r in res for s in ("PAF", "QBAR", "QOUT", "COT-CONS")}
    connues |= {f"{u}-{s}" for u in usines for s in ("PC0-PROG", "PC0", "QGEN")} | {b.source for b in vallee.biefs}
    refuse("Colonnes d'entrée inconnues (faute de frappe ?)", set(entrees.columns) - connues)
    refuse("Apports manquants (mettre 0 si aucun)", {f"{r}-PAF" for r in res} - set(entrees.columns))
    refuse("Débits amont ni calculés ni fournis en entrée", {b.source for b in vallee.biefs} - vallee.calculees().keys() - set(entrees.columns))
    x = entrees.apply(pd.to_numeric)
    refuse("Valeurs infinies", list(x.columns[np.isinf(x).any()]))
    refuse("Valeurs manquantes (NaN) ; seule <r>-COT-CONS peut en avoir", [c for c in x if not c.endswith("-COT-CONS") and x[c].isna().any()])
    refuse("Débits imposés négatifs (créeraient de l'eau)", [c for c in x if c.endswith(("-QBAR", "-QOUT")) and (x[c] < 0).any()])
