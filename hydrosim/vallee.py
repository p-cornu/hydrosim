from dataclasses import dataclass, field

from .element.usine import Pompe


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
            if not prets:
                raise ValueError(f"Boucle dans la vallée : {set(amont) - set(ordre)}")
            ordre += sorted(prets)
        return ordre
