from dataclasses import dataclass, field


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
