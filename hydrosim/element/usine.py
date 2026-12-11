from dataclasses import dataclass

import numpy as np

from ..physique import chute_nette, exiger, interp2, puissance, table


@dataclass
class Usine:
    """Usine qui turbine l'eau de la retenue `reservoir`.

    Chute fixe     : courbe puissance ↔ débit (pc0, q), mesurée à hauteur de chute constante.
    Chute variable : P = CE·Q, CE tabulé selon la chute (h, ce) ou selon la chute et le débit
                     (h, q_ce, ce[i, j] = CE(h[i], q_ce[j])) ; voir physique.py.
    Niveau aval    : cote fixe (cote_aval = 253.0), retenue aval (cote_aval = "BAS"),
                     ou rivière dont le niveau monte avec le débit rejeté (courbe tarage_q → tarage_z).
    p_max, q_max   : puissance et débit maximaux d'un groupe (chute fixe : bornes de la courbe par défaut).
    h_qmax → qmax_h : débit max d'un groupe selon la chute brute (la turbine avale moins à faible chute).
    n_groupes, p_min : groupes identiques qui se partagent le débit ; abaques, p_max, q_max et p_min sont
                     ceux d'UN groupe ; sous p_min (minimum technique), un groupe est arrêté.
                     P(Q, n) = CE(Hn(Q), Q/n)·Q : le rendement dépend de la charge de chaque groupe.
    vitesse_max    : variation max de puissance de l'usine (MW par minute) ; None = instantanée.
    """
    nom: str
    reservoir: str
    pc0: np.ndarray | None = None       # MW, croissant
    q: np.ndarray | None = None         # m³/s
    h: np.ndarray | None = None         # m, croissant
    ce: np.ndarray | None = None        # MW/(m³/s), 1D (selon h) ou 2D (selon h et q_ce)
    q_ce: np.ndarray | None = None      # m³/s, croissant
    cote_aval: float | str | None = None
    tarage_q: np.ndarray | None = None  # m³/s, croissant
    tarage_z: np.ndarray | None = None  # m NGF
    k_pertes: float = 0.0               # s²/m⁵, pertes d'énergie dans les conduites
    p_max: float | None = None          # MW
    q_max: float | None = None          # m³/s
    vitesse_max: float | None = None    # MW/min
    n_groupes: int = 1
    p_min: float = 0.0                  # MW, par groupe
    h_qmax: np.ndarray | None = None    # m, croissant
    qmax_h: np.ndarray | None = None    # m³/s, par groupe

    def __post_init__(self):
        """Vérifie les tables (voir physique.table) et les bornes ; en chute fixe, p_max et q_max bornés par la courbe."""
        n = self.nom
        self.q, self.pc0 = table(f"{n} P(Q)", self.q, self.pc0, monte=True, positif=True)
        self.h, self.ce = table(f"{n} CE(h)", self.h, self.ce, positif=True)
        if self.ce is not None and self.ce.ndim == 2:
            self.q_ce, _ = table(f"{n} CE(q_ce)", self.q_ce, self.ce.T)
        self.tarage_q, self.tarage_z = table(f"{n} tarage", self.tarage_q, self.tarage_z)
        self.h_qmax, self.qmax_h = table(f"{n} qmax(h)", self.h_qmax, self.qmax_h, positif=True)
        za = self.cote_aval
        exiger(za is None or isinstance(za, str) or np.isfinite(za), f"{n} : cote_aval doit être un nombre fini ou le nom d'une retenue")
        exiger(self.ce is not None or self.pc0 is not None, f"{n} : il faut une courbe P/Q ou une courbe CE")
        exiger(not self.chute_variable or type(self) is not Usine or za is not None or self.tarage_q is not None,
               f"{n} : chute variable sans niveau aval (cote_aval ou tarage)")
        exiger(self.n_groupes >= 1 and int(self.n_groupes) == self.n_groupes, f"{n} : n_groupes entier ≥ 1")
        exiger(self.k_pertes >= 0 and self.p_min >= 0, f"{n} : k_pertes ≥ 0 et p_min ≥ 0")
        exiger(all(x is None or x > 0 for x in (self.p_max, self.q_max, self.vitesse_max)), f"{n} : p_max, q_max, vitesse_max > 0")
        self.n_groupes = int(self.n_groupes)  # 2.0 ou np.int64(2) lus dans un fichier → 2
        if not self.chute_variable:
            self.p_max = self.pc0[-1] if self.p_max is None else min(self.p_max, self.pc0[-1])
            self.q_max = self.q[-1] if self.q_max is None else min(self.q_max, self.q[-1])
        exiger(self.p_max is None or self.p_min <= self.p_max, f"{n} : p_min > p_max")

    @property
    def chute_variable(self) -> bool:
        """Vrai si la puissance se calcule par P = CE·Q (table CE donnée)."""
        return self.ce is not None

    def chute(self, z_amont, z_aval, q):
        """Chute nette : Z_amont − Z_aval − k·Q² ; Z_aval lu sur la courbe de tarage si elle existe."""
        if self.tarage_q is not None:
            z_aval = np.interp(q, self.tarage_q, self.tarage_z)
        return chute_nette(z_amont - z_aval, self.k_pertes, q)

    def _ce(self, hn, q):
        """CE lu dans la table ; hors de la table, CE ∝ H (CE = ρ·g·H·η, η gardé) ; nul si la chute est nulle."""
        h = min(max(hn, self.h[0]), self.h[-1])
        ce = interp2(h, q, self.h, self.q_ce, self.ce) if self.ce.ndim == 2 else np.interp(h, self.h, self.ce)
        return max(ce * hn / h, 0.0)

    def qmax(self, z_amont=None, z_aval=None):
        """Débit max d'un groupe : q_max, réduit selon la chute brute si (h_qmax, qmax_h) est donné ; None = pas de limite."""
        if self.h_qmax is None:
            return self.q_max
        q = float(np.interp(self.chute(z_amont, z_aval, 0.0), self.h_qmax, self.qmax_h))
        return q if self.q_max is None else min(q, self.q_max)

    def q_de(self, p, z_amont=None, z_aval=None, n=1):
        """Débit total qui donne la puissance p avec n groupes ; si p est inatteignable, débit de la puissance maximale.

        Avec pertes de charge, P(Q) = CE(H − k·Q²)·Q passe par un maximum : on le cherche sur une grille,
        puis on résout P(Q) = p par dichotomie sur la partie croissante.
        """
        if n <= 0 or p <= 0:
            return 0.0
        if not self.chute_variable:
            return n * float(np.interp(p / n, self.pc0, self.q))
        h0 = self.chute(z_amont, z_aval, 0.0)
        ce0 = self._ce(h0, 0.0)
        if ce0 <= 0:
            return 0.0  # pas de chute : la machine ne produit rien
        qm, q0 = self.qmax(z_amont, z_aval), self._q_chute_nulle(h0)
        q_lim = n * qm if qm is not None else (q0 if q0 is not None else 4 * p / ce0)
        grille = np.linspace(0, q_lim, 201)
        q_pmax = grille[np.argmax([self.p_de(q, z_amont, z_aval, n) for q in grille])]
        if self.p_de(q_pmax, z_amont, z_aval, n) <= p:
            return float(q_pmax)
        bas, haut = 0.0, q_pmax
        for _ in range(50):
            q = (bas + haut) / 2
            bas, haut = (q, haut) if self.p_de(q, z_amont, z_aval, n) < p else (bas, q)
        return float((bas + haut) / 2)

    def _q_chute_nulle(self, h0):
        """Débit où les pertes de charge annulent la chute (Hn = h0 − k·Q² = 0) ; None sans pertes."""
        return float(np.sqrt(h0 / self.k_pertes)) if self.k_pertes > 0 else None

    def p_de(self, q, z_amont=None, z_aval=None, n=1):
        """Puissance de n groupes qui se partagent le débit total q (chacun turbine q/n)."""
        if n <= 0 or q <= 0:
            return 0.0
        if not self.chute_variable:
            return n * float(np.interp(q / n, self.q, self.pc0))
        return float(puissance(self._ce(self.chute(z_amont, z_aval, q), q / n), q))


@dataclass
class Pompe(Usine):
    """Pompe : prend l'eau dans `reservoir` (retenue basse) et la remonte dans `destination` (retenue haute).

    P = CE·Q avec la hauteur à franchir H = Z_destination − Z_reservoir + k·Q² (les pertes s'ajoutent).
    Vitesse fixe (h_pompe → q_pompe donnés) : un groupe en marche pompe le débit imposé par sa courbe
    Q(H) à la hauteur géométrique H ; on ne règle que le nombre de groupes (tout ou rien par groupe).
    """
    destination: str = None
    h_pompe: np.ndarray | None = None  # m, hauteur géométrique, croissante
    q_pompe: np.ndarray | None = None  # m³/s, débit d'un groupe (décroît quand H monte)

    def __post_init__(self):
        """Comme Usine, plus la destination et la courbe Q(H) d'une pompe à vitesse fixe."""
        super().__post_init__()
        exiger(self.destination is not None, f"{self.nom} : pompe sans retenue de destination")
        self.h_pompe, self.q_pompe = table(f"{self.nom} Q(H) pompe", self.h_pompe, self.q_pompe, positif=True)

    @property
    def vitesse_fixe(self) -> bool:
        """Vrai si la pompe suit sa courbe Q(H) : tout ou rien par groupe."""
        return self.h_pompe is not None

    def q_groupe(self, z_amont, z_aval):
        """Débit d'un groupe à vitesse fixe, lu sur sa courbe Q(H)."""
        return max(float(np.interp(z_amont - z_aval, self.h_pompe, self.q_pompe)), 0.0)

    def _q_chute_nulle(self, h0):
        """Pompe : les pertes s'ajoutent à la hauteur à franchir, elles ne l'annulent jamais."""
        return None

    def chute(self, z_amont, z_aval, q):
        """Hauteur à franchir H = Z_haut − Z_bas + k·Q² (m) ; z_amont : cote haute, z_aval : cote basse (m NGF)."""
        return z_amont - z_aval + self.k_pertes * q**2
