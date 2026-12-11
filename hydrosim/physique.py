"""Équations de la physique de l'eau utilisées par hydrosim, toutes réunies ici.

Unités : volumes en m³, débits en m³/s, temps en s, cotes et chutes en m, puissances en MW.
"""
import numpy as np


def bilan_volume(v, dt, q_entree, q_sortie):
    """Conservation de l'eau dans une retenue : V(t+dt) = V(t) + dt·(Q_entrée − Q_sortie).

    v : volume V(t) (m³) ; dt : pas de temps (s) ; q_entree, q_sortie : débits entrant et sortant (m³/s).
    Renvoie V(t+dt) (m³).
    """
    return v + dt * (q_entree - q_sortie)


def chute_nette(h_brute, k_pertes, q):
    """Hauteur de chute utile : Hn = Hb − k·Q².

    h_brute : chute brute Hb = Z_amont − Z_aval (m), Z cotes de l'eau en amont et en aval de l'usine (m NGF) ;
    k_pertes : coefficient k (s²/m⁵), k·Q² = pertes de charge par frottement dans les conduites (m) ;
    q : débit Q (m³/s). Renvoie Hn (m).
    """
    return h_brute - k_pertes * q**2


def interp2(x, y, xs, ys, table):
    """Interpolation bilinéaire : valeur en (x, y) de f tabulée par table[i, j] = f(xs[i], ys[j]).

    xs, ys : points croissants ; hors bornes, valeur du bord.
    """
    lignes = [np.interp(y, ys, ligne) for ligne in table]
    return np.interp(x, xs, lignes)


def puissance(ce, q):
    """Puissance d'une usine : P = CE·Q, avec CE = ρ·g·H·η / 10⁶.

    ce : coefficient énergétique CE (MW par m³/s) ; q : débit Q (m³/s). Renvoie P (MW).
    ρ = 1000 kg/m³ masse volumique de l'eau ; g = 9,81 m/s² ; H chute nette (m) ; η rendement (−) ;
    10⁶ convertit les W en MW. η dépend de la chute et du débit : CE est tabulé en H, ou en (H, Q).
    Ex. : H = 100 m, η = 0,92 → CE ≈ 0,90 ; 200 m³/s donnent ≈ 180 MW.
    """
    return ce * q


def retard_pur(tau, dt):
    """Transport sans déformation : Q_aval(t) = Q_amont(t − τ).

    tau : temps de trajet τ (s) ; dt : pas de temps (s).
    Renvoie les poids w_k (−) tels que Q_aval(t) = Σ w_k·Q_amont(t − k·dt) ; si τ tombe entre
    deux pas, le débit est réparti entre les deux (ex. τ = 45 min, dt = 30 min : w_1 = w_2 = 0,5).
    """
    k = tau / dt
    w = np.zeros(int(k) + 2)
    w[int(k)], w[int(k) + 1] = 1 - k % 1, k % 1
    return np.trim_zeros(w, "b")


def hayami(tau, peclet, dt):
    """Onde diffusante (Hayami, 1951) : ∂Q/∂t + c·∂Q/∂x = D·∂²Q/∂x².

    Q débit (m³/s) ; t temps (s) ; x distance le long du bief (m) ; c célérité de l'onde (m/s) ;
    D coefficient de diffusion (m²/s). Réponse à une impulsion à la distance L (m, longueur du bief) :
    h(t) = L/(2√(πD t³))·exp(−(L − c t)²/(4 D t)), en s⁻¹ (part du débit qui arrive par seconde).
    tau : temps de trajet moyen τ = L/c (s) ; peclet : Pe = c·L/D (−), plus il est grand, moins l'onde
    s'étale ; dt : pas de temps (s). Renvoie les poids w_k (somme = 1), comme `retard_pur` ; réponse coupée à 6τ.
    Réf. : S. Hayami, On the Propagation of Flood Waves, Bull. DPRI Kyoto Univ. 1 (1951) 1-16.
    """
    c, d = 1 / tau, 1 / (tau * peclet)  # avec L = 1
    t = np.arange(1, int(6 * tau / dt) + 2) * dt
    h = 1 / (2 * np.sqrt(np.pi * d * t**3)) * np.exp(-(1 - c * t) ** 2 / (4 * d * t))
    return np.concatenate([[0.0], h / h.sum()])
