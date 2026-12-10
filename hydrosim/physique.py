"""Équations de la physique de l'eau utilisées par hydrosim, toutes réunies ici.

Unités : volumes en m³, débits en m³/s, temps en s, cotes et chutes en m, puissances en MW.
"""
import numpy as np


def bilan_volume(v, dt, q_entree, q_sortie):
    """Conservation de l'eau dans une retenue : V(t+dt) = V(t) + dt·(Q_entrée − Q_sortie)."""
    return v + dt * (q_entree - q_sortie)


def chute_nette(h_brute, k_pertes, q):
    """Hauteur de chute utile : Hn = Hb − k·Q², avec Hb = Z_amont − Z_aval.

    k·Q² représente les pertes d'énergie par frottement dans les conduites (pertes de charge).
    """
    return h_brute - k_pertes * q**2


def interp2(x, y, xs, ys, table):
    """Interpolation bilinéaire dans un tableau table[i, j] = f(xs[i], ys[j]) (bornes : valeurs du bord)."""
    lignes = [np.interp(y, ys, ligne) for ligne in table]
    return np.interp(x, xs, lignes)


def puissance(ce, q):
    """P = CE·Q, avec CE = ρ·g·H·η / 10⁶ le coefficient énergétique en MW par m³/s.

    η dépend de la chute et du débit (meilleur vers la pleine charge) : CE est donc tabulé en H, ou en (H, Q).
    Ex. : H = 100 m, η = 0,92 → CE ≈ 0,90 ; 200 m³/s donnent ≈ 180 MW.
    """
    return ce * q


def retard_pur(tau, dt):
    """Transport sans déformation : Q_aval(t) = Q_amont(t − τ).

    Renvoie les poids w_k tels que Q_aval(t) = Σ w_k·Q_amont(t − k·dt) ; si τ tombe entre
    deux pas de temps, le débit est réparti entre les deux.
    """
    k = tau / dt
    w = np.zeros(int(k) + 2)
    w[int(k)], w[int(k) + 1] = 1 - k % 1, k % 1
    return np.trim_zeros(w, "b")


def hayami(tau, peclet, dt):
    """Onde diffusante (Hayami, 1951) : ∂Q/∂t + c·∂Q/∂x = D·∂²Q/∂x².

    L'onde avance à la vitesse c et s'étale avec la diffusion D. Sa réponse à une impulsion,
    à la distance L, vaut h(t) = L/(2√(πD t³))·exp(−(L − c t)²/(4 D t)).
    Réglages : τ = L/c, temps de trajet moyen (s) ; Pe = c·L/D, plus il est grand, moins l'onde s'étale.
    Renvoie les poids w_k (somme = 1), comme `retard_pur`. Réponse coupée à 6τ.
    Réf. : S. Hayami, On the Propagation of Flood Waves, Bull. DPRI Kyoto Univ. 1 (1951) 1-16.
    """
    c, d = 1 / tau, 1 / (tau * peclet)  # avec L = 1
    t = np.arange(1, int(6 * tau / dt) + 2) * dt
    h = 1 / (2 * np.sqrt(np.pi * d * t**3)) * np.exp(-(1 - c * t) ** 2 / (4 * d * t))
    return np.concatenate([[0.0], h / h.sum()])
