import numpy as np

from .element.bief import Bief


def caler_bief(q_amont, q_aval, dt, taus, peclets=(None, 2, 5, 10, 20, 50, 100)):
    """Cherche le temps de trajet τ et l'étalement Pe qui reproduisent le mieux le débit aval mesuré.

    q_amont, q_aval : séries au pas dt (s), q_aval = contribution du bief seul (apports retirés).
    Renvoie (tau_s, peclet, rmse).
    """
    q_amont, q_aval = np.asarray(q_amont, float), np.asarray(q_aval, float)
    meilleur = (None, None, np.inf)
    for tau in taus:
        for pe in peclets:
            if pe is not None and tau == 0:
                continue
            w = Bief("", "", tau, pe).reponse(dt)
            sim = np.convolve(q_amont, w)[: len(q_amont)]
            n = len(w)  # on ignore le début, où l'historique manque
            rmse = np.sqrt(np.mean((sim[n:] - q_aval[n:]) ** 2))
            if rmse < meilleur[2]:
                meilleur = (tau, pe, rmse)
    return meilleur
