# hydrosim

Simulateur générique de la physique d'une vallée hydraulique. Il ne contient aucune donnée :
la vallée est décrite à l'appel. Structure inspirée de pandaprosumer, allégée (dataclasses + numpy).

```
hydrosim/
  element/      reservoir.py usine.py bief.py   # ce que c'est (paramètres, @dataclass)
  controller/   reservoir.py usine.py bief.py   # ce que ça fait à chaque pas (état)
  physique.py          # TOUTES les équations de la physique de l'eau (bilan, Hayami, chute, puissance)
  vallee.py            # conteneur + ordre amont → aval
  period.py            # Period(start, nb_pas, resolution_s)
  etat.py              # Etat : volumes, historique des biefs, débits, puissances : pour reprendre une simulation
  create.py            # create_reservoir / create_usine / create_pompe / create_bief
  run_time_series.py   # boucle temporelle
  bilan.py             # dépassements des bornes déclarées (min / max)
  calage.py            # calage de τ et Pe d'un bief sur mesures
  plot.py              # tracé plotly (optionnel)
  exemples.py          # vallée fictive à 3 barrages
```

## Équations (code : `hydrosim/physique.py`)

| Élément | Équation |
|---|---|
| Réservoir | $`V(t+\Delta t) = V(t) + \Delta t\,(Q_{in} - Q_{turb} - Q_{bar} - Q_{out})`$ |
| Volume minimal | $`Q_{turb} = \min\left(Q_{gen},\ \frac{V - V_{min}}{\Delta t} + Q_{in} - Q_{bar} - Q_{out}\right)`$ : sous $`V_{min}`$ on ne turbine plus |
| Déversoir | `deversoir="seuil"` : $`Q_{bar} = f(Z)`$ tabulée, ex. $`Q = C\,\ell\,(Z - Z_{seuil})^{3/2}`$ ; `deversoir="vannes"` : $`Q_{bar}`$ donné en entrée et/ou $`Q_{bar} = \max\big(V_{fin} - V(Z_{consigne}),\,0\big)/\Delta t`$ (cote maintenue, constante ou `<RES>-COT-CONS`), borné par $`Q_{vannes,max}`$ ; au-dessus de $`V_{max}`$, l'eau en trop déborde vers l'aval |
| Retenue longue | $`Z = f(V, Q_{am})`$ : la cote au barrage dépend aussi du débit qui traverse (surface non plate) |
| Bief (Hayami) | $`\dfrac{\partial Q}{\partial t} + c\,\dfrac{\partial Q}{\partial x} = D\,\dfrac{\partial^2 Q}{\partial x^2}`$, réponse $`h(t) = \dfrac{L}{2\sqrt{\pi D t^3}}\,\exp\left(-\dfrac{(L - c\,t)^2}{4 D t}\right)`$ ; réglages $`\tau = L/c`$ (temps de trajet, éventuellement $`\tau(Q)`$ : l'onde va plus vite à fort débit), $`Pe = cL/D`$ (étalement) |
| Usine | $`P = CE \cdot Q`$, $`CE = \rho\,g\,H\,\eta / 10^6`$ tabulé selon la chute (ou la chute et le débit : rendement à charge partielle) ; ou courbe $`P \leftrightarrow Q`$ |
| Chute | $`H_n = Z_{amont} - Z_{aval} - k\,Q^2`$ ($`k\,Q^2`$ : pertes dans les conduites) ; $`Z_{aval}`$ fixe, retenue aval, ou rivière : $`Z_{aval} = f(Q)`$ (courbe de tarage) |
| Groupes | $`n`$ groupes identiques : $`P = CE(H_n(Q),\ Q/n) \cdot Q`$ ; chaque groupe entre $`P_{min}`$ et $`P_{max}`$, sinon arrêté ; $`n`$ choisi au plus près de la consigne, à débit minimal |
| Machine | $`0 \le P \le n\,P_{max}`$, $`0 \le Q \le n\,Q_{max}(H_b)`$, $`\lvert P(t) - P(t - \Delta t) \rvert \le v_{max}\,\Delta t`$ (optionnel) |
| Pompe | $`P = CE(H) \cdot Q`$, $`H = Z_{destination} - Z_{\text{départ}} + k\,Q^2`$ ; l'eau quitte la retenue basse et arrive dans la haute ; vitesse fixe : chaque groupe pompe $`Q(H)`$ de sa courbe, tout ou rien |

Calcul de l'amont vers l'aval ; chutes évaluées en début de pas, déversoir en fin de pas (stable même à grand pas).
Les entrées sont moyennées sur chaque pas (volumes conservés) ; une entrée manquante ou incohérente lève une erreur explicite.

Réf. : S. Hayami, *On the Propagation of Flood Waves*, Bull. Disaster Prevention Research Institute,
Kyoto University, 1 (1951) 1-16.

## Utilisation

```python
from hydrosim import Etat, Period, depassements, resume, run_time_series
from hydrosim.exemples import vallee_fictive

vallee, periode = vallee_fictive(peclet=20), Period("2026-01-01", 288, 300)
out, etat = run_time_series(vallee, periode, entrees, Etat({"HAUT": 150e6, "MILIEU": 2e6, "BAS": 1e6}))
ecarts = depassements(out, vallee.bornes, periode)  # contraintes déclarées
print(resume(ecarts))                               # nb de pas en dépassement, écart max
```

## Contraintes déclarées

La simulation n'impose que la physique (volume minimal, débordement, limites des courbes). Les contraintes d'exploitation
sont déclarées (constantes ou séries) et `depassements` signale leurs violations :

| Clé | Sens |
|---|---|
| `<var>-MIN`, `<var>-MAX` | bornes (cotes, volumes, débits, puissances ; `<res>-QOUT-AM-MIN` = débit réservé) |
| `<var>-VAR-MAX` | variation max par heure (démodulation) |
| `<var>-END` | cible de fin d'horizon |
| `<var>-INTERDIT` | zones interdites `[(a, b), …]` |
| `<var>-DUREE-MIN` | durée min entre deux changements (s) |
| `EXCLUSION` | paires de variables jamais > 0 ensemble (turbine / pompe) |

`entrees` : DataFrame indexé par le temps ; `<RES>-PAF` (apports), `<USINE>-PC0-PROG` ou `<USINE>-QGEN`
(consignes), et si besoin `<RES>-QBAR` (vannes), `<RES>-QOUT` imposés, `<RES>-COT-CONS` (cote maintenue par les vannes). Sorties : `<RES>-VOL`, `-COT`, `-QIN`,
`-QTURB`, `-QBAR`, `-QOUT-AM`, `-QOUT` ; `<USINE>-PC0`, `-QGEN`, `-NB-GROUPES`, `-CHUTE`. `etat` renvoyé permet de reprendre
exactement là où la simulation s'est arrêtée (même pas de temps).

Installation : `pip install -e ".[dev,demo]"` ; tests : `pytest` ; démo : `python exemples/demo.py`.

`tests/test_invariants.py` vérifie les lois physiques (volume ≥ 0, bilan de masse, débits et puissances
bornés, pas de puissance sans chute, aucun groupe sous son minimum…) sur 300 scénarios tirés au hasard,
y compris extrêmes, avec les options (groupes, pompe à vitesse fixe, retenue longue, vannes, τ(Q)) activées au hasard.
