"""Démo sur la vallée fictive : retard pur (pas 30 min) vs Hayami (pas 5 min), chute variable, pompage."""
import numpy as np
import pandas as pd

from hydrosim import Etat, Period, run_time_series
from hydrosim.exemples import vallee_fictive
from hydrosim.plot import trace

idx = pd.date_range("2026-01-01", periods=48, freq="30min")
e = pd.DataFrame({"HAUT-PAF": 60.0, "MILIEU-PAF": 15.0, "BAS-PAF": 5.0, "HAUT-PC0-PROG": 80.0,
                  "HAUT-POMP-PC0-PROG": 0.0, "MILIEU-PC0-PROG": 10.0, "BAS-PC0-PROG": 12.0}, index=idx)
e["MILIEU-PC0-PROG"] = np.where((idx.hour >= 8) & (idx.hour < 12), 40.0, 10.0)  # créneau de 4 h
e["HAUT-POMP-PC0-PROG"] = np.where(idx.hour < 5, 60.0, 0.0)                      # pompage de nuit
etat = Etat({"HAUT": 150e6, "MILIEU": 2e6, "BAS": 1e6})

pur, _ = run_time_series(vallee_fictive(), Period(idx[0], 48, 1800), e, etat)
hay, _ = run_time_series(vallee_fictive(peclet=20), Period(idx[0], 288, 300), e, etat)
df = hay.add_suffix(" (Hayami, 5 min)").join(pur.add_suffix(" (retard pur, 30 min)"), how="outer").ffill()
fig = trace(df, ["MILIEU-QGEN (Hayami, 5 min)", "BAS-QIN (retard pur, 30 min)", "BAS-QIN (Hayami, 5 min)"],
            ["HAUT-CHUTE (Hayami, 5 min)"], ["HAUT-POMP-QGEN (Hayami, 5 min)", "MILIEU-COT (Hayami, 5 min)"],
            titre="Vallée fictive")
fig.write_html("exemples/demo.html", include_plotlyjs="cdn")
