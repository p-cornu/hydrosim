def trace(df, *colonnes, titre=""):
    """Colonnes de df sur un seul graphique, en escalier (valeur constante sur chaque pas) ; toutes si aucune donnée."""
    import plotly.graph_objects as go

    fig = go.Figure([go.Scatter(x=df.index, y=df[c], name=c, line_shape="hv") for c in colonnes or df.columns])
    return fig.update_layout(title=titre, xaxis_title="temps")
