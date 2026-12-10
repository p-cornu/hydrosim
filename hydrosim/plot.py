def trace(df, *groupes, titre=""):
    """Un sous-graphe par groupe de colonnes, axe des temps partagé (plotly, extra « demo »)."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=len(groupes), cols=1, shared_xaxes=True)
    for i, cols in enumerate(groupes, start=1):
        for c in cols:
            fig.add_scatter(x=df.index, y=df[c], name=c, line_shape="hv", row=i, col=1)
    return fig.update_layout(title=titre, height=250 * len(groupes))
