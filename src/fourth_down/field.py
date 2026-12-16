"""Plotly football-field diagram for a fourth-down situation."""

import plotly.graph_objects as go

from fourth_down.features import yardline_100_to_field_position

FIELD_GREEN = "#2e7d32"
END_ZONE = "#1b5e20"


def _x(yardline_100: float) -> float:
    """Map ``yardline_100`` to plot x: own goal line at 10, opponent goal line at 110."""
    return 110 - yardline_100


def football_field_figure(
    yardline_100: float,
    ydstogo: float,
    punt_spot: float | None = None,
    punt_range: tuple[float, float] | None = None,
    offense: str = "Offense",
    defense: str = "Defense",
    height: int = 380,
) -> go.Figure:
    """Draw the field with the ball, line of scrimmage, line to gain, and punt landing.

    The offense always moves left to right. ``yardline_100`` uses the package
    convention (yards to the opponent's goal line). ``punt_spot`` and
    ``punt_range`` are the receiving team's ``yardline_100`` after a punt, which is
    also its distance from the offense's goal line, so they plot on the same axis.
    """
    scrimmage = _x(yardline_100)
    line_to_gain = min(scrimmage + ydstogo, 110)
    fig = go.Figure()
    shapes = [
        dict(type="rect", x0=0, x1=120, y0=0, y1=53.3, fillcolor=FIELD_GREEN, line_width=0, layer="below"),
        dict(type="rect", x0=0, x1=10, y0=0, y1=53.3, fillcolor=END_ZONE, line_width=0, layer="below"),
        dict(type="rect", x0=110, x1=120, y0=0, y1=53.3, fillcolor=END_ZONE, line_width=0, layer="below"),
    ]
    for x in range(15, 110, 5):
        shapes.append(dict(type="line", x0=x, x1=x, y0=0, y1=53.3,
                           line=dict(color="rgba(255,255,255,0.55)", width=1 if x % 10 else 2)))
    for x in (10, 110):
        shapes.append(dict(type="line", x0=x, x1=x, y0=0, y1=53.3, line=dict(color="white", width=3)))
    if punt_range is not None:
        lo, hi = sorted(punt_range)
        shapes.append(dict(type="rect", x0=10 + lo, x1=10 + hi, y0=2, y1=51.3,
                           fillcolor="rgba(255,255,255,0.18)", line=dict(color="white", width=1, dash="dot")))
    shapes += [
        dict(type="line", x0=scrimmage, x1=scrimmage, y0=0, y1=53.3, line=dict(color="#42a5f5", width=4)),
        dict(type="line", x0=line_to_gain, x1=line_to_gain, y0=0, y1=53.3, line=dict(color="#ffd600", width=4)),
    ]
    numbers = [10, 20, 30, 40, 50, 40, 30, 20, 10]
    fig.add_trace(go.Scatter(
        x=[20 + 10 * i for i in range(9)] * 2, y=[6] * 9 + [47.3] * 9, text=[str(n) for n in numbers] * 2,
        mode="text", textfont=dict(color="white", size=20), hoverinfo="skip", showlegend=False,
    ))
    for x, label in ((5, offense), (115, defense)):  # Team names run sideways inside each end zone.
        fig.add_annotation(x=x, y=26.65, text=label, textangle=-90, showarrow=False,
                           font=dict(color="white", size=18))
    fig.add_trace(go.Scatter(
        x=[scrimmage], y=[26.65], mode="markers", name="Ball",
        marker=dict(symbol="diamond-wide", size=28, color="#8d4b20", line=dict(color="white", width=2)),
        hovertemplate=f"Ball: {yardline_100_to_field_position(yardline_100)}<extra></extra>",
    ))
    fig.add_annotation(x=scrimmage, y=53.3, yshift=12, text="Line of scrimmage", showarrow=False,
                       font=dict(color="#1565c0", size=15))
    fig.add_annotation(x=line_to_gain, y=0, yshift=-12, text=f"Line to gain ({ydstogo:g} yd)",
                       showarrow=False, font=dict(color="#b28704", size=15))
    if punt_spot is not None:
        fig.add_trace(go.Scatter(
            x=[10 + punt_spot], y=[40], mode="markers+text", text=["Punt"], textposition="top center",
            textfont=dict(color="white", size=15), name="Predicted punt spot",
            marker=dict(symbol="x", size=20, color="white"),
            hovertemplate="Opponent takes over at %{customdata}<extra></extra>",
            customdata=[f"their own {100 - punt_spot:.0f}" if punt_spot > 50 else f"your {punt_spot:.0f}"],
        ))
    fig.update_layout(
        # No fixed aspect ratio: the field stretches to the container width at the given height.
        shapes=shapes, height=height, margin=dict(l=0, r=0, t=30, b=30), showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", dragmode=False,
        xaxis=dict(range=[0, 120], visible=False, fixedrange=True),
        yaxis=dict(range=[0, 53.3], visible=False, fixedrange=True),
    )
    return fig
