import os
import sys
from functools import lru_cache

import dash
import dash_bootstrap_components as dbc
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html

# Allow importing config + src modules from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import PROCESSED_DIR, MODELS_DIR, COMPANIES, TRAIN_CUTOFF  # noqa: E402
from src.models import FEATURE_COLS  # noqa: E402


@lru_cache(maxsize=1)
def load_master() -> pd.DataFrame:
    path = os.path.join(PROCESSED_DIR, "master_df.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df["company"] = df["company"].astype(str)
    return df.sort_values(["company", "date"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_featured() -> pd.DataFrame:
    path = os.path.join(PROCESSED_DIR, "featured_df.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df["company"] = df["company"].astype(str)
    return df.sort_values(["company", "date"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_daily_sentiment() -> pd.DataFrame:
    path = os.path.join(PROCESSED_DIR, "daily_sentiment.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df["company"] = df["company"].astype(str)
    return df.sort_values(["company", "date"]).reset_index(drop=True)


@lru_cache(maxsize=16)
def load_bundle(model_name: str):
    model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    scaler_path = os.path.join(MODELS_DIR, f"{model_name}_scaler.pkl")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    return model, scaler


def safe_features_row(featured_df: pd.DataFrame, company: str, as_of_date: pd.Timestamp) -> pd.Series:
    subset = featured_df[(featured_df["company"] == company) & (featured_df["date"] <= as_of_date)]
    if subset.empty:
        raise ValueError("No feature rows available for that selection.")
    return subset.sort_values("date").iloc[-1]


def to_model_matrix(row: pd.Series) -> np.ndarray:
    x = row[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return np.asarray(x, dtype=float).reshape(1, -1)


def direction_label(y: int) -> str:
    return "UP (1)" if int(y) == 1 else "DOWN (0)"


def fig_sentiment_gauge(value: float, title: str):
    return go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(value),
            title={"text": title},
            gauge={
                "axis": {"range": [-1, 1]},
                "bar": {"color": "#1f77b4"},
                "steps": [
                    {"range": [-1, -0.05], "color": "#ffcccc"},
                    {"range": [-0.05, 0.05], "color": "#f2f2f2"},
                    {"range": [0.05, 1], "color": "#ccffcc"},
                ],
            },
        )
    )


def compute_market_overview():
    master_df = load_master()
    latest = (
        master_df.sort_values(["company", "date"])
        .groupby("company", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    best = latest.sort_values("daily_return", ascending=False).head(3)
    worst = latest.sort_values("daily_return", ascending=True).head(3)

    fig_ret = px.bar(
        latest,
        x="company",
        y="daily_return",
        color="daily_return",
        color_continuous_scale="RdYlGn",
        title="Latest daily return (%) by company",
    )
    avg_sent = master_df.groupby("company", as_index=False)["sentiment_score"].mean().sort_values("sentiment_score")
    fig_sent = px.bar(
        avg_sent,
        x="company",
        y="sentiment_score",
        color="sentiment_score",
        color_continuous_scale="RdYlGn",
        title="Average sentiment score by company",
    )

    summary = {
        "rows": f"{len(master_df):,}",
        "companies": ", ".join(sorted(master_df["company"].unique())),
        "date_range": f"{master_df['date'].min().date()} → {master_df['date'].max().date()}",
        "cutoff": str(pd.to_datetime(TRAIN_CUTOFF).date()),
    }
    return summary, best, worst, fig_ret, fig_sent


def get_company_date_bounds(company: str):
    df = load_master()
    g = df[df["company"] == company]
    if g.empty:
        return None, None
    return g["date"].min().date(), g["date"].max().date()


def make_app():
    master_df = load_master()
    companies = sorted(master_df["company"].unique().tolist())

    external_stylesheets = [
        dbc.themes.LUX,
        "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css",
    ]
    app = dash.Dash(__name__, external_stylesheets=external_stylesheets)
    app.title = "PSX Sentiment Dashboard"

    app.layout = dbc.Container(
        [
            dbc.Navbar(
                dbc.Container(
                    [
                        dbc.NavbarBrand(
                            [
                                html.I(className="fa-solid fa-chart-line me-2"),
                                "PSX Sentiment Dashboard",
                            ],
                            className="fw-semibold",
                        ),
                        dbc.Nav(
                            [
                                dbc.NavItem(
                                    dbc.NavLink(
                                        ["Train cutoff: ", html.Span(TRAIN_CUTOFF, className="badge bg-primary")],
                                        href="#",
                                        className="text-muted",
                                    )
                                )
                            ],
                            className="ms-auto",
                            navbar=True,
                        ),
                    ]
                ),
                color="white",
                dark=False,
                className="shadow-sm mb-4",
                sticky="top",
            ),
            dbc.Row(
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div(
                                    [
                                        html.H2(
                                            "AI‑Powered Financial Sentiment + Stock Movement Prediction",
                                            className="mb-2",
                                        ),
                                        html.Div(
                                            "Pakistan Stock Exchange (PSX) — engineered price features + news sentiment.",
                                            className="text-muted",
                                        ),
                                    ],
                                    className="hero fade-in",
                                )
                            ]
                        ),
                        className="mb-4 hero-card",
                    ),
                    width=12,
                )
            ),
            dbc.Tabs(
                [
                    dbc.Tab(
                        label="Market Overview",
                        children=[
                            dbc.Row(
                                [
                                    dbc.Col(
                                        dbc.Button(
                                            [html.I(className="fa-solid fa-rotate me-2"), "Refresh"],
                                            id="btn_refresh_overview",
                                            color="primary",
                                            className="btn-anim",
                                        ),
                                        width="auto",
                                    ),
                                ],
                                className="mb-3",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        dbc.Card(
                                            [dbc.CardHeader("Rows"), dbc.CardBody(html.H4(id="ov_rows", className="mb-0"))],
                                            className="stat-card card-hover",
                                        )
                                    ),
                                    dbc.Col(
                                        dbc.Card(
                                            [
                                                dbc.CardHeader("Companies"),
                                                dbc.CardBody(html.Div(id="ov_companies", className="fw-semibold")),
                                            ],
                                            className="stat-card card-hover",
                                        )
                                    ),
                                    dbc.Col(
                                        dbc.Card(
                                            [
                                                dbc.CardHeader("Date Range"),
                                                dbc.CardBody(html.Div(id="ov_date_range", className="fw-semibold")),
                                            ],
                                            className="stat-card card-hover",
                                        )
                                    ),
                                    dbc.Col(
                                        dbc.Card(
                                            [
                                                dbc.CardHeader("Train Cutoff"),
                                                dbc.CardBody(html.Div(id="ov_cutoff", className="fw-semibold")),
                                            ],
                                            className="stat-card card-hover",
                                        )
                                    ),
                                ],
                                className="mb-3",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(html.H5("Best (latest daily_return)"), width=6),
                                    dbc.Col(html.H5("Worst (latest daily_return)"), width=6),
                                ]
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(dcc.Loading(dcc.Graph(id="ov_best_table"), type="dot"), width=6),
                                    dbc.Col(dcc.Loading(dcc.Graph(id="ov_worst_table"), type="dot"), width=6),
                                ],
                                className="mb-4",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(dcc.Loading(dcc.Graph(id="ov_fig_ret"), type="dot"), width=6),
                                    dbc.Col(dcc.Loading(dcc.Graph(id="ov_fig_sent"), type="dot"), width=6),
                                ]
                            ),
                        ],
                    ),
                    dbc.Tab(
                        label="Stock Explorer",
                        children=[
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            html.Label("Company"),
                                            dcc.Dropdown(companies, companies[0], id="ex_company"),
                                        ],
                                        width=4,
                                    ),
                                    dbc.Col(
                                        [
                                            html.Label("Date range"),
                                            dcc.DatePickerRange(id="ex_range"),
                                        ],
                                        width=6,
                                    ),
                                    dbc.Col(
                                        dbc.Button(
                                            [html.I(className="fa-solid fa-wand-magic-sparkles me-2"), "Update"],
                                            id="btn_ex_update",
                                            color="primary",
                                            className="btn-anim w-100",
                                        ),
                                        width=2,
                                    ),
                                ],
                                className="mb-3",
                            ),
                            dbc.Row([dbc.Col(html.Pre(id="ex_metrics"), width=12)], className="mb-2"),
                            dbc.Row(
                                [
                                    dbc.Col(dcc.Loading(dcc.Graph(id="ex_close"), type="dot"), width=6),
                                    dbc.Col(dcc.Loading(dcc.Graph(id="ex_volume"), type="dot"), width=6),
                                ],
                                className="mb-3",
                            ),
                            dbc.Row([dbc.Col(dcc.Loading(dcc.Graph(id="ex_return"), type="dot"), width=12)]),
                        ],
                    ),
                    dbc.Tab(
                        label="Sentiment Analysis",
                        children=[
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            html.Label("Company"),
                                            dcc.Dropdown(companies, companies[0], id="sent_company"),
                                        ],
                                        width=4,
                                    ),
                                    dbc.Col(
                                        dbc.Button(
                                            [html.I(className="fa-solid fa-bolt me-2"), "Update"],
                                            id="btn_sent_update",
                                            color="primary",
                                            className="btn-anim",
                                        ),
                                        width=2,
                                    ),
                                ],
                                className="mb-3",
                            ),
                            dbc.Row([dbc.Col(dcc.Loading(dcc.Graph(id="sent_gauge"), type="dot"), width=4)]),
                            dbc.Row(
                                [
                                    dbc.Col(dcc.Loading(dcc.Graph(id="sent_price_vs_sent"), type="dot"), width=6),
                                    dbc.Col(dcc.Loading(dcc.Graph(id="sent_scatter"), type="dot"), width=6),
                                ],
                                className="mb-3",
                            ),
                            dbc.Row([dbc.Col(dcc.Loading(dcc.Graph(id="sent_recent_table"), type="dot"), width=12)]),
                        ],
                    ),
                    dbc.Tab(
                        label="Price Prediction",
                        children=[
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            html.Label("Company"),
                                            dcc.Dropdown(companies, companies[0], id="pred_company"),
                                        ],
                                        width=4,
                                    ),
                                    dbc.Col(
                                        [
                                            html.Label("Model"),
                                            dcc.Dropdown(
                                                ["logistic_regression", "random_forest", "xgboost"],
                                                "logistic_regression",
                                                id="pred_model",
                                            ),
                                        ],
                                        width=4,
                                    ),
                                    dbc.Col(
                                        [
                                            html.Label("As-of date"),
                                            dcc.DatePickerSingle(id="pred_asof"),
                                        ],
                                        width=3,
                                    ),
                                    dbc.Col(
                                        dbc.Button(
                                            [html.I(className="fa-solid fa-wand-sparkles me-2"), "Predict"],
                                            id="btn_predict",
                                            color="success",
                                            className="btn-anim w-100",
                                        ),
                                        width=1,
                                    ),
                                ],
                                className="mb-3",
                            ),
                            dbc.Row([dbc.Col(html.H4(id="pred_text"), width=12)], className="mb-2"),
                            dbc.Row(
                                [
                                    dbc.Col(dcc.Loading(dcc.Graph(id="pred_proba"), type="dot"), width=6),
                                    dbc.Col(dcc.Loading(dcc.Graph(id="pred_features"), type="dot"), width=6),
                                ]
                            ),
                        ],
                    ),
                ]
            ),
            html.Hr(),
            html.Div(
                [
                    html.Span("Configured companies: ", className="text-muted"),
                    html.Span(", ".join(COMPANIES.keys()), className="fw-semibold"),
                    html.Span(" · ", className="text-muted"),
                    html.Span("Train cutoff: ", className="text-muted"),
                    html.Span(TRAIN_CUTOFF, className="fw-semibold"),
                ],
                className="pb-4",
            ),
        ],
        fluid=True,
        className="app-container",
    )

    @app.callback(
        Output("ov_rows", "children"),
        Output("ov_companies", "children"),
        Output("ov_date_range", "children"),
        Output("ov_cutoff", "children"),
        Output("ov_best_table", "figure"),
        Output("ov_worst_table", "figure"),
        Output("ov_fig_ret", "figure"),
        Output("ov_fig_sent", "figure"),
        Input("btn_refresh_overview", "n_clicks"),
    )
    def _update_overview(_n):
        summary, best, worst, fig_ret, fig_sent = compute_market_overview()

        def table_fig(df, title):
            return go.Figure(
                data=[
                    go.Table(
                        header=dict(values=list(df.columns), fill_color="#e9ecef", align="left"),
                        cells=dict(values=[df[c] for c in df.columns], align="left"),
                    )
                ],
                layout=dict(title=title, height=260),
            )

        best_small = best[["company", "date", "daily_return", "sentiment_score", "headline_count"]]
        worst_small = worst[["company", "date", "daily_return", "sentiment_score", "headline_count"]]
        return (
            summary["rows"],
            summary["companies"],
            summary["date_range"],
            summary["cutoff"],
            table_fig(best_small, "Best (latest daily_return)"),
            table_fig(worst_small, "Worst (latest daily_return)"),
            fig_ret,
            fig_sent,
        )

    @app.callback(
        Output("ex_range", "start_date"),
        Output("ex_range", "end_date"),
        Input("ex_company", "value"),
    )
    def _set_explorer_dates(company):
        s, e = get_company_date_bounds(company)
        return (str(s) if s else None), (str(e) if e else None)

    @app.callback(
        Output("ex_metrics", "children"),
        Output("ex_close", "figure"),
        Output("ex_volume", "figure"),
        Output("ex_return", "figure"),
        Input("btn_ex_update", "n_clicks"),
        State("ex_company", "value"),
        State("ex_range", "start_date"),
        State("ex_range", "end_date"),
    )
    def _update_explorer(_n, company, start_date, end_date):
        df = load_master()
        g = df[df["company"] == company].sort_values("date").reset_index(drop=True)
        if start_date:
            g = g[g["date"] >= pd.to_datetime(start_date)]
        if end_date:
            g = g[g["date"] <= pd.to_datetime(end_date)]
        if g.empty:
            empty = go.Figure()
            return "No data in selected range.", empty, empty, empty

        metrics = (
            f"Latest close: {g['close'].iloc[-1]:.2f}\n"
            f"Latest daily_return (%): {g['daily_return'].iloc[-1]:.3f}\n"
            f"News days (headline_count>0): {(g['headline_count'] > 0).sum()}\n"
        )
        fig_close = px.line(g, x="date", y="close", title=f"{company} — Close price")
        fig_vol = px.bar(g, x="date", y="volume", title=f"{company} — Volume")
        fig_ret = px.line(g, x="date", y="daily_return", title=f"{company} — Daily return (%)")
        return metrics, fig_close, fig_vol, fig_ret

    @app.callback(
        Output("sent_gauge", "figure"),
        Output("sent_price_vs_sent", "figure"),
        Output("sent_scatter", "figure"),
        Output("sent_recent_table", "figure"),
        Input("btn_sent_update", "n_clicks"),
        State("sent_company", "value"),
    )
    def _update_sentiment(_n, company):
        master_df = load_master()
        daily_sent_df = load_daily_sentiment()

        df_price = master_df[master_df["company"] == company].sort_values("date").reset_index(drop=True)
        df_sent = daily_sent_df[daily_sent_df["company"] == company].sort_values("date").reset_index(drop=True)

        avg30 = float(df_sent["sentiment_score"].tail(30).mean()) if len(df_sent) else 0.0
        gauge = fig_sentiment_gauge(avg30, "Avg sentiment (last 30)")

        merged = pd.merge(
            df_price[["date", "close", "daily_return", "price_direction"]],
            df_sent[["date", "sentiment_score", "sentiment_3day_avg", "headline_count"]],
            on="date",
            how="left",
        )
        for col in ["sentiment_score", "sentiment_3day_avg", "headline_count"]:
            merged[col] = merged[col].fillna(0)

        fig_pvs = px.line(
            merged,
            x="date",
            y=["close", "sentiment_3day_avg"],
            title=f"{company} — Price vs 3-day sentiment average",
        )
        fig_sc = px.scatter(
            merged,
            x="sentiment_score",
            y="daily_return",
            color="price_direction",
            title="Key insight: sentiment score vs daily_return (%)",
            labels={"price_direction": "Direction (0=down, 1=up)"},
        )

        tail = merged.tail(25)
        table = go.Figure(
            data=[
                go.Table(
                    header=dict(values=list(tail.columns), fill_color="#e9ecef", align="left"),
                    cells=dict(values=[tail[c] for c in tail.columns], align="left"),
                )
            ],
            layout=dict(title="Recent merged rows", height=340),
        )
        return gauge, fig_pvs, fig_sc, table

    @app.callback(
        Output("pred_asof", "date"),
        Input("pred_company", "value"),
    )
    def _set_pred_date(company):
        df = load_featured()
        g = df[df["company"] == company]
        if g.empty:
            return None
        return str(g["date"].max().date())

    @app.callback(
        Output("pred_text", "children"),
        Output("pred_proba", "figure"),
        Output("pred_features", "figure"),
        Input("btn_predict", "n_clicks"),
        State("pred_company", "value"),
        State("pred_model", "value"),
        State("pred_asof", "date"),
    )
    def _predict(_n, company, model_name, asof):
        empty = go.Figure()
        if not asof:
            return "Pick an as-of date.", empty, empty
        featured_df = load_featured()
        as_of_ts = pd.to_datetime(asof)
        try:
            row = safe_features_row(featured_df, company, as_of_ts)
        except Exception as e:
            return str(e), empty, empty

        x = to_model_matrix(row)
        model, scaler = load_bundle(model_name)
        x_in = scaler.transform(x) if scaler is not None else x
        pred = int(model.predict(x_in)[0])
        pred_text = f"Prediction: {direction_label(pred)} (as-of features: {pd.to_datetime(row['date']).date()})"

        proba_fig = go.Figure()
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(x_in)[0]
                if len(proba) >= 2:
                    proba_fig = go.Figure(
                        data=[
                            go.Bar(
                                x=["Down (0)", "Up (1)"],
                                y=[float(proba[0]), float(proba[1])],
                                marker_color=["#d62728", "#2ca02c"],
                            )
                        ],
                        layout=dict(title="Prediction probability", yaxis=dict(range=[0, 1])),
                    )
            except Exception:
                proba_fig = go.Figure()

        features_used = pd.DataFrame(row[FEATURE_COLS]).T
        feat_fig = go.Figure(
            data=[
                go.Table(
                    header=dict(values=list(features_used.columns), fill_color="#e9ecef", align="left"),
                    cells=dict(values=[features_used[c] for c in features_used.columns], align="left"),
                )
            ],
            layout=dict(title="Features used", height=340),
        )
        return pred_text, proba_fig, feat_fig

    return app


if __name__ == "__main__":
    app = make_app()
    # Run on localhost. Keep this terminal open.
    app.run(host="127.0.0.1", port=8050, debug=False)
