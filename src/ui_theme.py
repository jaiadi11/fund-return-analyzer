"""Professional institutional UI theme, CSS styling, and Plotly template."""

from typing import Dict, Any
import plotly.graph_objects as go
import plotly.io as pio

# Institutional Color Palette
BG_COLOR = "#0b1329"        # Deep Navy canvas
CARD_BG = "#152238"         # Slate dark card
TEXT_COLOR = "#f1f5f9"      # High-contrast slate white
TEXT_MUTED = "#94a3b8"      # Slate muted label
ACCENT_TEAL = "#0d9488"     # Institutional Teal accent
ACCENT_EMERALD = "#10b981"  # Positive return green
ACCENT_ROSE = "#ef4444"     # Negative return red
ACCENT_AMBER = "#f59e0b"    # Warning amber
GRID_COLOR = "#1e293b"      # Subtle dark gridline

INSTITUTIONAL_PALETTE = [
    "#0d9488",  # Teal
    "#38bdf8",  # Sky Blue
    "#818cf8",  # Indigo
    "#f59e0b",  # Amber
    "#ec4899",  # Pink
    "#10b981",  # Emerald
    "#a855f7",  # Purple
    "#f97316",  # Orange
]


def register_plotly_theme():
    """Register custom high-contrast institutional dark Plotly theme."""
    template = go.layout.Template()
    template.layout = go.Layout(
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
            color=TEXT_COLOR,
            size=12,
        ),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=CARD_BG,
        colorway=INSTITUTIONAL_PALETTE,
        hovermode="x unified",
        xaxis=dict(
            gridcolor=GRID_COLOR,
            linecolor=GRID_COLOR,
            zerolinecolor="#334155",
            tickfont=dict(color=TEXT_MUTED),
            title=dict(font=dict(color=TEXT_COLOR, size=13)),
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            linecolor=GRID_COLOR,
            zerolinecolor="#334155",
            tickfont=dict(color=TEXT_MUTED),
            title=dict(font=dict(color=TEXT_COLOR, size=13)),
        ),
        legend=dict(
            bgcolor="rgba(21, 34, 56, 0.8)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
            font=dict(color=TEXT_COLOR),
        ),
        margin=dict(l=50, r=40, t=50, b=50),
    )
    pio.templates["institutional_dark"] = template
    pio.templates.default = "institutional_dark"


# Register theme immediately on import
register_plotly_theme()


def get_custom_css() -> str:
    """Return custom CSS for Streamlit with high contrast and institutional polish."""
    return """
    <style>
    /* Tabular numbers for clean numeric alignment across all tables & KPIs */
    body, html, .stText, .stMarkdown, p, span, div, table {
        font-variant-numeric: tabular-nums;
        -webkit-font-smoothing: antialiased;
    }

    /* KPI Cards */
    .kpi-card {
        background-color: #152238;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
    }
    .kpi-title {
        color: #94a3b8;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .kpi-value {
        color: #f1f5f9;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .kpi-sub {
        color: #64748b;
        font-size: 0.78rem;
        margin-top: 4px;
    }

    /* Status Chips */
    .chip {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }
    .chip-pass {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .chip-warn {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    .chip-error {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    /* Active File Badge */
    .active-file-badge {
        background-color: #0d9488;
        color: #ffffff;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 6px;
        display: inline-block;
        margin-left: 10px;
    }

    /* Footer styling */
    .institutional-footer {
        text-align: center;
        color: #64748b;
        font-size: 0.75rem;
        margin-top: 40px;
        padding: 16px 0;
        border-top: 1px solid #1e293b;
    }
    </style>
    """
