"""Visual styling for the local viewer. Presentation only: no data logic.

Streamlit's own theme is set by flags in webapp/__main__.py; this module
adds the CSS that the theme options cannot express (type, table rules,
spacing, the circuit-wire header).
"""

import streamlit as st

INK = "#16212B"
MUTED = "#5B6773"
PAPER = "#F6F7F5"
SURFACE = "#FFFFFF"
RULE = "#D5DAD7"
WIRE = "#1F5F8B"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&display=swap');

:root {{
  --ink: {INK};
  --muted: {MUTED};
  --paper: {PAPER};
  --surface: {SURFACE};
  --rule: {RULE};
  --wire: {WIRE};
}}

html, body, .stApp, .stMarkdown, button, input, textarea, [data-baseweb] {{
  font-family: 'Schibsted Grotesk', 'Segoe UI', system-ui, sans-serif;
}}
/* Keep Streamlit's icon glyphs on their own icon font */
[data-testid="stIconMaterial"], span[class*="material-symbols"], [data-testid="stExpanderToggleIcon"] * {{
  font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important;
}}
.stApp {{ background: var(--paper); color: var(--ink); }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}

/* Title with a circuit wire running under it: a line with two gate boxes */
h1 {{
  font-weight: 700; letter-spacing: -0.02em; font-size: 2.1rem;
  padding-bottom: 1.1rem; margin-bottom: 0.4rem; position: relative;
}}
h1::after {{
  content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 14px;
  background:
    linear-gradient(var(--wire), var(--wire)) 0 50% / 100% 1.5px no-repeat;
}}
h1::before {{
  content: ""; position: absolute; left: 4rem; bottom: 0; width: 14px; height: 14px;
  box-sizing: border-box; border: 1.5px solid var(--wire); background: var(--paper); z-index: 1;
}}
h2, h3 {{ font-weight: 650; letter-spacing: -0.01em; }}
h4 {{
  font-weight: 600; font-size: 1.05rem; margin-top: 1.6rem;
  padding-bottom: 0.35rem; border-bottom: 1px solid var(--rule);
}}
[data-testid="stCaptionContainer"] {{ color: var(--muted); }}

/* Tabs: plain underline, no pill */
[data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid var(--rule); }}
[data-baseweb="tab"] {{ padding: 0.5rem 0; font-weight: 500; color: var(--muted); }}
[data-baseweb="tab"][aria-selected="true"] {{ color: var(--ink); font-weight: 650; }}
[data-baseweb="tab-highlight"] {{ background: var(--wire); height: 2px; }}
[data-baseweb="tab-border"] {{ display: none; }}

/* Tables: ruled rows like a printed results sheet */
[data-testid="stTable"] table {{
  border-collapse: collapse; width: 100%; font-size: 0.93rem;
  font-variant-numeric: tabular-nums;
}}
[data-testid="stTable"] thead th {{
  text-align: left; font-weight: 600; color: var(--muted);
  border-bottom: 1.5px solid var(--ink); background: transparent; padding: 0.45rem 0.8rem 0.45rem 0;
}}
[data-testid="stTable"] table, [data-testid="stTable"] th, [data-testid="stTable"] td {{
  border-left: none; border-right: none;
}}
[data-testid="stTable"] tbody td {{
  border: none; border-bottom: 1px solid var(--rule);
  padding: 0.55rem 0.8rem 0.55rem 0; vertical-align: top;
}}
[data-testid="stTable"] tbody tr:last-child td {{ border-bottom: 1.5px solid var(--ink); }}

/* Score readouts */
[data-testid="stMetric"] {{ padding: 0.2rem 0 0.2rem 0.9rem; border-left: 3px solid var(--wire); }}
[data-testid="stMetricLabel"] p {{ color: var(--muted); font-size: 0.9rem; }}
[data-testid="stMetricValue"] {{ font-weight: 700; font-variant-numeric: tabular-nums; }}

/* Controls */
.stButton > button[kind="primary"] {{
  background: var(--ink); border: 1px solid var(--ink); color: #fff;
  border-radius: 3px; font-weight: 600; padding: 0.45rem 1.3rem;
}}
.stButton > button[kind="primary"]:hover {{ background: var(--wire); border-color: var(--wire); }}
.stButton > button:focus-visible, [data-baseweb="tab"]:focus-visible {{
  outline: 2px solid var(--wire); outline-offset: 2px;
}}
[data-baseweb="select"] > div {{ border-radius: 3px; background: var(--surface); }}

/* Notices and expanders: flat, square, left rule instead of tinted boxes */
[data-testid="stAlert"] {{ border-radius: 3px; }}
[data-testid="stExpander"] details {{
  border: none; border-top: 1px solid var(--rule); border-radius: 0; background: transparent;
}}
[data-testid="stExpander"] summary {{ font-weight: 550; padding-left: 0; }}
code {{ border-radius: 2px; }}

@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)
