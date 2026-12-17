"""
MOVENTRA - shared dashboard theme.

Call apply_theme() once near the top of any Streamlit page to give every
page the same modern, accessible look.

Design goals: simple, readable and high-contrast.
  - 16px+ body text and generous spacing
  - text/background pairs chosen for WCAG AA contrast
  - large (44px+) buttons and inputs
  - clearly visible keyboard-focus outline
  - animations only when the visitor has not asked for reduced motion
Only system fonts are used, so the dashboard looks the same offline.
"""

import streamlit as st


# Colour tokens (change these to re-brand the whole dashboard).
PRIMARY = "#4338ca"        # indigo  - buttons, links, active tab
PRIMARY_DARK = "#312e81"   # deep indigo - headings
ACCENT = "#0f766e"         # teal    - success / positive accents
PAGE_BG = "#f5f7fb"
CARD_BG = "#ffffff"
BORDER = "#dbe0ec"
TEXT = "#1f2937"
TEXT_MUTED = "#4b5563"


THEME_CSS = f"""
<style>

:root {{
    --mv-primary: {PRIMARY};
    --mv-primary-dark: {PRIMARY_DARK};
    --mv-accent: {ACCENT};
    --mv-page-bg: {PAGE_BG};
    --mv-card-bg: {CARD_BG};
    --mv-border: {BORDER};
    --mv-text: {TEXT};
    --mv-muted: {TEXT_MUTED};
    --mv-radius: 14px;
    --mv-shadow: 0 1px 3px rgba(17, 24, 39, 0.08),
                 0 4px 12px rgba(17, 24, 39, 0.05);
}}

/* ---------- Base ---------- */

html, body, [class*="stApp"] {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                 "Helvetica Neue", Arial, sans-serif;
    color: var(--mv-text);
}}

.stApp {{
    background-color: var(--mv-page-bg);
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}}

p, li, label, [data-testid="stMarkdownContainer"] {{
    font-size: 1rem;
    line-height: 1.6;
}}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
.stCaption {{
    color: var(--mv-muted) !important;
    opacity: 1 !important;
    font-size: 0.92rem !important;
}}

/* Footer: hide the default "Made with Streamlit" line */
footer {{
    visibility: hidden;
}}

/* ---------- Headings ---------- */

/* Page title becomes a banner */
.block-container h1 {{
    background: linear-gradient(120deg, #312e81 0%, #4338ca 55%, #0f766e 120%);
    color: #ffffff !important;
    padding: 1.1rem 1.5rem;
    border-radius: var(--mv-radius);
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    box-shadow: var(--mv-shadow);
    margin-bottom: 0.75rem;
}}

.block-container h1 a,
.block-container h1 svg {{
    color: #ffffff !important;
    fill: #ffffff !important;
}}

.block-container h2 {{
    color: var(--mv-primary-dark);
    font-weight: 700;
    border-bottom: 3px solid #c7d2fe;
    padding-bottom: 0.35rem;
    margin-top: 1rem;
}}

.block-container h3 {{
    color: var(--mv-primary-dark);
    font-weight: 700;
}}

.block-container h4 {{
    color: var(--mv-text);
    font-weight: 700;
}}

/* ---------- Sidebar ---------- */

[data-testid="stSidebar"] {{
    border-right: 1px solid var(--mv-border);
}}

[data-testid="stSidebar"] h1 {{
    color: var(--mv-primary-dark);
    font-weight: 800;
}}

[data-testid="stSidebar"] label {{
    font-size: 1rem;
}}

[data-testid="stSidebarNav"] a {{
    border-radius: 10px;
    padding: 0.4rem 0.6rem;
    font-weight: 600;
}}

[data-testid="stSidebarNav"] a[aria-current="page"] {{
    background-color: #e0e7ff;
    color: var(--mv-primary-dark);
}}

/* ---------- Cards ---------- */

.patient-card,
.insight-card,
.game-card {{
    background-color: var(--mv-card-bg);
    border: 1px solid var(--mv-border);
    border-radius: var(--mv-radius);
    box-shadow: var(--mv-shadow);
    color: var(--mv-text);
}}

.patient-card {{
    padding: 20px;
}}

.insight-card {{
    border-left: 6px solid var(--mv-primary);
    padding: 14px 18px;
    margin-bottom: 12px;
}}

.game-card {{
    padding: 16px;
}}

/* Bordered containers (physiotherapist cards, etc.) */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--mv-card-bg);
    border-color: var(--mv-border) !important;
    border-radius: var(--mv-radius) !important;
    box-shadow: var(--mv-shadow);
}}

/* ---------- Metrics ---------- */

[data-testid="stMetric"] {{
    background-color: var(--mv-card-bg);
    border: 1px solid var(--mv-border);
    border-left: 6px solid var(--mv-primary);
    border-radius: var(--mv-radius);
    padding: 14px 18px;
    box-shadow: var(--mv-shadow);
}}

[data-testid="stMetricLabel"] {{
    color: var(--mv-muted);
    font-weight: 600;
}}

[data-testid="stMetricValue"] {{
    color: var(--mv-primary-dark);
    font-weight: 800;
}}

/* ---------- Tabs ---------- */

button[role="tab"] {{
    font-size: 1.05rem;
    font-weight: 600;
    padding: 0.6rem 1rem;
    color: var(--mv-muted);
}}

button[role="tab"][aria-selected="true"] {{
    color: var(--mv-primary);
}}

[data-baseweb="tab-highlight"] {{
    background-color: var(--mv-primary) !important;
    height: 3px;
}}

/* ---------- Buttons ---------- */

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {{
    min-height: 2.9rem;
    border-radius: 12px;
    font-weight: 700;
    font-size: 1rem;
    border: 1px solid var(--mv-primary);
}}

.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] {{
    background-color: var(--mv-primary);
    color: #ffffff;
}}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
    background-color: var(--mv-primary-dark);
    border-color: var(--mv-primary-dark);
    color: #ffffff;
}}

/* ---------- Form inputs ---------- */

[data-baseweb="input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div {{
    border-radius: 10px !important;
    background-color: #ffffff;
}}

[data-testid="stForm"] {{
    background-color: var(--mv-card-bg);
    border: 1px solid var(--mv-border);
    border-radius: var(--mv-radius);
    padding: 1.25rem;
    box-shadow: var(--mv-shadow);
}}

/* ---------- Tables, charts, messages ---------- */

[data-testid="stDataFrame"] {{
    border: 1px solid var(--mv-border);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: var(--mv-shadow);
}}

[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {{
    background-color: var(--mv-card-bg);
    border: 1px solid var(--mv-border);
    border-radius: 12px;
    padding: 8px;
    box-shadow: var(--mv-shadow);
}}

[data-testid="stAlert"] {{
    border-radius: 12px;
}}

hr {{
    border-color: var(--mv-border);
}}

/* ---------- Accessibility ---------- */

/* Clearly visible keyboard focus */
button:focus-visible,
a:focus-visible,
input:focus-visible,
textarea:focus-visible,
[role="tab"]:focus-visible,
[role="radio"]:focus-visible,
[data-baseweb="select"]:focus-within {{
    outline: 3px solid #f59e0b !important;
    outline-offset: 2px !important;
}}

/* Gentle motion only if the visitor allows it */
@media (prefers-reduced-motion: no-preference) {{
    .stButton > button,
    .stFormSubmitButton > button,
    [data-testid="stMetric"],
    [data-testid="stVerticalBlockBorderWrapper"] {{
        transition: transform 0.15s ease, box-shadow 0.15s ease,
                    background-color 0.15s ease;
    }}

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {{
        transform: translateY(-1px);
    }}
}}

/* ---------- Small screens ---------- */

@media (max-width: 640px) {{
    .block-container {{
        padding-left: 1rem;
        padding-right: 1rem;
    }}

    .block-container h1 {{
        font-size: 1.6rem;
        padding: 0.9rem 1rem;
    }}
}}

</style>
"""


def apply_theme():
    """Inject the MOVENTRA theme CSS into the current Streamlit page."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)
