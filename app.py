import re
from pathlib import Path
from typing import List

import numpy as np
import streamlit as st
from qdrant_client import QdrantClient
from langchain_qdrant import (
    FastEmbedSparse,
    QdrantVectorStore,
    RetrievalMode,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder


# ==================================================
# 1. PAGE CONFIGURATION & PATHS
# ==================================================

st.set_page_config(
    page_title="GharAdhikar — Model Tenancy Act Housing Advisor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
COLLECTION_NAME = "tenancy_act_final_v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"

if (BASE_DIR / "Data" / "tenancy_qdrant.db").exists():
    QDRANT_PATH = BASE_DIR / "Data" / "tenancy_qdrant.db"
else:
    QDRANT_PATH = BASE_DIR / "tenancy_qdrant.db"

IMAGE_PATH = BASE_DIR / "assets" / "tenancy_banner.png"


# ==================================================
# 2. GEMINI SECRET
# ==================================================

try:
    GEMINI_API_KEY = st.secrets["GOOGLE_API_KEY"]
except Exception:
    GEMINI_API_KEY = ""


# ==================================================
# 3. CUSTOM CSS  (visual styling only)
# ==================================================

st.markdown(
    """
<style>
:root {
    --paper: #ffffff;
    --line: #e2e8f0;
    --ink: #0f2a43;
    --muted: #475569;
    --navy: #0f2a43;
    --teal: #0f766e;
    --teal-2: #0e7490;
    --teal-soft: #e6f7f4;
    --teal-line: #99d5cf;
    --amber: #f59e0b;
    --amber-soft: #fff7e0;
    --amber-ink: #92400e;
    --sky: #0369a1;
    --sky-soft: #e0f2fe;
    --terra: #c2410c;
    --terra-soft: #ffedd5;
    --slate-soft: #f1f5f9;
    --grad: linear-gradient(120deg, #0f766e 0%, #0e7490 100%);
    --serif: Georgia, "Iowan Old Style", "Palatino Linotype", "Times New Roman", serif;
    --sans: "Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif;
}

/* ---------- Motion ---------- */
@keyframes gharFade {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes gharFloat {
    0%, 100% { transform: translateY(0); }
    50%      { transform: translateY(-5px); }
}
@media (prefers-reduced-motion: reduce) {
    * {
        animation: none !important;
        transition: none !important;
        scroll-behavior: auto !important;
    }
}

/* ---------- Page base: warm off-white with a faint lattice ---------- */
.stApp {
    background-color: #f7f5f0;
    background-image:
        repeating-linear-gradient(45deg, rgba(15, 42, 67, 0.022) 0 1px, transparent 1px 34px),
        repeating-linear-gradient(-45deg, rgba(15, 42, 67, 0.022) 0 1px, transparent 1px 34px),
        linear-gradient(160deg, #faf8f3 0%, #f0f6f8 100%);
    color: var(--ink);
}

.stApp, .stApp p, .stApp label, .stApp li,
.stApp button, .stApp input, .stApp textarea {
    font-family: var(--sans);
}
.stApp p, .stApp li { color: var(--ink); }

header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] button,
[data-testid="stToolbar"] span,
[data-testid="stToolbar"] svg { color: var(--ink); }

.block-container {
    max-width: 1180px;
    padding: 1.5rem 2rem 4rem 2rem;
}

.stApp h1, .stApp h2, .stApp h3 {
    font-family: var(--serif);
    color: var(--navy);
}
.stApp .block-container h3 { font-size: 1.4rem; margin-top: 0.4rem; }

hr { border-color: var(--line) !important; }

[data-testid="stMarkdownContainer"] code {
    background: var(--teal-soft);
    color: #115e59;
    border-radius: 5px;
}

/* ---------- Hero ---------- */
.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #0f2a43 0%, #0f4c5c 55%, #0f766e 100%);
    border-radius: 20px;
    border-bottom: 5px solid #f5b83d;
    padding: 2.6rem 2.4rem 2.4rem 2.4rem;
    min-height: 250px;
    color: #ffffff;
    box-shadow: 0 16px 36px rgba(15, 42, 67, 0.25);
    animation: gharFade 0.6s ease-out both;
}
.hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        repeating-linear-gradient(45deg, rgba(255, 255, 255, 0.05) 0 1px, transparent 1px 22px),
        repeating-linear-gradient(-45deg, rgba(255, 255, 255, 0.05) 0 1px, transparent 1px 22px);
    pointer-events: none;
}
.hero-text { position: relative; z-index: 2; max-width: 620px; }
.hero-kicker {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    font-size: 0.78rem;
    font-weight: 700;
    color: #ffd98a;
    margin-bottom: 0.6rem;
}
.hero-kicker::before { content: ""; width: 30px; height: 3px; border-radius: 2px; background: #f5b83d; }
.main-title {
    font-family: var(--serif);
    color: #ffffff;
    font-size: 3.3rem;
    font-weight: 700;
    line-height: 1.05;
    letter-spacing: 0.01em;
}
.hero-sub { margin-top: 0.6rem; font-size: 1.15rem; color: #e6f4f1; }
.hero-pills { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1.1rem; }
.pill {
    padding: 0.3rem 0.9rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.35);
    color: #ffffff;
    font-size: 0.83rem;
    font-weight: 600;
}
.pill.gold {
    background: rgba(245, 184, 61, 0.22);
    border-color: rgba(255, 217, 138, 0.8);
    color: #ffe9b8;
}

/* Home drawn with CSS shapes */
.hero-house {
    position: absolute;
    right: 3rem;
    bottom: 0;
    width: 200px;
    height: 190px;
    z-index: 1;
    animation: gharFloat 7s ease-in-out infinite;
}
.h-sun {
    position: absolute;
    right: -6px;
    top: -4px;
    width: 54px;
    height: 54px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #ffe7a3, #f5b83d);
}
.h-roof {
    position: absolute;
    left: 50%;
    top: 40px;
    width: 110px;
    height: 110px;
    margin-left: -55px;
    box-sizing: border-box;
    border-left: 3px solid #ffd98a;
    border-top: 3px solid #ffd98a;
    transform: rotate(45deg);
}
.h-body {
    position: absolute;
    left: 35px;
    right: 35px;
    bottom: 0;
    height: 95px;
    box-sizing: border-box;
    border: 3px solid #ffd98a;
    border-bottom: 0;
    background: rgba(255, 255, 255, 0.08);
}
.h-door {
    position: absolute;
    left: 50%;
    bottom: 0;
    width: 34px;
    height: 56px;
    margin-left: -17px;
    border-radius: 17px 17px 0 0;
    background: #f5b83d;
}
.h-win {
    position: absolute;
    top: 18px;
    width: 22px;
    height: 22px;
    box-sizing: border-box;
    border: 3px solid #ffd98a;
    background: rgba(255, 217, 138, 0.28);
}
.h-win.w1 { left: 14px; }
.h-win.w2 { right: 14px; }

.subtitle {
    max-width: 780px;
    margin: 1.2rem 0 1.2rem 0;
    padding-left: 0.9rem;
    border-left: 4px solid var(--amber);
    text-align: left;
    color: var(--muted);
    font-size: 1.05rem;
    line-height: 1.55;
}

/* ---------- Quick how-to strip ---------- */
.howto {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin: 0 0 1.6rem 0;
}
.howto-step {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 0.85rem 1rem;
    box-shadow: 0 2px 8px rgba(15, 42, 67, 0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    animation: gharFade 0.6s ease-out both;
}
.howto-step:hover { transform: translateY(-3px); box-shadow: 0 10px 20px rgba(15, 42, 67, 0.10); }
.howto-step:nth-child(2) { animation-delay: 0.08s; }
.howto-step:nth-child(3) { animation-delay: 0.16s; }
.howto-num {
    flex: 0 0 auto;
    width: 2rem;
    height: 2rem;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.9rem;
    color: #ffffff;
}
.howto-step:nth-child(1) .howto-num { background: #b45309; }
.howto-step:nth-child(2) .howto-num { background: var(--teal); }
.howto-step:nth-child(3) .howto-num { background: var(--sky); }
.howto-title { font-weight: 700; color: var(--ink); font-size: 0.98rem; }
.howto-text { color: var(--muted); font-size: 0.87rem; line-height: 1.45; margin-top: 0.1rem; }

/* ---------- Topic cards ---------- */
.law-card {
    --c: #f59e0b; --cs: #fff3d1;
    background: #ffffff;
    padding: 1.15rem 1.25rem;
    border-radius: 16px;
    text-align: left;
    border: 1px solid var(--line);
    border-top: 5px solid var(--c);
    min-height: 135px;
    box-shadow: 0 3px 10px rgba(15, 42, 67, 0.07);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    animation: gharFade 0.6s ease-out both;
}
.law-card.card-2 { --c: #0f766e; --cs: #d9f5f0; animation-delay: 0.08s; }
.law-card.card-3 { --c: #c2410c; --cs: #ffe4d1; animation-delay: 0.16s; }
.law-card:hover { transform: translateY(-4px); box-shadow: 0 14px 26px rgba(15, 42, 67, 0.14); }
.law-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 2.6rem;
    height: 2.6rem;
    border-radius: 14px;
    background: var(--cs);
    font-size: 1.4rem;
}
.law-title { font-family: var(--serif); color: var(--navy); font-size: 1.08rem; font-weight: 700; margin-top: 0.65rem; }
.law-sub { color: var(--muted); font-size: 0.86rem; line-height: 1.45; margin-top: 0.3rem; }

/* ---------- Matched provisions box ---------- */
.mapping-box {
    background-color: var(--amber-soft);
    border-left: 5px solid var(--amber);
    padding: 12px 16px;
    border-radius: 10px;
    margin-bottom: 12px;
    font-size: 14px;
    line-height: 1.6;
    color: var(--ink);
}

/* ---------- Buttons ---------- */
.stButton > button {
    height: auto;
    min-height: 2.8rem;
    padding: 0.6rem 1.2rem;
    white-space: normal;
    line-height: 1.35;
    border-radius: 12px;
    font-weight: 600;
    background: var(--grad);
    color: #ffffff;
    border: none;
    box-shadow: 0 6px 14px rgba(15, 118, 110, 0.25);
    transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
}
.stButton > button p { color: inherit; }
.stButton > button:hover {
    color: #ffffff;
    transform: translateY(-2px);
    filter: brightness(1.08);
    box-shadow: 0 10px 20px rgba(15, 118, 110, 0.32);
}
.stButton > button:hover p { color: #ffffff; }
.stButton > button:focus-visible { outline: 3px solid rgba(245, 158, 11, 0.6); outline-offset: 2px; }

/* Sample question buttons: soft cards with a color bar */
[class*="st-key-sample_"] button {
    background: #ffffff;
    color: var(--ink);
    border: 1px solid var(--line);
    border-left: 5px solid var(--amber);
    box-shadow: 0 2px 8px rgba(15, 42, 67, 0.06);
}
[class*="st-key-sample_"] button div,
[class*="st-key-sample_"] button p {
    justify-content: flex-start !important;
    text-align: left !important;
}
[class*="st-key-sample_"]:nth-of-type(even) button { border-left-color: var(--teal); }
[class*="st-key-sample_"] button:hover {
    background: #fff9e8;
    color: var(--ink);
    transform: translateX(4px);
    filter: none;
    box-shadow: 0 8px 18px rgba(15, 42, 67, 0.12);
}
[class*="st-key-sample_"] button:hover p { color: var(--ink); }

/* Sidebar clear button */
[data-testid="stSidebar"] .stButton > button {
    background: #ffffff;
    color: #9a3412;
    border: 2px solid #ea580c;
    box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #ea580c;
    color: #ffffff;
    filter: none;
}
[data-testid="stSidebar"] .stButton > button:hover p { color: #ffffff; }

/* ---------- Tabs: small clear containers ---------- */
[data-baseweb="tab-list"],
div[role="tablist"] {
    gap: 10px !important;
    background: #ffffff !important;
    padding: 8px !important;
    border-radius: 18px !important;
    border: 1px solid var(--line) !important;
    box-shadow: 0 4px 14px rgba(15, 42, 67, 0.07) !important;
}
[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] {
    display: none !important;
    height: 0 !important;
    background: transparent !important;
}
button[role="tab"] {
    height: auto !important;
    padding: 0.7rem 1.3rem !important;
    border-radius: 12px !important;
    background: var(--slate-soft) !important;
    color: #1e3a52 !important;
    border: 1px solid var(--line) !important;
    font-weight: 700 !important;
    transition: background-color 0.2s ease, color 0.2s ease, transform 0.2s ease, box-shadow 0.2s ease;
}
button[role="tab"] *,
button[role="tab"] p {
    color: inherit !important;
    font-weight: 700 !important;
}
button[role="tab"]:hover {
    background: var(--teal-soft) !important;
    color: #115e59 !important;
    border-color: var(--teal-line) !important;
    transform: translateY(-1px);
}
button[role="tab"][aria-selected="true"] {
    background: linear-gradient(120deg, #0f766e 0%, #0e7490 100%) !important;
    color: #ffffff !important;
    border-color: transparent !important;
    box-shadow: 0 6px 14px rgba(15, 118, 110, 0.30);
}
button[role="tab"][aria-selected="true"] *,
button[role="tab"][aria-selected="true"] p { color: #ffffff !important; }
[data-baseweb="tab-panel"] { padding-top: 1.2rem; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #eef6f5 0%, #fbf5e8 100%);
}
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h2 { font-family: var(--serif); font-size: 1.25rem; color: var(--navy); }
[data-testid="stSidebar"] h3 {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-family: var(--sans);
    font-size: 0.8rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--teal);
}
[data-testid="stSidebar"] h3::after {
    content: "";
    flex: 1;
    height: 3px;
    border-radius: 2px;
    background: linear-gradient(90deg, var(--amber), transparent);
}
[data-testid="stSidebar"] hr { margin: 0.6rem 0; opacity: 0.5; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: var(--muted); }

/* Each control sits in its own small card */
[data-testid="stSidebar"] [data-testid="stSlider"],
[data-testid="stSidebar"] [data-testid="stCheckbox"] {
    background: #ffffff;
    border: 1px solid var(--line);
    border-left: 5px solid var(--teal);
    border-radius: 14px;
    padding: 0.75rem 0.95rem 0.85rem 0.95rem;
    box-shadow: 0 2px 8px rgba(15, 42, 67, 0.07);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stSidebar"] [data-testid="stCheckbox"] {
    border-left-color: var(--amber);
    padding: 0.7rem 0.95rem;
}
[data-testid="stSidebar"] [data-testid="stSlider"]:hover,
[data-testid="stSidebar"] [data-testid="stCheckbox"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(15, 42, 67, 0.13);
}
/* Shift Streamlit's default red controls toward the palette */
[data-testid="stSlider"] [data-baseweb="slider"] { filter: hue-rotate(172deg) saturate(0.9) brightness(0.82); }
[data-testid="stCheckbox"] [data-baseweb="checkbox"] { filter: hue-rotate(32deg) saturate(1.1); }

.side-brand {
    background: linear-gradient(120deg, #0f2a43 0%, #0f4c5c 60%, #0f766e 100%);
    border-bottom: 4px solid #f5b83d;
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 18px rgba(15, 42, 67, 0.20);
}
.side-brand-name { font-family: var(--serif); font-size: 1.4rem; font-weight: 700; color: #ffffff; }
.side-brand-sub { margin-top: 0.2rem; font-size: 0.76rem; letter-spacing: 0.1em; text-transform: uppercase; color: #ffd98a; }

/* ---------- Inputs and dropdowns (forced light, readable) ---------- */
[data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #b8c4d0;
    border-radius: 12px;
}
[data-baseweb="select"] * { color: var(--ink) !important; }
[data-baseweb="select"] svg { fill: var(--ink) !important; }
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [data-baseweb="menu"] { background: #ffffff !important; }
[data-baseweb="popover"] [role="option"] { background: #ffffff; color: var(--ink) !important; }
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [aria-selected="true"] { background: var(--teal-soft) !important; }

/* Chat input: clearly visible box, text, placeholder and send button */
[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 2px solid var(--teal-line) !important;
    border-radius: 18px !important;
    box-shadow: 0 6px 18px rgba(15, 42, 67, 0.09);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 4px rgba(20, 184, 166, 0.18);
}
[data-testid="stChatInput"] div { background: transparent !important; }
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    caret-color: var(--teal);
    font-size: 1rem;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #5b6b7c !important;
    -webkit-text-fill-color: #5b6b7c !important;
    opacity: 1 !important;
}
[data-testid="stChatInput"] button,
[data-testid="stChatInputSubmitButton"] {
    background: var(--teal) !important;
    color: #ffffff !important;
    border-radius: 12px !important;
    opacity: 1 !important;
}
[data-testid="stChatInput"] button:disabled { opacity: 0.7 !important; }
[data-testid="stChatInput"] button svg,
[data-testid="stChatInputSubmitButton"] svg { fill: #ffffff !important; color: #ffffff !important; }
[data-testid="stBottom"] > div { background: #f7f5f0; }

/* ---------- Question and answer containers ---------- */
[data-testid="stChatMessage"] {
    position: relative;
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 1.3rem 1.3rem 1.1rem 1.3rem;
    margin: 1rem 0 1.1rem 0;
    box-shadow: 0 8px 22px rgba(15, 42, 67, 0.08);
    animation: gharFade 0.45s ease-out both;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li { color: var(--ink); line-height: 1.7; font-size: 1rem; }
[data-testid="stChatMessage"] strong { color: #115e59; }

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: linear-gradient(180deg, #ecfaf7 0%, #ffffff 45%);
    border-left: 6px solid var(--teal);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])::before {
    content: "Answer";
    position: absolute;
    top: -11px;
    right: 18px;
    padding: 2px 12px;
    border-radius: 999px;
    background: var(--teal);
    color: #ffffff;
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(180deg, #fff6dc 0%, #ffffff 100%);
    border-left: 6px solid var(--amber);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])::before {
    content: "Your question";
    position: absolute;
    top: -11px;
    right: 18px;
    padding: 2px 12px;
    border-radius: 999px;
    background: #b45309;
    color: #ffffff;
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

/* ---------- Expanders and source passages ---------- */
[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(15, 42, 67, 0.05);
}
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary { background: #ffffff; border: none; }
[data-testid="stExpander"] summary:hover { background: var(--teal-soft); }
[data-testid="stExpander"] summary p { color: var(--navy); font-weight: 700; }
[data-testid="stExpander"] [data-testid="stCaptionContainer"] { color: var(--muted); }

/* ---------- Alerts (opaque pastel, dark text) ---------- */
[data-testid="stAlert"] {
    background: var(--sky-soft) !important;
    border: 1px solid #7dd3fc;
    border-left: 5px solid var(--sky);
    border-radius: 12px;
}
[data-testid="stAlert"] div { background: transparent !important; color: var(--ink); }
[data-testid="stAlert"] p { color: var(--ink) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background: #dcfce7 !important; border-color: #86efac; border-left-color: #16a34a;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    background: #fee2e2 !important; border-color: #fca5a5; border-left-color: #dc2626;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    background: #fef3c7 !important; border-color: #fcd34d; border-left-color: #f59e0b;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    background: var(--sky-soft) !important; border-color: #7dd3fc; border-left-color: var(--sky);
}

/* ---------- Key numbers at a glance ---------- */
.facts {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin: 0.6rem 0 1.4rem 0;
}
.fact {
    background: #ffffff;
    border: 1px solid var(--line);
    border-bottom: 4px solid var(--teal);
    border-radius: 16px;
    padding: 1rem 1.05rem;
    box-shadow: 0 3px 10px rgba(15, 42, 67, 0.07);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    animation: gharFade 0.6s ease-out both;
}
.fact:nth-child(2) { border-bottom-color: var(--amber); animation-delay: 0.06s; }
.fact:nth-child(3) { border-bottom-color: var(--sky); animation-delay: 0.12s; }
.fact:nth-child(4) { border-bottom-color: var(--terra); animation-delay: 0.18s; }
.fact:hover { transform: translateY(-4px); box-shadow: 0 14px 26px rgba(15, 42, 67, 0.13); }
.fact-icon { font-size: 1.5rem; }
.fact-num { font-family: var(--serif); font-size: 1.35rem; font-weight: 700; color: var(--navy); margin-top: 0.2rem; }
.fact-text { color: var(--muted); font-size: 0.85rem; line-height: 1.45; margin-top: 0.2rem; }
.fact-sec {
    display: inline-block;
    margin-top: 0.55rem;
    padding: 0.12rem 0.65rem;
    border-radius: 999px;
    background: var(--teal-soft);
    color: #115e59;
    font-size: 0.74rem;
    font-weight: 800;
    letter-spacing: 0.04em;
}

/* ---------- How GharAdhikar Works panel ---------- */
.flow-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.4rem;
    margin: 0.6rem 0 1rem 0;
}
.flow-col {
    --a: #0f766e; --as: #d9f5f0; --at: #115e59;
    background: #ffffff;
    border: 1px solid var(--line);
    border-top: 5px solid var(--a);
    border-radius: 18px;
    padding: 1.2rem 1.2rem 1.4rem 1.2rem;
    box-shadow: 0 4px 14px rgba(15, 42, 67, 0.07);
    animation: gharFade 0.6s ease-out both;
}
.flow-col.fc-2 { --a: #0369a1; --as: #e0f2fe; --at: #075985; animation-delay: 0.1s; }
.flow-label {
    display: inline-block;
    padding: 0.15rem 0.7rem;
    border-radius: 999px;
    background: var(--as);
    color: var(--at);
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}
.flow-heading { font-family: var(--serif); font-size: 1.22rem; font-weight: 700; color: var(--navy); margin: 0.5rem 0 1rem 0; }
.flow-step {
    display: flex;
    align-items: flex-start;
    gap: 0.8rem;
    background: #f8fafc;
    border: 1px solid var(--line);
    border-left: 5px solid var(--a);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.flow-step:hover { transform: translateX(4px); box-shadow: 0 8px 16px rgba(15, 42, 67, 0.10); }
.flow-num {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: center;
    width: 1.8rem;
    height: 1.8rem;
    border-radius: 50%;
    background: var(--a);
    color: #ffffff;
    font-size: 0.82rem;
    font-weight: 700;
}
.flow-title { font-weight: 700; font-size: 0.96rem; color: var(--ink); }
.flow-detail { margin-top: 0.15rem; font-size: 0.86rem; line-height: 1.5; color: var(--muted); overflow-wrap: anywhere; }
.flow-detail code { background: var(--as); color: var(--at); border-radius: 5px; padding: 0.05rem 0.35rem; font-size: 0.8rem; }
.flow-link { position: relative; width: 3px; height: 18px; margin: 0 0 6px 1.6rem; border-radius: 2px; background: var(--a); }
.flow-link::after {
    content: "";
    position: absolute;
    left: -4px;
    bottom: -6px;
    border-left: 5.5px solid transparent;
    border-right: 5.5px solid transparent;
    border-top: 7px solid var(--a);
}

.tools-row { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; margin: 0.6rem 0; }
.tools-label { margin-right: 0.3rem; font-size: 0.72rem; font-weight: 800; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); }
.chip {
    background: var(--teal-soft);
    border: 1px solid var(--teal-line);
    color: #115e59;
    border-radius: 999px;
    padding: 0.28rem 0.85rem;
    font-size: 0.84rem;
    font-weight: 700;
    transition: transform 0.2s ease;
}
.chip:hover { transform: translateY(-2px); }
.chip:nth-child(3n) { background: var(--sky-soft); border-color: #7dd3fc; color: #075985; }
.chip:nth-child(3n+1) { background: var(--amber-soft); border-color: #fcd34d; color: var(--amber-ink); }
.chip.src { background: var(--terra-soft); border-color: #fdba74; color: #9a3412; }
.flow-note { margin: 0.7rem 0 0.5rem 0; font-size: 0.88rem; line-height: 1.55; color: var(--muted); }

/* ---------- Footer ---------- */
.site-footer { text-align: center; color: var(--muted); font-size: 0.85rem; line-height: 1.6; }

/* ---------- Small screens ---------- */
@media (max-width: 1000px) {
    .facts { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 900px) {
    .flow-grid { grid-template-columns: 1fr; }
    .howto { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
    .block-container { padding: 1rem 1rem 3rem 1rem; }
    .hero { padding: 1.7rem 1.25rem 1.6rem 1.25rem; border-radius: 16px; min-height: 0; }
    .main-title { font-size: 2.2rem; }
    .hero-sub { font-size: 1rem; }
    .hero-house { display: none; }
    .law-card { min-height: auto; }
    .facts { grid-template-columns: 1fr; }
    button[role="tab"] { padding: 0.55rem 0.8rem !important; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# 4. HEADER
# ==================================================

if IMAGE_PATH.exists():
    st.image(str(IMAGE_PATH), use_container_width=True)
else:
    st.markdown(
        '<div class="hero">'
        '<div class="hero-text">'
        '<div class="hero-kicker">Model Tenancy Act, 2021</div>'
        '<div class="main-title">GharAdhikar</div>'
        '<div class="hero-sub">Model Tenancy Act Housing &amp; Rental Rights Advisor</div>'
        '<div class="hero-pills">'
        '<span class="pill gold">Ghar Adhikar means home rights</span>'
        '<span class="pill">Grounded in the Act</span>'
        '<span class="pill">Section citations</span>'
        "</div>"
        "</div>"
        '<div class="hero-house" aria-hidden="true">'
        '<div class="h-sun"></div><div class="h-roof"></div>'
        '<div class="h-body"><div class="h-win w1"></div><div class="h-win w2"></div>'
        '<div class="h-door"></div></div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="subtitle">'
    "Find clear, document-based information about housing and rental rights "
    "in the Model Tenancy Act, 2021"
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="howto">'
    '<div class="howto-step"><div class="howto-num">1</div><div>'
    '<div class="howto-title">Ask</div>'
    '<div class="howto-text">Pick a sample question or type your own in the chat box.</div>'
    "</div></div>"
    '<div class="howto-step"><div class="howto-num">2</div><div>'
    '<div class="howto-title">Read</div>'
    '<div class="howto-text">Get a plain-language answer with Section citations.</div>'
    "</div></div>"
    '<div class="howto-step"><div class="howto-num">3</div><div>'
    '<div class="howto-title">Check</div>'
    '<div class="howto-text">Open the source passages under the answer to see the Act text used.</div>'
    "</div></div>"
    "</div>",
    unsafe_allow_html=True,
)


# ==================================================
# 5. SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending_question = None


# ==================================================
# 6. SIDEBAR SETTINGS
# ==================================================

with st.sidebar:
    st.markdown(
        '<div class="side-brand">'
        '<div class="side-brand-name">GharAdhikar</div>'
        '<div class="side-brand-sub">Model Tenancy Act, 2021</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.header(":material/tune: Assistant Settings")

    if GEMINI_API_KEY:
        st.success("Gemini API key loaded from secrets", icon=":material/check_circle:")
    else:
        st.error(
            "Gemini API key is missing. Add GOOGLE_API_KEY to "
            ".streamlit/secrets.toml."
        )

    st.divider()
    st.subheader(":material/travel_explore: Retrieval Settings")

    use_query_rewriting = st.checkbox(
        "Enable query rewriting",
        value=True,
        help="Rephrases a question into a search-friendly query.",
    )

    fetch_k = st.slider(
        "Hybrid candidates",
        min_value=10,
        max_value=40,
        value=20,
        step=2,
        help="Number of passages first retrieved through hybrid search.",
    )

    rerank_top_n = st.slider(
        "Passages after reranking",
        min_value=5,
        max_value=20,
        value=10,
        help="How many top-ranked passages to keep after reranking.",
    )

    final_k = st.slider(
        "Final passages",
        min_value=2,
        max_value=10,
        value=5,
        help="Number of varied passages to send to Gemini.",
    )

    lambda_mult = st.slider(
        "Passage diversity",
        min_value=0.1,
        max_value=1.0,
        value=0.6,
        step=0.05,
        help="Higher values favor relevance; lower values favor diversity.",
    )

    show_sources = st.checkbox(
        "Show pipeline debug, quick-notes & sources",
        value=True,
    )

    st.divider()
    st.subheader(":material/forum: Chat Management")

    st.button(
        ":material/delete: Clear chat history",
        on_click=clear_chat,
        use_container_width=True,
    )

    st.divider()
    st.caption(
        "Powered by BAAI/bge-small-en-v1.5 + Qdrant/bm25 | "
        "ms-marco Cross-Encoder | MMR | Gemini"
    )

if not GEMINI_API_KEY:
    st.stop()


# ==================================================
# 7. MODEL TENANCY ACT QUICK REFERENCE
# ==================================================

TENANCY_SECTION_REFERENCE = {
    "Section 4": (
        "Chapter II: Tenancy",
        "Tenancy agreements must be in writing and jointly informed "
        "to the Rent Authority within two months. If the parties do not "
        "inform jointly in that period, they must inform separately "
        "within one month after it expires.",
    ),
    "Section 9": (
        "Chapter III: Rent",
        "Rent revision is governed by the tenancy agreement. The Act "
        "also describes rent changes connected with certain agreed "
        "improvements or structural alterations.",
    ),
    "Section 10": (
        "Chapter III: Rent",
        "The Rent Authority may decide a rent-revision dispute when "
        "the landlord or tenant applies.",
    ),
    "Section 11": (
        "Chapter III: Rent",
        "The security deposit limit is two months' rent for residential "
        "premises and six months' rent for non-residential premises.",
    ),
    "Section 15": (
        "Chapter IV: Rights and Obligations of Landlord and Tenant",
        "Covers repair and maintenance responsibilities, with further "
        "details in the Second Schedule.",
    ),
}


def detect_tenancy_provisions(query: str) -> str:
    """Find a referenced tenancy Act section and show its quick note."""
    notes = []
    seen = set()

    for match in re.finditer(
        r"\b(?:Section|Sec\.?|s\.?)\s*(\d+)\b",
        query,
        flags=re.IGNORECASE,
    ):
        section_key = f"Section {match.group(1)}"

        if section_key in TENANCY_SECTION_REFERENCE and section_key not in seen:
            seen.add(section_key)
            chapter, description = TENANCY_SECTION_REFERENCE[section_key]
            notes.append(
                f"- **{section_key} — {chapter}:** {description}"
            )

    return "\n".join(notes)


# ==================================================
# 8. LOAD QDRANT, EMBEDDINGS & RERANKER
# ==================================================

@st.cache_resource(
    show_spinner="Loading the tenancy database and retrieval models..."
)
def load_retrieval_models():
    if not QDRANT_PATH.exists():
        raise FileNotFoundError(
            f"Qdrant database folder not found at: {QDRANT_PATH}. "
            "Extract tenancy_qdrant.db.zip into the project folder."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    sparse_embeddings = FastEmbedSparse(
        model_name="Qdrant/bm25"
    )

    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    client = QdrantClient(
        path=str(QDRANT_PATH),
        read_only=True,
    )

    collection_names = [
        collection.name
        for collection in client.get_collections().collections
    ]

    if COLLECTION_NAME not in collection_names:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' was not found in the database. "
            f"Collections found: {collection_names}"
        )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )

    return vector_store, client, embeddings, reranker


try:
    vector_store, qdrant_client, embeddings, reranker = (
        load_retrieval_models()
    )
    st.sidebar.success(
        "Tenancy database and reranker loaded",
        icon=":material/check_circle:",
    )
except Exception as error:
    st.error(f"Database or model loading error: {error}")
    st.stop()


# ==================================================
# 9. GEMINI MODEL & QUERY REWRITER
# ==================================================

@st.cache_resource
def load_llm_and_rewriter(api_key):
    llm_instance = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key,
    )

    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a legal search query optimizer for the Model Tenancy "
                "Act, 2021. Rewrite the user's question into a concise, "
                "standalone, keyword-rich search query. Preserve the user's "
                "meaning and important details, including rent type, deposit "
                "amount, Chapter, Section or Schedule numbers, and time "
                "period. Do not add facts. If the question is unrelated "
                "to tenancy, return it unchanged. Output ONLY the rewritten "
                "search query.",
            ),
            ("human", "{question}"),
        ]
    )

    rewriter_chain = rewrite_prompt | llm_instance | StrOutputParser()
    return llm_instance, rewriter_chain


def response_to_text(response):
    """Convert a model response into plain text."""
    if isinstance(response, str):
        return response.strip()

    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text", ""))
            elif hasattr(item, "text"):
                parts.append(item.text)

        return "\n".join(part for part in parts if part).strip()

    return str(content).strip()


try:
    llm, rewrite_chain = load_llm_and_rewriter(GEMINI_API_KEY)
except Exception as error:
    st.error(f"Gemini initialization error: {error}")
    st.stop()


# ==================================================
# 10. ADVANCED RETRIEVAL PIPELINE
# ==================================================

def rewrite_query(question: str) -> str:
    try:
        rewritten = rewrite_chain.invoke({"question": question})
        rewritten_text = response_to_text(rewritten)
        return rewritten_text or question
    except Exception:
        return question


def rerank_docs(
    query: str,
    docs: List[Document],
    top_n: int = 10,
) -> List[Document]:
    if not docs:
        return []

    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(
        zip(scores, docs),
        key=lambda item: item[0],
        reverse=True,
    )

    return [doc for _, doc in ranked[:top_n]]


def apply_mmr(
    query: str,
    docs: List[Document],
    k: int = 5,
    lambda_mult: float = 0.6,
) -> List[Document]:
    """Pick relevant passages while reducing repeated information."""
    if not docs:
        return []

    if len(docs) <= k:
        return docs

    query_vector = np.array(
        embeddings.embed_query(query),
        dtype=np.float32,
    )

    document_vectors = np.array(
        embeddings.embed_documents(
            [doc.page_content for doc in docs]
        ),
        dtype=np.float32,
    )

    query_vector /= np.linalg.norm(query_vector) + 1e-10
    document_vectors /= (
        np.linalg.norm(document_vectors, axis=1, keepdims=True) + 1e-10
    )

    similarity_to_query = document_vectors @ query_vector
    selected_indices = [int(np.argmax(similarity_to_query))]
    candidate_indices = [
        index for index in range(len(docs))
        if index not in selected_indices
    ]

    while len(selected_indices) < k and candidate_indices:
        best_index = None
        best_score = float("-inf")

        for index in candidate_indices:
            redundancy = max(
                float(document_vectors[index] @ document_vectors[selected])
                for selected in selected_indices
            )

            score = (
                lambda_mult * float(similarity_to_query[index])
                - (1 - lambda_mult) * redundancy
            )

            if score > best_score:
                best_score = score
                best_index = index

        selected_indices.append(best_index)
        candidate_indices.remove(best_index)

    return [docs[index] for index in selected_indices]


def advanced_retrieve(
    question: str,
    do_rewrite: bool = True,
    fetch_k_val: int = 20,
    rerank_n: int = 10,
    final_k_val: int = 5,
    lambda_val: float = 0.6,
):
    provision_notes = detect_tenancy_provisions(question)

    # 1. Query rewriting
    search_query = rewrite_query(question) if do_rewrite else question

    # 2. Hybrid retrieval: dense + BM25, using the collection's RRF setup
    candidates = vector_store.similarity_search(
        query=search_query,
        k=fetch_k_val,
    )

    # 3. Cross-Encoder reranking
    reranked_docs = rerank_docs(
        search_query,
        candidates,
        top_n=min(rerank_n, len(candidates)),
    )

    # 4. MMR selects relevant, less repetitive passages
    final_docs = apply_mmr(
        search_query,
        reranked_docs,
        k=min(final_k_val, len(reranked_docs)),
        lambda_mult=lambda_val,
    )

    debug_info = {
        "rewritten_query": search_query,
        "hybrid_count": len(candidates),
        "rerank_count": len(reranked_docs),
        "mmr_count": len(final_docs),
    }

    return provision_notes, final_docs, debug_info


def format_docs(docs: List[Document]) -> str:
    formatted = []

    for index, doc in enumerate(docs, start=1):
        act_name = doc.metadata.get(
            "act_name",
            "Model Tenancy Act, 2021",
        )
        source_file = doc.metadata.get(
            "source_file",
            "Tenancy.pdf",
        )

        formatted.append(
            f"[Chunk {index} | Document: {act_name} | File: {source_file}]\n"
            f"{doc.page_content}"
        )

    return "\n\n---\n\n".join(formatted)


# ==================================================
# 11. ANSWER PROMPT
# ==================================================

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are an expert Housing and Rental Rights assistant for the Model Tenancy Act, 2021.

Answer the user's question strictly using ONLY the provided Statutory Reference Notes
and Retrieved Context.

STRICT CITATION RULES:
1. Every legal rule, timeline, deposit limit, or responsibility MUST include an inline
   citation such as [Model Tenancy Act, 2021, Chapter II, Section 4] or
   [Model Tenancy Act, 2021, Second Schedule]. Cite a Chapter, Section, or Schedule
   only when it appears in the provided notes or context.
2. Highlight exact statutory timelines (in days or months) and exact deposit limits
   (in months' rent) accurately when present in the context.
3. End every response with a 'Sources Cited' bullet list naming the document and the
   Chapter, Section, or Schedule numbers relied upon.
4. If the answer is not present in the provided context, or the question is outside the
   scope of the Model Tenancy Act, 2021, state:
   "I could not find that information in the provided Model Tenancy Act documents."
   Do not answer from outside knowledge.
5. Do not hallucinate or rely on outside assumptions. Use clear, simple bullet points.
   This assistant provides general information and is not a substitute for formal legal
   advice. The Model Tenancy Act is a model law; state or union territory rules and
   implementation may vary.
""",
        ),
        (
            "human",
            """
Detected Statutory Reference Notes:
{provision_notes}

Retrieved Model Tenancy Act Context:
{context}

User Question:
{question}
""",
        ),
    ]
)

answer_chain = answer_prompt | llm | StrOutputParser()


def generate_answer(question: str, docs: List[Document], provision_notes: str):
    if not docs:
        return "I could not find that information in the provided Model Tenancy Act documents."

    response = answer_chain.invoke(
        {
            "provision_notes": provision_notes or "None explicitly matched.",
            "context": format_docs(docs),
            "question": question,
        }
    )

    return response_to_text(response)


# ==================================================
# 12. MODEL TENANCY ACT OVERVIEW CARDS
# ==================================================

st.subheader(":material/account_balance: Model Tenancy Act, 2021 — Key Topics")

cards = [
    (
        "📝",
        "Written Tenancy Agreement",
        "Section 4 • Agreement information for the Rent Authority",
    ),
    (
        "💰",
        "Rent & Security Deposit",
        "Sections 9–11 • Rent revision, disputes, and deposit limits",
    ),
    (
        "🛠️",
        "Repairs & Responsibilities",
        "Section 15 and Second Schedule • Maintenance responsibilities",
    ),
]

columns = st.columns(3)

for number, (column, (icon, title, subtitle)) in enumerate(
    zip(columns, cards), start=1
):
    with column:
        st.markdown(
            f"""
            <div class="law-card card-{number}">
                <div class="law-icon">{icon}</div>
                <div class="law-title">{title}</div>
                <div class="law-sub">{subtitle}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()


# --------------------------------------------------
# Display-only helper for the "How GharAdhikar Works"
# panel. It only builds HTML text and touches no
# retrieval, model, or answer logic.
# --------------------------------------------------

def build_flow_html(steps) -> str:
    pieces = []

    for number, (title, detail) in enumerate(steps, start=1):
        pieces.append(
            '<div class="flow-step">'
            f'<div class="flow-num">{number}</div>'
            '<div class="flow-body">'
            f'<div class="flow-title">{title}</div>'
            f'<div class="flow-detail">{detail}</div>'
            "</div>"
            "</div>"
        )

        if number < len(steps):
            pieces.append('<div class="flow-link"></div>')

    return "".join(pieces)


# ==================================================
# 13. APPLICATION TABS
# ==================================================

chat_tab, lookup_tab, about_tab = st.tabs(
    [
        ":material/forum: Ask the Advisor",
        ":material/menu_book: Section Quick Lookup",
        ":material/info: About the Project",
    ]
)


# ==================================================
# 14. CHAT TAB
# ==================================================

with chat_tab:
    st.subheader(":material/forum: Ask a Housing or Rental Question")
    st.write(
        "Ask about tenancy agreements, rent revision, security deposits, "
        "repairs, or responsibilities described in the Act."
    )
    st.caption(
        ":material/info: General information only, not legal advice. "
        "The Act is a model law; state or union territory rules may vary."
    )

    st.markdown(":material/bolt: **Try a sample question:**")

    sample_questions = [
        "For a shop, can the landlord ask for an eight-month security deposit?",
        "After signing an agreement, how long do the landlord and tenant have to inform the Rent Authority?",
        "Who decides a dispute about rent revision?",
        "Who is responsible for changing tap washers?",
    ]

    sample_columns = st.columns(2)

    for index, sample_question in enumerate(sample_questions):
        with sample_columns[index % 2]:
            if st.button(
                sample_question,
                key=f"sample_{index}",
                use_container_width=True,
            ):
                st.session_state.pending_question = sample_question
                st.rerun()

    st.divider()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_query = st.chat_input(
        "Ask about tenancy agreements, rent, deposits, repairs, or Sections of the Model Tenancy Act, 2021..."
    )

    if st.session_state.pending_question:
        user_query = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_query:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_query,
            }
        )

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner(
                "Running Query Rewriting → Hybrid Search → Cross-Encoder Reranker → MMR → Grounded Answer..."
            ):
                try:
                    provision_notes, retrieved_docs, debug_info = advanced_retrieve(
                        user_query,
                        do_rewrite=use_query_rewriting,
                        fetch_k_val=fetch_k,
                        rerank_n=rerank_top_n,
                        final_k_val=final_k,
                        lambda_val=lambda_mult,
                    )

                    if show_sources and provision_notes:
                        provision_html = re.sub(
                            r"\*\*(.+?)\*\*",
                            r"<strong>\1</strong>",
                            provision_notes,
                        )
                        provision_html = re.sub(
                            r"^- ", "• ", provision_html, flags=re.MULTILINE
                        ).replace("\n", "<br>")

                        st.markdown(
                            '<div class="mapping-box"><strong>Matched Statutory Provisions:</strong>'
                            f"<br>{provision_html}</div>",
                            unsafe_allow_html=True,
                        )

                    answer = generate_answer(
                        user_query,
                        retrieved_docs,
                        provision_notes,
                    )

                    st.markdown(answer)

                    if show_sources:
                        with st.expander(":material/account_tree: Advanced RAG Pipeline Trace"):
                            st.markdown(
                                f"- **Rewritten Query:** `{debug_info['rewritten_query']}`\n"
                                f"- **Stage Flow:** Hybrid `{debug_info['hybrid_count']}` "
                                f"→ Reranker `{debug_info['rerank_count']}` "
                                f"→ MMR `{debug_info['mmr_count']}` final chunks"
                            )

                    if show_sources and retrieved_docs:
                        with st.expander(
                            f":material/find_in_page: View Final Source Passages ({len(retrieved_docs)} passages)"
                        ):
                            for index, doc in enumerate(retrieved_docs, start=1):
                                act = doc.metadata.get(
                                    "act_name",
                                    "Model Tenancy Act, 2021",
                                )
                                src = doc.metadata.get(
                                    "source_file",
                                    "Tenancy.pdf",
                                )

                                st.markdown(f"**[{index}] {act}**")
                                st.caption(f"Source File: `{src}`")
                                st.write(
                                    doc.page_content[:900]
                                    + ("..." if len(doc.page_content) > 900 else "")
                                )
                                st.divider()

                except Exception as error:
                    answer = "Something went wrong while processing your question."
                    st.error(f"Error: {error}")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )


# ==================================================
# 15. SECTION QUICK LOOKUP TAB
# ==================================================

with lookup_tab:
    st.subheader(":material/menu_book: Model Tenancy Act Section Quick Lookup")
    st.write(
        "Choose a section to see a short guide, or retrieve passages "
        "from the Act."
    )

    # Display-only key numbers; every value comes from the quick reference above
    key_facts = [
        (
            "📝",
            "2 months",
            "To jointly inform the Rent Authority about a tenancy agreement",
            "Section 4",
        ),
        (
            "💰",
            "2 / 6 months' rent",
            "Security deposit limit: residential / non-residential premises",
            "Section 11",
        ),
        (
            "⚖️",
            "Rent Authority",
            "May decide a rent-revision dispute when a party applies",
            "Section 10",
        ),
        (
            "🛠️",
            "Second Schedule",
            "Further details on repair and maintenance responsibilities",
            "Section 15",
        ),
    ]

    st.markdown(
        '<div class="facts">'
        + "".join(
            '<div class="fact">'
            f'<div class="fact-icon">{fact_icon}</div>'
            f'<div class="fact-num">{fact_value}</div>'
            f'<div class="fact-text">{fact_text}</div>'
            f'<span class="fact-sec">{fact_section}</span>'
            "</div>"
            for fact_icon, fact_value, fact_text, fact_section in key_facts
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    selected_section = st.selectbox(
        "Select a section",
        options=list(TENANCY_SECTION_REFERENCE.keys()),
        format_func=lambda key: (
            f"{key} — {TENANCY_SECTION_REFERENCE[key][0]}"
        ),
    )

    if selected_section:
        chapter, summary = TENANCY_SECTION_REFERENCE[selected_section]
        st.info(f"**{selected_section} — {chapter}**\n\n{summary}")

        if st.button(
            f":material/search: Retrieve passages for {selected_section}"
        ):
            with st.spinner(f"Fetching passages for {selected_section}..."):
                lookup_query = (
                    f"Explain {selected_section} of the "
                    "Model Tenancy Act, 2021 in detail"
                )

                _, section_docs, _ = advanced_retrieve(
                    lookup_query,
                    do_rewrite=False,
                    fetch_k_val=15,
                    rerank_n=8,
                    final_k_val=3,
                    lambda_val=0.6,
                )

                if not section_docs:
                    st.warning(
                        "No matching passages were retrieved. "
                        "Try asking about the section in the chat tab."
                    )
                else:
                    for index, doc in enumerate(section_docs, start=1):
                        st.markdown(
                            f"**Passage {index}** "
                            f"(`{doc.metadata.get('source_file', 'Tenancy.pdf')}`)"
                        )
                        st.write(doc.page_content)
                        st.divider()


# ==================================================
# 16. ABOUT TAB
# ==================================================

with about_tab:
    # ---------- Display-only workflow panel ----------
    st.subheader(":material/account_tree: How GharAdhikar Works")
    st.write(
        "An overview of how the Act information is prepared and how each "
        "question is answered. Numbers shown are the app's default settings; "
        "the sidebar sliders can change them."
    )

    prepare_steps = [
        (
            "Source document",
            "Model Tenancy Act, 2021 (PDF)",
        ),
        (
            "Text extraction",
            "Text is extracted from the PDF using <code>Docling</code>",
        ),
        (
            "Text splitting",
            "The extracted text is split into chunks",
        ),
        (
            "Embeddings",
            "Dense embeddings: <code>BAAI/bge-small-en-v1.5</code><br>"
            "Sparse BM25 vectors: <code>Qdrant/bm25</code>",
        ),
        (
            "Qdrant storage",
            "Stored in the local Qdrant collection "
            f"<code>{COLLECTION_NAME}</code>",
        ),
    ]

    answer_steps = [
        (
            "User question",
            "Typed in the chat box or chosen from a sample question",
        ),
        (
            "Query rewriting",
            "Gemini rewrites the question into a search query "
            "(optional; on by default in the sidebar)",
        ),
        (
            "Hybrid retrieval",
            "Dense and BM25 search combined with RRF, "
            "up to 20 candidates",
        ),
        (
            "Cross-Encoder reranking",
            "<code>cross-encoder/ms-marco-MiniLM-L-6-v2</code> "
            "keeps the top 10",
        ),
        (
            "MMR selection",
            "Selects the final 5 passages, balancing relevance "
            "and variety",
        ),
        (
            "Grounded answer",
            "Gemini answers only from the retrieved Act passages, with inline "
            "Chapter/Section citations and a Sources Cited list. It declines "
            "when the passages do not cover the question",
        ),
    ]

    st.markdown(
        '<div class="flow-grid">'
        '<div class="flow-col fc-1">'
        '<div class="flow-label">Part 1</div>'
        '<div class="flow-heading">Preparing the Act information</div>'
        f"{build_flow_html(prepare_steps)}"
        "</div>"
        '<div class="flow-col fc-2">'
        '<div class="flow-label">Part 2</div>'
        '<div class="flow-heading">Answering a user\'s question</div>'
        f"{build_flow_html(answer_steps)}"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="tools-row">'
        '<span class="tools-label">Source</span>'
        '<span class="chip src">Model Tenancy Act, 2021 (PDF)</span>'
        "</div>"
        '<div class="tools-row">'
        '<span class="tools-label">Tools</span>'
        '<span class="chip">Docling</span>'
        '<span class="chip">Qdrant</span>'
        '<span class="chip">Hugging Face embeddings</span>'
        '<span class="chip">Cross-Encoder reranking</span>'
        '<span class="chip">MMR</span>'
        '<span class="chip">Gemini</span>'
        '<span class="chip">Streamlit</span>'
        "</div>"
        '<div class="tools-row">'
        '<span class="tools-label">Level-up features</span>'
        '<span class="chip">Query rewriting</span>'
        '<span class="chip">Hybrid dense + BM25 search</span>'
        '<span class="chip">Cross-Encoder reranking</span>'
        '<span class="chip">MMR diversity</span>'
        '<span class="chip">Section quick lookup</span>'
        '<span class="chip">Source passages shown</span>'
        "</div>"
        '<div class="flow-note">'
        "Part 1 is prepared before the app runs; the app opens the stored "
        "collection in read-only mode. If a question names one of the "
        "sections listed in the Section Quick Lookup tab, a short reference "
        "note for that section is also passed to Gemini."
        "</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    # ---------- Existing About content ----------
    st.subheader("Understanding the Model Tenancy Act, 2021")

    topic_details = [
        (
            "📝 Tenancy agreement — Section 4",
            "The Act describes written tenancy agreements and how the "
            "landlord and tenant inform the Rent Authority.",
        ),
        (
            "💰 Rent revision — Sections 9 and 10",
            "The Act describes how rent revision is handled under the "
            "agreement and how the Rent Authority may help resolve a dispute.",
        ),
        (
            "🏠 Security deposit — Section 11",
            "The Act sets different maximum security deposits for "
            "residential and non-residential premises.",
        ),
        (
            "🛠️ Repair and maintenance — Section 15",
            "The Act and its Second Schedule describe repair and "
            "maintenance responsibilities.",
        ),
    ]

    for title, description in topic_details:
        with st.expander(title):
            st.write(description)

    st.info(
        "This advisor answers from the Model Tenancy Act, 2021 passages "
        "stored in the project database. The Act is a model law; state or "
        "union territory rules and implementation may vary."
    )


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div class="site-footer">
        GharAdhikar — Model Tenancy Act, 2021 Housing & Rental Rights Advisor
        <br>
        Built using Streamlit, LangChain, Qdrant Hybrid Search,
        Cross-Encoder Reranking, MMR, and Gemini
    </div>
    """,
    unsafe_allow_html=True,
)