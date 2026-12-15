"""Visual identity for UniGuide AI: colours, logo and the app-wide CSS."""

from __future__ import annotations

import streamlit as st

# Midnight navy, indigo and violet palette.
COLORS = {
    "bg": "#0A0F1F",
    "panel": "#111833",
    "panel_2": "#161F40",
    "border": "rgba(148, 163, 255, 0.14)",
    "text": "#E7EAF6",
    "muted": "#9AA3C7",
    "faint": "#6B739A",
    "indigo": "#6366F1",
    "violet": "#8B5CF6",
    "accent": "#7C6CF6",
    "cyan": "#38BDF8",
    "green": "#34D399",
    "amber": "#FBBF24",
    "red": "#F87171",
}

# Chart colours (one per series, fixed so a method keeps its colour everywhere).
SERIES_COLORS = {
    "tfidf": "#818CF8",
    "bm25": "#38BDF8",
    "dense": "#F472B6",
    "hybrid": "#A78BFA",
    "baseline": "#38BDF8",
    "agentic": "#A78BFA",
}

LOGO_SVG = """
<svg width="{size}" height="{size}" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="UniGuide AI logo">
  <defs>
    <linearGradient id="ug-g" x1="0" y1="0" x2="48" y2="48" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#6366F1"/><stop offset="0.55" stop-color="#8B5CF6"/><stop offset="1" stop-color="#C084FC"/>
    </linearGradient>
  </defs>
  <rect x="1" y="1" width="46" height="46" rx="14" fill="url(#ug-g)"/>
  <path d="M24 12 L39 19 L24 26 L9 19 Z" fill="#FFFFFF" fill-opacity="0.95"/>
  <path d="M15 22.5 V29 C15 32 19 34.5 24 34.5 C29 34.5 33 32 33 29 V22.5 L24 26.8 Z" fill="#FFFFFF" fill-opacity="0.75"/>
  <path d="M37 20 V28" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/>
  <circle cx="37" cy="29.5" r="1.9" fill="#FFFFFF"/>
  <path d="M36 8.5 L37.1 11 L39.6 12.1 L37.1 13.2 L36 15.7 L34.9 13.2 L32.4 12.1 L34.9 11 Z" fill="#FDE68A"/>
</svg>
"""


def logo(size: int = 40) -> str:
    return LOGO_SVG.format(size=size)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --ug-bg: #0A0F1F; --ug-panel: #111833; --ug-panel-2: #161F40;
  --ug-border: rgba(148,163,255,0.14); --ug-border-strong: rgba(148,163,255,0.28);
  --ug-text: #E7EAF6; --ug-muted: #9AA3C7; --ug-faint: #6B739A;
  --ug-indigo: #6366F1; --ug-violet: #8B5CF6; --ug-cyan: #38BDF8;
  --ug-green: #34D399; --ug-amber: #FBBF24; --ug-red: #F87171;
  --ug-grad: linear-gradient(135deg, #6366F1 0%, #8B5CF6 55%, #C084FC 100%);
  --ug-radius: 16px;
}

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
code, pre, .ug-mono { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }

/* App background: midnight navy with soft indigo and violet glows. */
.stApp {
  background:
    radial-gradient(1100px 600px at 85% -10%, rgba(139,92,246,0.16), transparent 60%),
    radial-gradient(900px 500px at -10% 20%, rgba(99,102,241,0.13), transparent 60%),
    radial-gradient(700px 500px at 50% 120%, rgba(56,189,248,0.06), transparent 60%),
    var(--ug-bg);
  color: var(--ug-text);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container {
  padding-top: 2.2rem; padding-bottom: 7rem; max-width: 1180px;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(17,24,51,0.98) 0%, rgba(10,15,31,0.98) 100%);
  border-right: 1px solid var(--ug-border);
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: 0.6rem; }
.ug-brand { display:flex; align-items:center; gap:12px; padding: 4px 2px 14px 2px; }
.ug-brand-name { font-weight: 800; font-size: 1.22rem; letter-spacing: -0.02em; color: var(--ug-text); line-height:1.1; }
.ug-brand-name span { background: var(--ug-grad); -webkit-background-clip: text; background-clip: text; color: transparent; }
.ug-brand-tag { font-size: 0.72rem; color: var(--ug-muted); letter-spacing: 0.02em; }
.ug-side-label { font-size: 0.68rem; font-weight: 700; color: var(--ug-faint); text-transform: uppercase;
  letter-spacing: 0.12em; margin: 18px 0 6px 2px; }
[data-testid="stSidebar"] .stButton button {
  width: 100%; justify-content: flex-start; text-align: left;
  background: transparent; border: 1px solid transparent; color: var(--ug-muted);
  border-radius: 12px; padding: 0.5rem 0.75rem; font-weight: 500; transition: all .18s ease;
}
[data-testid="stSidebar"] .stButton button:hover {
  background: rgba(124,108,246,0.10); color: var(--ug-text); border-color: var(--ug-border);
}
[data-testid="stSidebar"] .stButton button[kind="primary"] {
  background: linear-gradient(135deg, rgba(99,102,241,0.28), rgba(139,92,246,0.22));
  color: #FFFFFF; border: 1px solid rgba(139,92,246,0.45);
  box-shadow: 0 6px 20px -10px rgba(139,92,246,0.8);
}
.ug-side-footer { font-size: 0.72rem; color: var(--ug-faint); margin-top: 18px; line-height: 1.5; }

/* Buttons in the main area */
.stButton > button, .stDownloadButton > button {
  border-radius: 12px; font-weight: 600; transition: transform .15s ease, box-shadow .2s ease, border-color .2s;
}
.stButton > button[kind="primary"] {
  background: var(--ug-grad); border: none; color: white;
  box-shadow: 0 10px 30px -12px rgba(139,92,246,0.9);
}
.stButton > button:hover { transform: translateY(-1px); }

/* Suggested question cards (secondary buttons in the main area) */
[data-testid="stMainBlockContainer"] .stButton button[kind="secondary"] {
  background: rgba(22,31,64,0.72); border: 1px solid var(--ug-border); color: var(--ug-text);
  text-align: left; justify-content: flex-start; min-height: 64px; padding: 0.8rem 1rem;
  font-weight: 500; line-height: 1.35; white-space: normal; backdrop-filter: blur(6px);
}
[data-testid="stMainBlockContainer"] .stButton button[kind="secondary"]:hover {
  border-color: rgba(139,92,246,0.55); background: rgba(30,38,80,0.9);
  box-shadow: 0 12px 30px -18px rgba(139,92,246,0.9);
}

/* Button labels: left-aligned in the sidebar, wrapped on suggestion cards */
[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; width: 100%; }
[data-testid="stSidebar"] .stButton button [data-testid="stMarkdownContainer"] p { text-align: left; }
[data-testid="stMainBlockContainer"] .stButton [data-testid="stTooltipHoverTarget"],
[data-testid="stMainBlockContainer"] .stButton [data-testid="stTooltipIcon"] { width: 100%; }
[data-testid="stMainBlockContainer"] .stButton button[kind="secondary"] { width: 100%; }
[data-testid="stMainBlockContainer"] .stButton button[kind="secondary"] > div { justify-content: flex-start; width: 100%; }
[data-testid="stMainBlockContainer"] .stButton button[kind="secondary"] [data-testid="stMarkdownContainer"],
[data-testid="stMainBlockContainer"] .stButton button[kind="secondary"] [data-testid="stMarkdownContainer"] p {
  white-space: normal; overflow: visible; text-overflow: clip; text-align: left;
}

/* Hero */
.ug-hero { text-align: center; padding: 3.2rem 1rem 1.6rem 1rem; animation: ug-fade-up .6s ease both; }
.ug-hero-logo { display:inline-block; filter: drop-shadow(0 18px 40px rgba(139,92,246,0.55)); animation: ug-float 6s ease-in-out infinite; }
.ug-hero h1 { font-size: 2.7rem; font-weight: 800; letter-spacing: -0.035em; margin: 18px 0 6px 0; line-height: 1.1; color: var(--ug-text); }
.ug-hero h1 span { background: var(--ug-grad); -webkit-background-clip: text; background-clip: text; color: transparent; }
.ug-hero p { color: var(--ug-muted); font-size: 1.05rem; max-width: 640px; margin: 0 auto; }
.ug-pill-row { display:flex; gap:8px; justify-content:center; flex-wrap:wrap; margin-top: 18px; }
.ug-pill { display:inline-flex; align-items:center; gap:6px; font-size: 0.76rem; color: var(--ug-muted);
  border: 1px solid var(--ug-border); background: rgba(17,24,51,0.6); border-radius: 999px; padding: 5px 12px; }
.ug-pill b { color: var(--ug-text); font-weight: 600; }
.ug-dot { width:7px; height:7px; border-radius:50%; display:inline-block; }
.ug-section-title { font-size: 0.74rem; font-weight: 700; color: var(--ug-faint); text-transform: uppercase;
  letter-spacing: 0.12em; margin: 1.4rem 0 0.6rem 0; }

/* Page header */
.ug-page-head { margin: 0 0 1.4rem 0; animation: ug-fade-up .45s ease both; }
.ug-eyebrow { display:inline-flex; align-items:center; gap:8px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em;
  text-transform: uppercase; color: #C4B5FD; background: rgba(139,92,246,0.12); border: 1px solid rgba(139,92,246,0.3);
  padding: 4px 10px; border-radius: 999px; }
.ug-page-head h1 { font-size: 2.1rem; font-weight: 800; letter-spacing: -0.03em; margin: 12px 0 6px 0; color: var(--ug-text); }
.ug-page-head p { color: var(--ug-muted); margin: 0; max-width: 820px; font-size: 1rem; }

/* Cards */
.ug-card { background: linear-gradient(180deg, rgba(22,31,64,0.78), rgba(17,24,51,0.78));
  border: 1px solid var(--ug-border); border-radius: var(--ug-radius); padding: 18px 20px;
  box-shadow: 0 18px 40px -30px rgba(0,0,0,0.9); animation: ug-fade-up .45s ease both; }
.ug-card h3 { margin: 0 0 6px 0; font-size: 1.02rem; font-weight: 700; color: var(--ug-text); }
.ug-card p, .ug-card li { color: var(--ug-muted); font-size: 0.92rem; line-height: 1.55; }
.ug-card ul { padding-left: 1.1rem; margin: 6px 0 0 0; }
.ug-grid { display:grid; gap: 14px; }
.ug-grid.c2 { grid-template-columns: repeat(2, minmax(0,1fr)); }
.ug-grid.c3 { grid-template-columns: repeat(3, minmax(0,1fr)); }
.ug-grid.c4 { grid-template-columns: repeat(4, minmax(0,1fr)); }
@media (max-width: 900px) { .ug-grid.c3, .ug-grid.c4 { grid-template-columns: repeat(2, minmax(0,1fr)); } }
@media (max-width: 600px) { .ug-grid.c2, .ug-grid.c3, .ug-grid.c4 { grid-template-columns: 1fr; } .ug-hero h1 { font-size: 2rem; } }

/* KPI cards */
.ug-kpi { position: relative; overflow: hidden; }
.ug-kpi::before { content:""; position:absolute; inset:0 0 auto 0; height:3px; background: var(--ug-grad); opacity:.85; }
.ug-kpi-label { font-size: 0.74rem; color: var(--ug-muted); font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; }
.ug-kpi-value { font-size: 1.9rem; font-weight: 800; letter-spacing: -0.03em; color: var(--ug-text); margin-top: 6px; line-height: 1.1; }
.ug-kpi-sub { font-size: 0.8rem; color: var(--ug-faint); margin-top: 6px; }
.ug-kpi-sub b { color: #C4B5FD; font-weight: 600; }

/* Badges */
.ug-badge { display:inline-flex; align-items:center; gap:6px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.02em;
  padding: 3px 10px; border-radius: 999px; border: 1px solid; white-space: nowrap; }
.ug-badge.ok { color:#6EE7B7; background: rgba(52,211,153,0.10); border-color: rgba(52,211,153,0.35); }
.ug-badge.info { color:#7DD3FC; background: rgba(56,189,248,0.10); border-color: rgba(56,189,248,0.35); }
.ug-badge.warn { color:#FCD34D; background: rgba(251,191,36,0.10); border-color: rgba(251,191,36,0.35); }
.ug-badge.err { color:#FCA5A5; background: rgba(248,113,113,0.10); border-color: rgba(248,113,113,0.35); }
.ug-badge.violet { color:#C4B5FD; background: rgba(139,92,246,0.12); border-color: rgba(139,92,246,0.4); }
.ug-badge.cyan { color:#7DD3FC; background: rgba(56,189,248,0.10); border-color: rgba(56,189,248,0.35); }

/* Chat */
[data-testid="stChatMessage"] { background: transparent; padding: 0.4rem 0; gap: 14px; animation: ug-fade-up .35s ease both; }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] { border-radius: 10px; }
.ug-user-bubble { display:inline-block; background: linear-gradient(135deg, rgba(99,102,241,0.26), rgba(139,92,246,0.22));
  border: 1px solid rgba(139,92,246,0.35); border-radius: 18px 18px 4px 18px; padding: 10px 16px; color: var(--ug-text);
  font-size: 0.98rem; line-height: 1.55; }
.ug-answer-head { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom: 8px; }
.ug-answer { font-size: 1rem; line-height: 1.7; color: var(--ug-text); }
.ug-cite-ref { display:inline-flex; align-items:center; justify-content:center; min-width: 22px; height: 18px; padding: 0 5px;
  font-size: 0.68rem; font-weight: 700; color: #DDD6FE; background: rgba(139,92,246,0.22); border: 1px solid rgba(139,92,246,0.45);
  border-radius: 6px; margin: 0 2px; vertical-align: 2px; }
[data-testid="stChatInput"] { border-radius: 18px; }
[data-testid="stChatInput"] textarea { font-size: 1rem; }
[data-testid="stBottomBlockContainer"], [data-testid="stBottom"] > div { background: transparent; }
[data-testid="stBottom"] { background: linear-gradient(180deg, rgba(10,15,31,0), rgba(10,15,31,0.92) 35%); }

/* Stats chips */
.ug-stats { display:flex; flex-wrap:wrap; gap:8px; margin: 14px 0 4px 0; }
.ug-stat { display:flex; flex-direction:column; min-width: 104px; padding: 8px 12px; border-radius: 12px;
  background: rgba(17,24,51,0.7); border: 1px solid var(--ug-border); }
.ug-stat-v { font-size: 1.02rem; font-weight: 700; color: var(--ug-text); }
.ug-stat-l { font-size: 0.68rem; color: var(--ug-faint); text-transform: uppercase; letter-spacing: 0.08em; margin-top: 2px; }

/* Citation cards */
.ug-cites { display:grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 10px; margin-top: 10px; }
.ug-cite { background: rgba(17,24,51,0.78); border: 1px solid var(--ug-border); border-radius: 14px; padding: 12px 14px;
  transition: border-color .2s ease, transform .2s ease; }
.ug-cite:hover { border-color: rgba(139,92,246,0.5); transform: translateY(-1px); }
.ug-cite-top { display:flex; align-items:center; gap:10px; }
.ug-cite-num { flex: none; width: 28px; height: 28px; border-radius: 9px; background: var(--ug-grad); color: white;
  font-weight: 800; font-size: 0.78rem; display:flex; align-items:center; justify-content:center; }
.ug-cite-title { font-weight: 600; font-size: 0.88rem; color: var(--ug-text); line-height: 1.25; }
.ug-cite-meta { font-size: 0.74rem; color: var(--ug-muted); margin-top: 2px; }
.ug-cite details { margin-top: 8px; }
.ug-cite summary { cursor: pointer; font-size: 0.78rem; color: #C4B5FD; font-weight: 600; list-style: none; }
.ug-cite summary::-webkit-details-marker { display:none; }
.ug-cite summary::before { content: "▸ "; }
.ug-cite details[open] summary::before { content: "▾ "; }
.ug-cite blockquote { margin: 8px 0 0 0; padding: 8px 10px; border-left: 3px solid #8B5CF6; background: rgba(10,15,31,0.6);
  border-radius: 0 10px 10px 0; color: #CBD2EE; font-size: 0.84rem; line-height: 1.55; }

/* Agent timeline */
.ug-timeline { position: relative; margin: 6px 0 2px 0; padding-left: 4px; }
.ug-step { position: relative; display:flex; gap: 14px; padding: 0 0 14px 0; animation: ug-fade-up .35s ease both; }
.ug-step:not(:last-child)::after { content:""; position:absolute; left: 15px; top: 34px; bottom: 0; width: 2px;
  background: linear-gradient(180deg, rgba(139,92,246,0.55), rgba(99,102,241,0.12)); }
.ug-step-icon { flex:none; width: 32px; height: 32px; border-radius: 10px; display:flex; align-items:center; justify-content:center;
  font-size: 0.95rem; background: rgba(139,92,246,0.16); border: 1px solid rgba(139,92,246,0.42); }
.ug-step.ok .ug-step-icon { background: rgba(52,211,153,0.12); border-color: rgba(52,211,153,0.42); }
.ug-step.warn .ug-step-icon { background: rgba(251,191,36,0.12); border-color: rgba(251,191,36,0.42); }
.ug-step.err .ug-step-icon { background: rgba(248,113,113,0.12); border-color: rgba(248,113,113,0.42); }
.ug-step-body { padding-top: 2px; min-width: 0; }
.ug-step-title { font-weight: 650; font-size: 0.9rem; color: var(--ug-text); }
.ug-step-title small { color: var(--ug-faint); font-weight: 500; margin-left: 6px; }
.ug-step-detail { font-size: 0.8rem; color: var(--ug-muted); margin-top: 2px; line-height: 1.5; word-break: break-word; }
.ug-step-detail code { font-size: 0.76rem; background: rgba(10,15,31,0.7); padding: 1px 6px; border-radius: 6px; color: #DDD6FE; }

/* Loading */
.ug-loading { display:flex; align-items:center; gap: 14px; padding: 12px 16px; border-radius: 14px;
  background: linear-gradient(90deg, rgba(22,31,64,0.6), rgba(40,30,90,0.55), rgba(22,31,64,0.6));
  background-size: 200% 100%; animation: ug-shimmer 2.2s linear infinite; border: 1px solid var(--ug-border); }
.ug-orb { width: 22px; height: 22px; border-radius: 50%; background: var(--ug-grad); box-shadow: 0 0 22px rgba(139,92,246,0.9);
  animation: ug-pulse 1.4s ease-in-out infinite; flex: none; }
.ug-loading-title { font-weight: 600; color: var(--ug-text); font-size: 0.92rem; }
.ug-loading-steps { font-size: 0.8rem; color: var(--ug-muted); }
.ug-typing span { display:inline-block; width:6px; height:6px; margin-right:3px; border-radius:50%; background:#C4B5FD; animation: ug-bounce 1.2s infinite; }
.ug-typing span:nth-child(2) { animation-delay: .15s; } .ug-typing span:nth-child(3) { animation-delay: .3s; }

/* Notices */
.ug-notice { display:flex; gap: 12px; align-items:flex-start; border-radius: 14px; padding: 12px 16px; border: 1px solid; margin: 6px 0; }
.ug-notice .ug-n-icon { font-size: 1.1rem; line-height: 1.3; }
.ug-notice .ug-n-title { font-weight: 700; font-size: 0.92rem; }
.ug-notice .ug-n-text { font-size: 0.86rem; color: var(--ug-muted); margin-top: 2px; line-height: 1.5; }
.ug-notice.err { background: rgba(248,113,113,0.08); border-color: rgba(248,113,113,0.35); }
.ug-notice.err .ug-n-title { color:#FCA5A5; }
.ug-notice.warn { background: rgba(251,191,36,0.07); border-color: rgba(251,191,36,0.32); }
.ug-notice.warn .ug-n-title { color:#FCD34D; }
.ug-notice.info { background: rgba(56,189,248,0.07); border-color: rgba(56,189,248,0.32); }
.ug-notice.info .ug-n-title { color:#7DD3FC; }

/* Architecture flow */
.ug-flow { display:flex; align-items:stretch; gap: 0; flex-wrap: wrap; }
.ug-flow-node { flex: 1 1 140px; min-width: 130px; background: rgba(17,24,51,0.82); border: 1px solid var(--ug-border);
  border-radius: 14px; padding: 12px 14px; position: relative; }
.ug-flow-node .n-k { font-size: 0.66rem; color: #C4B5FD; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
.ug-flow-node .n-t { font-weight: 700; color: var(--ug-text); font-size: 0.92rem; margin-top: 4px; }
.ug-flow-node .n-d { font-size: 0.78rem; color: var(--ug-muted); margin-top: 4px; line-height: 1.45; }
.ug-flow-arrow { flex: 0 0 26px; display:flex; align-items:center; justify-content:center; color: #8B5CF6; font-size: 1.1rem; }
.ug-flow-node.hl { border-color: rgba(139,92,246,0.6); box-shadow: 0 0 0 1px rgba(139,92,246,0.25), 0 18px 40px -24px rgba(139,92,246,0.8); }
@media (max-width: 900px) { .ug-flow-arrow { transform: rotate(90deg); flex-basis: 100%; height: 22px; } }

/* Tables and tabs */
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid var(--ug-border); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--ug-border); }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 8px 16px; font-weight: 600; }
[data-testid="stExpander"] { border: 1px solid var(--ug-border); border-radius: 14px; background: rgba(17,24,51,0.55); }
[data-testid="stExpander"] summary { font-weight: 600; }
hr { border-color: var(--ug-border); }

@keyframes ug-fade-up { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes ug-float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
@keyframes ug-shimmer { from { background-position: 200% 0; } to { background-position: -200% 0; } }
@keyframes ug-pulse { 0%,100% { transform: scale(0.85); opacity: .8; } 50% { transform: scale(1.1); opacity: 1; } }
@keyframes ug-bounce { 0%,80%,100% { transform: translateY(0); opacity:.5; } 40% { transform: translateY(-5px); opacity:1; } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


def inject() -> None:
    """Add the app-wide CSS. Called once per script run, before anything else is drawn."""
    st.markdown(CSS, unsafe_allow_html=True)
