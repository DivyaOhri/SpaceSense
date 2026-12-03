"""
SpaceSense - interactive interface (Streamlit), light theme.

Place in the project root (C:\\Projects\\SpaceSense\\app.py) and run:
    streamlit run app.py

Drives the existing pipeline through its CLI scripts
(src/retrieval.py, src/generate.py, src/render.py).
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RUNS = ROOT / "outputs" / "runs"
SCHEMATICS = ROOT / "outputs" / "schematics"
RUNS.mkdir(parents=True, exist_ok=True)
SCHEMATICS.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------ .env (robust loader)
def load_env_file(path: Path):
    """Read KEY=VALUE lines from .env, tolerating UTF-8 / UTF-8-BOM / UTF-16."""
    if not path.exists():
        return
    raw = path.read_bytes()
    text = ""
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeError:
            continue
    for line in text.replace("\x00", "").splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        # override empty values already present in the environment
        if key and val and not os.environ.get(key):
            os.environ[key] = val


load_env_file(ROOT / ".env")

# ---------------------------------------------------------------- constants
BLUE, GREEN, YELLOW, RED = "#2f7bf5", "#2e9e5b", "#f5b82e", "#e5484d"

EXAMPLES = [
    "3 bedroom plan with kitchen near entrance",
    "2 bedroom compact apartment with balcony",
    "4 bedroom house with 2 bathrooms and a garden",
    "1 bedroom studio with open living area",
]

ROOM_COLORS = {
    "bedroom": "#bcd9ff", "living": "#ffe8a3", "kitchen": "#ffc2c0",
    "bathroom": "#bfeacb", "balcony": "#dccff5", "garden": "#d4f0a8",
    "storage": "#e3e8eb", "entrance": "#ffd9b0", "dining": "#fff3c2",
}
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}

STEP_DEFS = [
    ("retrieve", "Retrieve", "Find similar layouts in ChromaDB", BLUE),
    ("generate", "Generate & validate", "LLM drafts JSON, retries on errors", YELLOW),
    ("render", "Render", "Draw the floor plan schematic", GREEN),
]

CSS = """
.stApp { background: linear-gradient(180deg,#ffffff 0%,#f4faf6 100%); }
.block-container { padding-top: 2rem; max-width: 1200px; }
section[data-testid="stSidebar"] { background:#f3f8f4; border-right:1px solid #e1ece4; }

.hero { background:#fff; border:1px solid #e6efe9; border-radius:18px;
        padding:1.4rem 1.8rem 1.2rem; margin-bottom:1.1rem;
        box-shadow:0 4px 18px rgba(46,158,91,.08); position:relative; overflow:hidden; }
.hero .bar { position:absolute; top:0; left:0; right:0; height:6px;
        background:linear-gradient(90deg,#2f7bf5 0%,#2e9e5b 34%,#f5b82e 67%,#e5484d 100%); }
.hero h1 { margin:.4rem 0 .1rem; font-size:2.3rem; color:#1f2933; }
.hero p { margin:0; color:#5b6b75; font-size:.98rem; }

.steps { display:flex; gap:12px; margin:.4rem 0 1.2rem; }
.step { flex:1; background:#fff; border-radius:14px; padding:.8rem 1rem;
        border:1px solid #e6efe9; box-shadow:0 2px 8px rgba(0,0,0,.04); }
.step .t { font-weight:700; color:#1f2933; }
.step .s { font-size:.8rem; color:#7a8a94; }
.step .i { display:inline-block; width:26px; height:26px; border-radius:50%;
        color:#fff; text-align:center; line-height:26px; font-weight:700;
        margin-right:.5rem; font-size:.85rem; }
.step.run { animation: pulse 1.1s ease-in-out infinite; }
@keyframes pulse { 0%,100% {transform:translateY(0)} 50% {transform:translateY(-3px)} }

.mcard { background:#fff; border-radius:14px; padding:.8rem 1rem;
         border:1px solid #e6efe9; box-shadow:0 2px 8px rgba(0,0,0,.04); }
.mcard .v { font-size:1.9rem; font-weight:800; line-height:1.1; }
.mcard .l { font-size:.8rem; color:#7a8a94; text-transform:uppercase; letter-spacing:.04em; }

.chip { display:inline-block; padding:.28rem .7rem; border-radius:999px;
        font-size:.82rem; font-weight:600; margin:.15rem .25rem .15rem 0; }
.chip.ok { background:#e3f6ea; color:#1d7a44; border:1px solid #bfe6cd; }
.chip.bad { background:#fde8e9; color:#b8272c; border:1px solid #f6c3c5; }
.legend-dot { display:inline-block; width:12px; height:12px; border-radius:3px;
         margin-right:5px; border:1px solid #9aa7ae; vertical-align:middle; }
.legend-item { display:inline-block; margin:0 12px 4px 0; font-size:.82rem; color:#44525b; }

div.stButton > button { border-radius:12px; border:1px solid #cfe3d5; background:#fff;
         transition:all .15s ease; }
div.stButton > button:hover { border-color:#2e9e5b; color:#2e9e5b;
         transform:translateY(-2px); box-shadow:0 4px 12px rgba(46,158,91,.18); }
div.stButton > button[kind="primary"] { background:#2e9e5b; color:#fff; border:none;
         font-weight:700; padding:.55rem 1.4rem; }
div.stButton > button[kind="primary"]:hover { background:#268a4f; color:#fff; }
button[data-baseweb="tab"] { font-weight:600; }

/* theme-proofing: keep text readable even if the browser is in dark mode */
header[data-testid="stHeader"] { background:#ffffff; }
.stMarkdown, .stMarkdown p, [data-testid="stWidgetLabel"] p,
button[data-baseweb="tab"] p, [data-testid="stExpander"] summary p { color:#1f2933; }
.stTextInput input { background:#ffffff; color:#1f2933; }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] label p,
section[data-testid="stSidebar"] .stCaption { color:#1f2933; }
"""


# ----------------------------------------------------------------- helpers
def run_script(script: str, *args: str, timeout: int = 300):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    if st.session_state.get("api_key"):
        env["GROQ_API_KEY"] = st.session_state["api_key"]
    proc = subprocess.run(
        [sys.executable, str(SRC / script), *args],
        cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=env, timeout=timeout,
    )
    return proc.returncode, (proc.stdout or ""), (proc.stderr or "")


def room_color(rtype) -> str:
    t = str(rtype or "").lower()
    for key, col in ROOM_COLORS.items():
        if key in t:
            return col
    return "#eceff1"


def count_type(rooms, word: str) -> int:
    return sum(
        1 for r in rooms
        if word in str(r.get("type", "")).lower() or word in str(r.get("name", "")).lower()
    )


def parse_count(query: str, word: str):
    q = query.lower()
    m = re.search(rf"(\d+)\s*[- ]?\s*{word}", q)
    if m:
        return int(m.group(1))
    for w, n in NUM_WORDS.items():
        if re.search(rf"\b{w}\s*[- ]?\s*{word}", q):
            return n
    return None


def check_constraints(query: str, plan: dict):
    rooms = plan.get("rooms", [])
    out = []
    for word, label in (("bed", "bedroom"), ("bath", "bathroom")):
        want = parse_count(query, word)
        if want is not None:
            got = count_type(rooms, label)
            out.append((f"{want} {label}{'s' if want != 1 else ''}", got == want, f"found {got}"))
    for feat in ("balcony", "garden"):
        if feat in query.lower():
            got = count_type(rooms, feat)
            out.append((f"has {feat}", got > 0, f"found {got}"))
    return out


def count_attempts(log: str):
    hits = re.findall(r"attempt\s*(\d+)\s*/", log, flags=re.I)
    return max(map(int, hits)) if hits else None


def room_label(r) -> str:
    return f"{r.get('name') or r.get('type')} #{r.get('id')}"


def neighbours(plan: dict, rid):
    found = []
    for a in plan.get("adjacency", []):
        if len(a) < 2:
            continue
        if str(a[0]) == str(rid):
            found.append((a[1], a[2] if len(a) > 2 else ""))
        elif str(a[1]) == str(rid):
            found.append((a[0], a[2] if len(a) > 2 else ""))
    return found


def interactive_plan(plan: dict, selected_id=None):
    rooms = [r for r in plan.get("rooms", []) if len(r.get("bbox", [])) == 4]
    if not rooms:
        return None
    ox = min(r["bbox"][0] for r in rooms)
    oy = min(r["bbox"][1] for r in rooms)
    nb_ids = {str(n[0]) for n in neighbours(plan, selected_id)} if selected_id is not None else set()
    fig = go.Figure()
    for r in rooms:
        x, y, w, h = r["bbox"]
        x, y = x - ox, y - oy
        rid = str(r.get("id"))
        if selected_id is not None and rid == str(selected_id):
            line = dict(color=RED, width=4)
        elif rid in nb_ids:
            line = dict(color=BLUE, width=3.5)
        else:
            line = dict(color="#3b4a54", width=1.8)
        fig.add_shape(type="rect", x0=x, y0=y, x1=x + w, y1=y + h,
                      fillcolor=room_color(r.get("type")), line=line, layer="below")
        label = str(r.get("name") or r.get("type"))
        fig.add_trace(go.Scatter(
            x=[x + w / 2], y=[y + h / 2], mode="text", text=[label],
            textfont=dict(color="#1f2933", size=12), showlegend=False,
            hovertemplate=(f"<b>{label}</b> (#{r.get('id')})<br>type: {r.get('type')}"
                           f"<br>area: {r.get('area', 'n/a')}"
                           f"<br>size: {w:.1f} x {h:.1f}<extra></extra>"),
        ))
    fig.update_xaxes(visible=False, scaleanchor="y", constrain="domain")
    fig.update_yaxes(visible=False)
    fig.update_layout(margin=dict(l=0, r=0, t=6, b=0), height=520,
                      plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
    return fig


def legend_html(rooms) -> str:
    types = []
    for r in rooms:
        t = str(r.get("type", ""))
        if t and t not in types:
            types.append(t)
    return "".join(
        f'<span class="legend-item"><span class="legend-dot" style="background:{room_color(t)}"></span>{t}</span>'
        for t in types)


def steps_html(states: dict) -> str:
    cards = []
    for i, (key, title, sub, col) in enumerate(STEP_DEFS, 1):
        s = states.get(key, "wait")
        icon, c, cls = str(i), "#cfd8dc", ""
        if s == "run":
            icon, c, cls = "…", col, "run"
        elif s == "done":
            icon, c = "✓", col
        elif s == "fail":
            icon, c = "✕", RED
        elif s == "skip":
            icon, c = "–", "#b8c2c9"
        cards.append(
            f'<div class="step {cls}" style="border-top:5px solid {c}">'
            f'<span class="i" style="background:{c}">{icon}</span>'
            f'<span class="t">{title}</span><div class="s">{sub}</div></div>')
    return '<div class="steps">' + "".join(cards) + "</div>"


def metric_html(value, label, color) -> str:
    return (f'<div class="mcard" style="border-top:5px solid {color}">'
            f'<div class="v" style="color:{color}">{value}</div>'
            f'<div class="l">{label}</div></div>')


# ------------------------------------------------------------------- page
st.set_page_config(page_title="SpaceSense", page_icon="🏠", layout="wide")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><div class="bar"></div><h1>🏠 SpaceSense</h1>'
    "<p>Describe a home in plain words. SpaceSense retrieves similar layouts, "
    "asks an LLM to design a new one, validates it, and draws it.</p></div>",
    unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings")
    with st.expander("Debug .env"):
        envp = ROOT / ".env"
        st.write("path:", str(envp), "| exists:", envp.exists())
        if envp.exists():
            st.write("size:", envp.stat().st_size, "| first bytes:", envp.read_bytes()[:12])
        st.write("key in environment:", bool(os.environ.get("GROQ_API_KEY")))
    if os.environ.get("GROQ_API_KEY"):
        st.success("API key loaded")
    else:
        st.error("GROQ_API_KEY not found")
        st.caption("Add it to the .env file in the project root, or paste it below and press Enter.")
    typed = st.text_input("Override key (this session only)", type="password",
                          placeholder="gsk_...")
    if typed:
        st.session_state["api_key"] = typed.strip()
        st.success("Using the key you entered")
    show_retrieval = st.checkbox("Run retrieval step first", value=True,
                                 help="Shows the reference layouts found in ChromaDB")
    k_refs = st.slider("Number of reference layouts (k)", 1, 8, 3)
    st.divider()
    st.caption("ResPlan (500 plans) · MiniLM embeddings · ChromaDB · Groq gpt-oss-120b")

tab_gen, tab_gallery, tab_about = st.tabs(["✨ Generate", "🖼️ Gallery", "ℹ️ About"])

# ---------------------------------------------------------------- generate
with tab_gen:
    st.write("**Try an example, or write your own:**")
    cols = st.columns(len(EXAMPLES))
    for i, ex in enumerate(EXAMPLES):
        if cols[i].button(ex, key=f"ex{i}", width="stretch"):
            st.session_state["query"] = ex

    query = st.text_input("Your floor plan request", key="query",
                          placeholder="e.g. 3 bedroom plan with kitchen near entrance")
    go_btn = st.button("🏗️ Generate floor plan", type="primary", disabled=not query.strip())

    tracker = st.empty()

    if go_btn:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        json_path = RUNS / f"run_{stamp}.json"
        png_path = SCHEMATICS / f"run_{stamp}.png"
        retrieval_out, gen_log, ok = "", "", True
        states = {"retrieve": "run" if show_retrieval else "skip",
                  "generate": "wait", "render": "wait"}
        tracker.markdown(steps_html(states), unsafe_allow_html=True)

        if show_retrieval:
            code, out, err = run_script("retrieval.py", "--query", query)
            retrieval_out = out + (("\n" + err) if code else "")
            if code:
                states["retrieve"], ok = "fail", False
            else:
                states["retrieve"] = "done"
            tracker.markdown(steps_html(states), unsafe_allow_html=True)

        if ok:
            states["generate"] = "run"
            tracker.markdown(steps_html(states), unsafe_allow_html=True)
            code, out, err = run_script("generate.py", "--query", query,
                                        "--out", str(json_path), "--k", str(k_refs))
            gen_log = out + ("\n" + err if err else "")
            if code or not json_path.exists():
                states["generate"], ok = "fail", False
            else:
                states["generate"] = "done"
            tracker.markdown(steps_html(states), unsafe_allow_html=True)

        if ok:
            states["render"] = "run"
            tracker.markdown(steps_html(states), unsafe_allow_html=True)
            code, out, err = run_script("render.py", "--plan", str(json_path), "--out", str(png_path))
            if code or not png_path.exists():
                states["render"], ok = "fail", False
                gen_log += "\n" + out + "\n" + err
            else:
                states["render"] = "done"
            tracker.markdown(steps_html(states), unsafe_allow_html=True)

        st.session_state["last"] = dict(
            query=query, ok=ok, json_path=str(json_path), png_path=str(png_path),
            retrieval=retrieval_out, log=gen_log, states=states)
        if ok:
            st.balloons()

    last = st.session_state.get("last")
    if last and not go_btn:
        tracker.markdown(steps_html(last["states"]), unsafe_allow_html=True)

    if last:
        if last["ok"]:
            plan = json.loads(Path(last["json_path"]).read_text(encoding="utf-8"))
            rooms = plan.get("rooms", [])

            att = count_attempts(last["log"])
            m = st.columns(4)
            m[0].markdown(metric_html(len(rooms), "Rooms", BLUE), unsafe_allow_html=True)
            m[1].markdown(metric_html(count_type(rooms, "bedroom"), "Bedrooms", GREEN), unsafe_allow_html=True)
            m[2].markdown(metric_html(count_type(rooms, "bathroom"), "Bathrooms", YELLOW), unsafe_allow_html=True)
            m[3].markdown(metric_html(att if att else "-", "Attempts", RED), unsafe_allow_html=True)
            st.write("")

            left, right = st.columns([3, 2])
            with left:
                labels = {room_label(r): r.get("id") for r in rooms}
                sel_id = None
                if HAS_PLOTLY:
                    view = st.radio("View", ["Interactive", "Rendered PNG"], horizontal=True)
                else:
                    view = "Rendered PNG"
                    st.caption("Install plotly for the interactive view: pip install plotly")
                if view == "Interactive":
                    choice = st.selectbox("Inspect a room (red = selected, blue = neighbours)",
                                          ["None"] + list(labels.keys()))
                    sel_id = labels.get(choice) if choice != "None" else None
                    fig = interactive_plan(plan, sel_id)
                    if fig:
                        st.plotly_chart(fig, width="stretch")
                        st.markdown(legend_html(rooms), unsafe_allow_html=True)
                    else:
                        st.info("No room geometry to draw.")
                else:
                    st.image(last["png_path"], width="stretch")

            with right:
                if HAS_PLOTLY and sel_id is not None:
                    r = next(r for r in rooms if str(r.get("id")) == str(sel_id))
                    st.subheader(f"🔎 {room_label(r)}")
                    st.write(f"**Type:** {r.get('type')}  \n**Area:** {r.get('area', 'n/a')}  \n"
                             f"**Box [x, y, w, h]:** {r.get('bbox')}")
                    nbs = neighbours(plan, sel_id)
                    id2label = {str(x.get("id")): room_label(x) for x in rooms}
                    if nbs:
                        st.write("**Connected to:**")
                        for nid, etype in nbs:
                            st.write(f"- {id2label.get(str(nid), nid)} _({etype})_")
                    else:
                        st.caption("No adjacency recorded for this room.")
                    st.divider()

                st.subheader("✅ Constraint check")
                checks = check_constraints(last["query"], plan)
                if checks:
                    st.markdown("".join(
                        f'<span class="chip {"ok" if p else "bad"}">{"✓" if p else "✕"} {lbl} · {d}</span>'
                        for lbl, p, d in checks), unsafe_allow_html=True)
                    st.caption("Checks room counts and features only. Adjacency "
                               "(e.g. kitchen near entrance) is not re-verified.")
                else:
                    st.caption("No countable constraints found in the query.")

                st.write("")
                d1, d2 = st.columns(2)
                d1.download_button("⬇ JSON", Path(last["json_path"]).read_bytes(),
                                   file_name=Path(last["json_path"]).name,
                                   mime="application/json", width="stretch")
                d2.download_button("⬇ PNG", Path(last["png_path"]).read_bytes(),
                                   file_name=Path(last["png_path"]).name,
                                   mime="image/png", width="stretch")

            with st.expander("Rooms table"):
                st.dataframe(
                    [{"id": r.get("id"), "name": r.get("name"), "type": r.get("type"),
                      "bbox": r.get("bbox"), "area": r.get("area")} for r in rooms],
                    width="stretch")
            with st.expander("Adjacency table"):
                st.dataframe(
                    [{"room A": a[0], "room B": a[1], "type": a[2] if len(a) > 2 else ""}
                     for a in plan.get("adjacency", [])], width="stretch")
            if last["retrieval"]:
                with st.expander("Retrieved reference layouts (retrieval.py output)"):
                    st.code(last["retrieval"])
            with st.expander("Generation + validation log"):
                st.code(last["log"] or "(no output)")
            with st.expander("Raw JSON"):
                st.json(plan)
        else:
            st.error("The pipeline did not finish.")
            logs = (last["retrieval"] + "\n" + last["log"]).strip()
            if "GROQ_API_KEY" in logs or "KeyError" in logs:
                st.warning("The API key is missing. Put `GROQ_API_KEY=...` in the `.env` "
                           "file in the project root, or paste it in the sidebar, then try again.")
            with st.expander("Details", expanded=True):
                st.code(logs or "(no output)")

# ----------------------------------------------------------------- gallery
with tab_gallery:
    imgs = sorted(SCHEMATICS.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not imgs:
        st.info("No schematics yet. Generate one in the first tab.")
    else:
        gcols = st.columns(3)
        for i, p in enumerate(imgs):
            with gcols[i % 3]:
                st.image(str(p), caption=p.name, width="stretch")

# ------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**SpaceSense** generates residential floor plans from natural-language constraints.

- **Dataset:** ResPlan (500-plan sample of 17k), converted to a room/adjacency JSON schema
- **Retrieval:** per-layout text descriptions embedded with `all-MiniLM-L6-v2`, stored in ChromaDB
- **Generation:** Groq `openai/gpt-oss-120b` prompted with the query + retrieved layouts
- **Validation:** positive sizes, plot bounds, no overlaps; failures are fed back (max 3 retries)

**Known limitation:** embedding retrieval under-weights exact counts (e.g. "3 bedrooms"),
so exact constraints are enforced by the generation step and validation loop, not by retrieval.
""")