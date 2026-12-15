"""Evaluation Dashboard: the project's real experimental results.

Every number and chart is read at runtime from the files in results/ that
src/evaluation.py and scripts/run_generation_eval.py produced. If a file is
missing, the page says so instead of showing anything made up.
"""

from __future__ import annotations

from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from uniguide_ui import components as ui
from uniguide_ui import results as R
from uniguide_ui.compat import stretch
from uniguide_ui.theme import SERIES_COLORS

AXIS = {"labelColor": "#9AA3C7", "titleColor": "#C9CEEA", "gridColor": "rgba(148,163,255,0.10)",
        "domainColor": "rgba(148,163,255,0.25)", "tickColor": "rgba(148,163,255,0.25)",
        "labelFont": "Inter", "titleFont": "Inter", "labelFontSize": 12, "titleFontSize": 12}


def styled(chart: alt.Chart) -> alt.Chart:
    return (chart.configure(background="transparent", font="Inter")
            .configure_axis(**AXIS)
            .configure_legend(labelColor="#C9CEEA", titleColor="#9AA3C7", orient="top", labelFont="Inter")
            .configure_view(strokeWidth=0)
            .configure_title(color="#E7EAF6", font="Inter", fontSize=14, anchor="start"))


def show_chart(chart: alt.Chart) -> None:
    st.altair_chart(styled(chart), theme=None, **stretch(st.altair_chart))


def method_scale() -> alt.Scale:
    keys = list(R.METHOD_LABELS)
    return alt.Scale(domain=[R.METHOD_LABELS[k] for k in keys], range=[SERIES_COLORS[k] for k in keys])


def pipeline_scale() -> alt.Scale:
    return alt.Scale(domain=["Baseline RAG", "Agentic RAG"], range=[SERIES_COLORS["baseline"], SERIES_COLORS["agentic"]])


def pct(value) -> str:
    return "–" if value is None or pd.isna(value) else f"{value * 100:.0f}%"


def missing(name: str, how: str) -> None:
    st.markdown(ui.notice_html("info", f"{R.FILES[name].name} is not available yet",
                               f"This part appears once that file exists in results/. {how}"),
                unsafe_allow_html=True)


# --------------------------------------------------------------------------


def kpis(retrieval: pd.DataFrame | None, gen_metrics: pd.DataFrame | None, gen_results: pd.DataFrame | None) -> None:
    cards = []
    if retrieval is not None:
        best = R.best_retrieval(retrieval, "hit_rate_at_k", 5)
        if best:
            at5 = retrieval[retrieval["k"] == 5]
            tied = at5[at5["hit_rate_at_k"] == best["value"]]["method"].map(R.METHOD_LABELS).tolist()
            n = int(at5["n_questions"].iloc[0]) if "n_questions" in at5 else None
            cards.append(ui.kpi_card("Best retrieval Hit@5", pct(best["value"]),
                                     f"<b>{ui.esc(' and '.join(tied))}</b>" + (f" · {n} answerable questions" if n else "")))
    overall = R.generation_overall(gen_metrics)
    b, a = overall.get("baseline"), overall.get("agentic")
    if a and b:
        diff = (a["answer_correctness"] - b["answer_correctness"]) * 100
        cards.append(ui.kpi_card("Answer correctness · agentic", pct(a["answer_correctness"]),
                                 f"Baseline <b>{pct(b['answer_correctness'])}</b> · {diff:+.0f} points"))
        cards.append(ui.kpi_card("Citation page match · agentic", pct(a["citation_page_match"]),
                                 f"Baseline <b>{pct(b['citation_page_match'])}</b>"))
        cards.append(ui.kpi_card("Abstention accuracy · baseline", pct(b["abstention_accuracy"]),
                                 f"Agentic <b>{pct(a['abstention_accuracy'])}</b> · declined "
                                 f"{pct(a['unanswerable_declined_rate'])} of unanswerable"))
        cards.append(ui.kpi_card("Mean response time",
                                 f"{b['mean_response_seconds']:.1f} s / {a['mean_response_seconds']:.1f} s",
                                 "Baseline / agentic, including the 5 s pause before each Gemini call"))
        cards.append(ui.kpi_card("Technical errors", f"{int(b['technical_errors'])} / {int(a['technical_errors'])}",
                                 "Baseline / agentic, of 60 questions each"))
        cards.append(ui.kpi_card("Questions evaluated", f"{int(a['n_questions'])}",
                                 f"{int(a['n_answerable'])} answerable · {int(a['n_unanswerable'])} unanswerable"))
    if gen_results is not None and "retrieval_rounds" in gen_results:
        rounds = gen_results[gen_results["pipeline"] == "agentic"]["retrieval_rounds"].dropna()
        if not rounds.empty:
            searched = rounds[rounds > 0]
            value = f"{searched.mean():.2f}" if not searched.empty else "0"
            cards.append(ui.kpi_card("Agent retrieval rounds", value,
                                     f"Mean when the agent searched · max <b>{int(rounds.max())}</b> · "
                                     f"{int((rounds == 0).sum())} questions declined or clarified before any search"))
    if cards:
        st.markdown(f"<div class='ug-grid c4'>{''.join(cards)}</div>", unsafe_allow_html=True)


def retrieval_tab(retrieval: pd.DataFrame | None, per_question: pd.DataFrame | None) -> None:
    if retrieval is None:
        missing("retrieval_metrics", "Run notebooks/03_Evaluation_and_App.ipynb to create it.")
        return
    df = retrieval.copy()
    df["Method"] = df["method"].map(R.METHOD_LABELS).fillna(df["method"])
    left, right = st.columns([1, 1])
    metric = left.selectbox("Metric", list(R.RETRIEVAL_METRICS), format_func=R.RETRIEVAL_METRICS.get, key="dash_metric")
    ks = sorted(df["k"].unique().tolist())
    k = right.radio("K (top results)", ks, index=len(ks) - 1, horizontal=True, key="dash_k")
    label = R.RETRIEVAL_METRICS[metric].replace("K", str(k))

    at_k = df[df["k"] == k]
    bars = alt.Chart(at_k).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=46).encode(
        x=alt.X("Method:N", sort=list(R.METHOD_LABELS.values()), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{metric}:Q", title=label, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Method:N", scale=method_scale(), legend=None),
        tooltip=["Method", alt.Tooltip(f"{metric}:Q", format=".3f", title=label), "n_questions", "n_errors"],
    )
    text = bars.mark_text(dy=-10, color="#E7EAF6", fontWeight="bold").encode(text=alt.Text(f"{metric}:Q", format=".0%"))
    lines = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=3).encode(
        x=alt.X("k:O", title="K", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{metric}:Q", title=R.RETRIEVAL_METRICS[metric], axis=alt.Axis(format="%")),
        color=alt.Color("Method:N", scale=method_scale(), title=None),
        tooltip=["Method", "k", alt.Tooltip(f"{metric}:Q", format=".3f")],
    )
    c1, c2 = st.columns(2)
    with c1:
        show_chart((bars + text).properties(title=f"{label} by retrieval method", height=330))
    with c2:
        show_chart(lines.properties(title=f"{R.RETRIEVAL_METRICS[metric]} as K grows", height=330))

    timing = df.groupby("Method", as_index=False)["mean_seconds"].first()
    timing["ms"] = timing["mean_seconds"] * 1000
    speed = alt.Chart(timing).mark_bar(cornerRadiusEnd=8, size=22).encode(
        y=alt.Y("Method:N", sort="-x", title=None),
        x=alt.X("ms:Q", title="Mean retrieval time per question (ms)"),
        color=alt.Color("Method:N", scale=method_scale(), legend=None),
        tooltip=["Method", alt.Tooltip("ms:Q", format=".2f", title="ms")],
    )
    show_chart(speed.properties(title="Retrieval speed (retrieval only, no Gemini call)", height=190))

    if per_question is not None and {"reciprocal_rank", "question_id", "method", "k"} <= set(per_question.columns):
        pq = per_question[per_question["k"] == k].copy()
        pq["Method"] = pq["method"].map(R.METHOD_LABELS).fillna(pq["method"])
        heat = alt.Chart(pq).mark_rect(cornerRadius=3).encode(
            x=alt.X("question_id:N", title="Question", axis=alt.Axis(labelAngle=-90, labelFontSize=9)),
            y=alt.Y("Method:N", sort=list(R.METHOD_LABELS.values()), title=None),
            color=alt.Color("reciprocal_rank:Q", title="Reciprocal rank",
                            scale=alt.Scale(scheme="purples", domain=[0, 1]),
                            legend=alt.Legend(orient="bottom", direction="horizontal", gradientLength=220)),
            tooltip=["question_id", "category", "Method", alt.Tooltip("reciprocal_rank:Q", format=".2f"),
                     "relevant_pages", "retrieved_pages"],
        )
        show_chart(heat.properties(title=f"Where each method found the right page (top {k}, per question)", height=260))

    with st.expander("Full retrieval metrics table", icon="📋"):
        table = df[["Method", "k", "precision_at_k", "recall_at_k", "hit_rate_at_k", "mrr_at_k", "mean_seconds",
                    "n_questions", "n_errors"]]
        st.dataframe(table, hide_index=True, **stretch(st.dataframe), column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in
            ["precision_at_k", "recall_at_k", "hit_rate_at_k", "mrr_at_k"]} | {
            "mean_seconds": st.column_config.NumberColumn("mean seconds", format="%.5f")})


def generation_tab(gen_metrics: pd.DataFrame | None, gen_results: pd.DataFrame | None) -> None:
    if gen_metrics is None:
        missing("generation_metrics", "Run scripts/run_generation_eval.py with a Gemini key, then grade the answers.")
        return
    gm = gen_metrics.copy()
    gm["Pipeline"] = gm["pipeline"].map(ui.PIPELINE_LABELS).fillna(gm["pipeline"])
    categories = [c for c in ["all", "direct", "scenario", "unanswerable"] if c in set(gm["category"])]
    category = st.radio("Question category", categories, horizontal=True, key="dash_cat",
                        format_func=lambda c: "All 60" if c == "all" else c.title())
    rows = gm[gm["category"] == category]
    metric_cols = [m for m in R.GENERATION_METRICS if m in rows and rows[m].notna().any()]
    long = rows.melt(id_vars=["Pipeline"], value_vars=metric_cols, var_name="metric", value_name="value").dropna()
    long["Metric"] = long["metric"].map(R.GENERATION_METRICS)
    grouped = alt.Chart(long).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("Metric:N", sort=[R.GENERATION_METRICS[m] for m in metric_cols], title=None,
                axis=alt.Axis(labelAngle=-20, labelLimit=160)),
        xOffset=alt.XOffset("Pipeline:N", sort=["Baseline RAG", "Agentic RAG"]),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Pipeline:N", scale=pipeline_scale(), title=None),
        tooltip=["Pipeline", "Metric", alt.Tooltip("value:Q", format=".1%")],
    )
    show_chart(grouped.properties(title="Baseline vs agentic RAG", height=360))

    if gen_results is not None:
        gr = gen_results.copy()
        gr["Pipeline"] = gr["pipeline"].map(ui.PIPELINE_LABELS).fillna(gr["pipeline"])
        if category != "all":
            gr = gr[gr["category"] == category]
        c1, c2 = st.columns(2)
        with c1:
            exclude = st.toggle("Exclude the pipelines' built-in 5 s pause before each Gemini call",
                                key="dash_pause", value=False)
            col = "seconds_excluding_builtin_pauses" if exclude and "seconds_excluding_builtin_pauses" in gr else "response_time_seconds"
            box = alt.Chart(gr).mark_boxplot(size=46, extent=1.5, median={"color": "#FFFFFF"},
                                                  rule={"color": "#94A3B8"},
                                                  outliers={"size": 28, "opacity": 0.8}).encode(
                x=alt.X("Pipeline:N", sort=["Baseline RAG", "Agentic RAG"], title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{col}:Q", title="Seconds per question"),
                color=alt.Color("Pipeline:N", scale=pipeline_scale(), legend=None),
            )
            show_chart(box.properties(title="Response time distribution (box: middle half; dots: outliers)", height=320))
        with c2:
            status_order = ["ANSWERED", "INSUFFICIENT_INFORMATION", "CLARIFICATION_REQUIRED", "ERROR"]
            counts = gr.groupby(["Pipeline", "status"], as_index=False).size()
            stacked = alt.Chart(counts).mark_bar(size=34, cornerRadius=4).encode(
                y=alt.Y("Pipeline:N", sort=["Baseline RAG", "Agentic RAG"], title=None),
                x=alt.X("size:Q", title="Questions", stack="zero"),
                color=alt.Color("status:N", title=None, sort=status_order,
                                legend=alt.Legend(orient="bottom", columns=2, labelLimit=0), scale=alt.Scale(
                    domain=status_order, range=["#34D399", "#38BDF8", "#FBBF24", "#F87171"])),
                order=alt.Order("status_rank:Q"),
                tooltip=["Pipeline", "status", alt.Tooltip("size:Q", title="questions")],
            ).transform_calculate(status_rank=f"indexof({status_order!r}, datum.status)")
            show_chart(stacked.properties(title="Response status per pipeline", height=250))
            errors = gr[gr["status"] == "ERROR"]
            if not errors.empty and "error_kind" in errors:
                kinds = errors.groupby(["Pipeline", "error_kind"], dropna=False).size().reset_index(name="count")
                kinds["error_kind"] = kinds["error_kind"].fillna("unknown")
                st.caption("Technical errors by kind: " + "; ".join(
                    f"{r.Pipeline} {r.error_kind} × {r.count}" for r in kinds.itertuples()))

    with st.expander("Full generation metrics table", icon="📋"):
        st.dataframe(gm.drop(columns=["Pipeline"]), hide_index=True, **stretch(st.dataframe))


def explorer_tab(gen_results: pd.DataFrame | None) -> None:
    if gen_results is None:
        missing("generation_results", "Run scripts/run_generation_eval.py with a Gemini key.")
        return
    questions = gen_results.drop_duplicates("question_id")[["question_id", "category", "question"]]
    options = questions["question_id"].tolist()
    labels = {r.question_id: f"{r.question_id} · {r.category} · {r.question}" for r in questions.itertuples()}
    default = options.index("Q043") if "Q043" in options else 0
    qid = st.selectbox("Question", options, index=default, format_func=lambda q: labels[q][:140], key="dash_q")
    rows = gen_results[gen_results["question_id"] == qid]
    first = rows.iloc[0]
    st.markdown(
        f"<div class='ug-card'><h3>{ui.esc(first['question'])}</h3>"
        f"<p><b>Reference answer:</b> {ui.esc(first.get('reference_answer'))}</p>"
        f"<p><b>Relevant pages:</b> {ui.esc(', '.join(map(str, R.parse_list(first.get('relevant_pages')))) or 'none (unanswerable)')}</p></div>",
        unsafe_allow_html=True)
    cols = st.columns(2)
    for col, key in zip(cols, ["baseline", "agentic"]):
        mine = rows[rows["pipeline"] == key]
        with col:
            if mine.empty:
                st.markdown(ui.notice_html("info", ui.PIPELINE_LABELS[key], "No recorded answer for this question."),
                            unsafe_allow_html=True)
                continue
            r = mine.iloc[0]
            grade = r.get("answer_correct")
            grade_txt = "not graded" if pd.isna(grade) else f"{grade:g}"
            st.markdown(f"<div class='ug-answer-head'>{ui.pipeline_badge(key)}{ui.status_badge(r['status'])}</div>",
                        unsafe_allow_html=True)
            st.markdown(ui.answer_html(r.get("answer") if isinstance(r.get("answer"), str) else ""),
                        unsafe_allow_html=True)
            stats = [(f"{r['response_time_seconds']:.1f} s", "Response time"),
                     (", ".join(map(str, R.parse_list(r.get("cited_pages")))) or "–", "Pages cited"),
                     (grade_txt, "Correctness grade")]
            if not pd.isna(r.get("retrieval_rounds")):
                stats.insert(1, (f"{int(r['retrieval_rounds'])}", "Retrieval rounds"))
            if not pd.isna(r.get("evidence_count")):
                stats.insert(2, (f"{int(r['evidence_count'])}", "Evidence chunks"))
            st.markdown(ui.stats_html(stats), unsafe_allow_html=True)
            actions = R.parse_list(r.get("agent_actions"))
            if actions:
                with st.expander(f"Agent steps · {len(actions)}", icon="🧠"):
                    st.markdown(ui.timeline_html([{"step": i, "action": a, "details": {}}
                                                  for i, a in enumerate(actions, 1)]), unsafe_allow_html=True)
            elif isinstance(r.get("tools_used"), str):
                with st.expander("Pipeline steps", icon="🛠️"):
                    st.markdown(ui.tools_timeline_html(R.parse_list(r["tools_used"]), r["status"]),
                                unsafe_allow_html=True)
            if isinstance(r.get("grading_note"), str):
                st.caption(f"Grading note: {r['grading_note']} ({r.get('grader', '')})")
    st.caption("These are the answers recorded during the evaluation run, shown exactly as saved in "
               "results/generation_results.csv. Agent step details beyond the action names were not saved in that run.")


def figures_tab() -> None:
    graphs = sorted((R.RESULTS / "graphs").glob("*.png"))
    if not graphs:
        st.markdown(ui.notice_html("info", "No saved figures yet", "results/graphs/ is empty."), unsafe_allow_html=True)
        return
    cols = st.columns(2)
    for i, path in enumerate(graphs):
        with cols[i % 2]:
            st.image(str(path), caption=path.name, **stretch(st.image))


def render() -> None:
    st.markdown(ui.page_header(
        "📊 Evaluation Dashboard", "How well UniGuide AI performs",
        "Retrieval and answer quality from our evaluation on 60 questions (40 direct, 10 scenario, 10 unanswerable). "
        "Every figure is read live from the project's results files."), unsafe_allow_html=True)

    retrieval = R.read_csv("retrieval_metrics")
    per_question = R.read_csv("retrieval_per_question")
    gen_metrics = R.read_csv("generation_metrics")
    gen_results = R.read_csv("generation_results")

    window = R.run_window(gen_results)
    sources = []
    if window:
        start = datetime.fromisoformat(window[0])
        sources.append(f"generation run on {start:%d %b %Y} (UTC)")
    if gen_results is not None and "grader" in gen_results and gen_results["grader"].notna().any():
        graders = ", ".join(sorted(set(gen_results["grader"].dropna().astype(str))))
        sources.append(f"answers graded by {graders}")
    if sources:
        st.caption("Source: results/ · " + " · ".join(sources))

    kpis(retrieval, gen_metrics, gen_results)
    st.write("")
    tabs = st.tabs(["🔎 Retrieval", "✨ Generation", "🧪 Question explorer", "🖼️ Report figures"])
    with tabs[0]:
        retrieval_tab(retrieval, per_question)
    with tabs[1]:
        generation_tab(gen_metrics, gen_results)
    with tabs[2]:
        explorer_tab(gen_results)
    with tabs[3]:
        figures_tab()
