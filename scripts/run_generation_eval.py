"""
UniGuide AI - real evaluation run (Teammate 2).

Runs, on the real data and the real Gemini pipelines:
  1. per-question retrieval details for all four methods
     -> results/retrieval_results.csv
  2. baseline RAG and agentic RAG on all 60 questions, saving after every
     question -> results/generation_results.csv (also the checkpoint)
  3. a Streamlit check of app.py with both real pipelines
     -> results/app_check.csv
Everything printed is also appended to results/generation_run_log.txt.

Run from the repository root, inside the project's virtual environment:
    python scripts/run_generation_eval.py

If it stops (quota, network, Ctrl+C, laptop asleep), run the same command
again. Finished questions are skipped; questions that failed because of the
API are tried again.

The Gemini key is read from .env (GEMINI_API_KEY) by the lead's code. It is
never printed. .env is in .gitignore and must never be committed.

Exit codes: 0 finished, 2 no API key, 3 stopped for quota, 4 app check failed,
130 interrupted.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src import evaluation as ev  # noqa: E402  (pure Python, imports fast)

RESULTS = ROOT / "results"
LOG_PATH = RESULTS / "generation_run_log.txt"
DEMO_QUESTIONS = ("Q005", "Q043", "Q053")  # same as documentation/demo_script.md


def log(message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def api_key_present() -> bool:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key) and key != "YOUR_ACTUAL_API_KEY"


def run_retrieval(questions) -> None:
    from src.retrieval import retrieve
    log("Retrieval: scoring tfidf, bm25, dense and hybrid on the answerable questions...")
    summary, per_question = ev.evaluate_retrieval(questions, retrieve)
    per_question.to_csv(RESULTS / "retrieval_results.csv", index=False)
    errors = int(summary["n_errors"].sum())
    log(f"Retrieval: saved results/retrieval_results.csv ({len(per_question)} rows, "
        f"{errors} errors)")


def make_counter():
    import src.rag
    return ev.GeminiCallCounter().wrap(src.rag.get_gemini_client())


def run_pipeline(questions, name: str, counter, limit) -> dict:
    module_name, function_name = ev.GENERATION_PIPELINES[name]
    module = __import__(module_name, fromlist=[function_name])
    answer_fn = getattr(module, function_name)
    log(f"{name}: starting (saving after every question)")
    df, info = ev.run_generation_with_checkpoint(
        questions, answer_fn, name, checkpoint_path=str(RESULTS / "generation_results.csv"),
        counter=counter, limit=limit, log=log)
    mine = df[df["pipeline"] == name]
    log(f"{name}: {len(mine)} rows saved, statuses {mine['status'].value_counts().to_dict()}, "
        f"{info['remaining']} still to do")
    return info


def run_app_check(questions) -> None:
    """Drive app.py headlessly with the real pipelines and record what it shows.

    The app keeps each answer in st.session_state (see uniguide_ui/state.py), so
    the check asks through the chat box and reads back the stored turn and the
    citation cards the page drew. A temporary history file keeps these test
    conversations out of the user's own chat history.
    """
    import tempfile

    import pandas as pd
    from streamlit.testing.v1 import AppTest

    rows = []
    demo = questions.set_index("question_id").loc[list(DEMO_QUESTIONS)]
    pipelines = {"Agentic RAG": "agentic", "Baseline RAG": "baseline"}
    previous = os.environ.get("UNIGUIDE_HISTORY_PATH")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["UNIGUIDE_HISTORY_PATH"] = str(Path(tmp) / "conversations.json")
        try:
            for pipeline, key in pipelines.items():
                for qid, q in demo.iterrows():
                    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=900)
                    at.run()
                    at.radio(key="ug_pipeline").set_value(key)
                    at.run()
                    at.chat_input[0].set_value(q["question"])
                    start = time.perf_counter()
                    at.run()
                    seconds = time.perf_counter() - start
                    conversation = at.session_state["ug_conversations"][at.session_state["ug_current"]]
                    turn = conversation["turns"][-1] if conversation["turns"] else {}
                    result = turn.get("result") or {}
                    markdown = [m.value for m in at.markdown]
                    rows.append({
                        "pipeline": pipeline, "question_id": qid, "question": q["question"],
                        "expected": "answer" if ev.parse_answerable(q["answerable"]) else "abstain",
                        "status_shown": result.get("status", ""),
                        "citations_shown": sum(m.count("<div class='ug-cite'>") for m in markdown),
                        "app_exceptions": len(at.exception),
                        "seconds": round(seconds, 1),
                    })
                    log(f"app check: {pipeline} {qid} -> {rows[-1]['status_shown'] or 'no status'}, "
                        f"{rows[-1]['citations_shown']} citations, {len(at.exception)} exceptions")
        finally:
            if previous is None:
                os.environ.pop("UNIGUIDE_HISTORY_PATH", None)
            else:
                os.environ["UNIGUIDE_HISTORY_PATH"] = previous
    pd.DataFrame(rows).to_csv(RESULTS / "app_check.csv", index=False)
    log("app check: saved results/app_check.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pipelines", nargs="+", default=["baseline", "agentic"],
                        choices=list(ev.GENERATION_PIPELINES))
    parser.add_argument("--limit", type=int, default=None,
                        help="only run this many new questions per pipeline (for a quick test)")
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--skip-app-check", action="store_true")
    args = parser.parse_args()

    if not api_key_present():
        print("No Gemini API key found. Put GEMINI_API_KEY=... in the .env file in "
              f"{ROOT} (copy .env.example to .env first), then run this again.")
        return 2

    questions = ev.load_questions()
    log(f"Loaded {len(questions)} questions "
        f"({int(questions['answerable_flag'].sum())} answerable)")
    try:
        if not args.skip_retrieval:
            run_retrieval(questions)
        counter = make_counter()
        api_failures = 0
        for name in args.pipelines:
            info = run_pipeline(questions, name, counter, args.limit)
            api_failures += info["remaining"]
            if info["stopped_for_quota"]:
                log("Stopped because of the Gemini quota. Nothing is lost; run the same "
                    "command again later (the free tier resets daily) to continue.")
                return 3
        if not args.skip_app_check:
            try:
                run_app_check(questions)
            except Exception as exc:  # the generation results are already saved
                log(f"app check FAILED: {type(exc).__name__}: {exc}")
                return 4
    except KeyboardInterrupt:
        log("Interrupted. Everything finished so far is saved; run the same command to continue.")
        return 130

    if api_failures:
        log(f"Finished, but {api_failures} questions failed because of the Gemini API "
            "(server or network errors). Run the same command again to retry only those.")
    else:
        log("All done: every question has a final result.")
    log("Next: git add results && git commit && git push (see the steps you were given).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
