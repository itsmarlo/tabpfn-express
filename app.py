"""Santa's Railway Control Room. Run with streamlit run app.py."""

import base64
import json
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from predictive_agent.agent import Agent
from predictive_agent.control_room import plan_buffers, reveal
from predictive_agent.planner import OllamaPlanner

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
QUESTIONS = {
    "Which Christmas Eve trains need extra delivery buffer?": "buffer",
    "What was the average recorded arrival delay at Berlin Hbf?": "lookup",
    "What was the average recorded delay for ICE 1008?": "service",
}
LIVE = "Ask a new question…"


def reset():
    st.session_state.show_truth = False
    st.session_state.risk = 0
    st.session_state.pop("live", None)


def toggle():
    st.session_state.show_truth = not st.session_state.show_truth


def get_result():
    choice = st.selectbox("Ask the dispatcher", [*QUESTIONS, LIVE], key="scenario", on_change=reset)
    if choice != LIVE:
        return json.loads((DATA / "control_room.json").read_text())[QUESTIONS[choice]]
    st.caption(
        "Local Ollama routes your question. Predictions send selected rail data to Prior Labs and use API quota."
    )
    with st.form("ask"):
        question = st.text_input("Your question", placeholder=next(iter(QUESTIONS)))
        submit = st.form_submit_button("Run agent", type="primary")
    if submit:
        reset()
        if not question.strip():
            st.warning("Enter a question about the rail data.")
            return None
        with st.spinner("Routing your question and checking the rail data…"):
            try:
                load_dotenv(ROOT / ".env.local", override=False)
                result = Agent(OllamaPlanner()).answer(question, pd.read_csv(DATA / "rail.csv"))
                st.session_state.live = (question, result)
            except Exception:  # noqa: BLE001 — provider exceptions may contain credentials.
                st.error(
                    "Could not run the agent. Check Ollama and your TabPFN token, or try a sample question."
                )
    if "live" in st.session_state:
        asked, result = st.session_state.live
        st.write("Last question", asked)
        return result
    return None


def board(df):
    low = min(0, df.Q10.min()) - 1
    high = max(df.Q90.max(), df.Buffer.max()) + 1
    if "Actual" in df:
        low = min(low, df.Actual.min() - 1)
        high = max(high, df.Actual.max() + 1)

    def pos(x):
        return 100 * (x - low) / (high - low)

    actual = "Actual" in df
    extra = "<th>Actual</th><th>Result</th>" if actual else ""
    rows = []
    for r in df.itertuples():
        mark = outcome = ""
        if actual:
            mark = f'<i class="recorded" style="left:{pos(r.Actual)}%"></i>'
            status = "Covered" if r.Covered else "Missed"
            outcome = f'<td>{r.Actual:g}</td><td class="{status}">{status}</td>'
        rows.append(f"""<tr><th scope="row">{escape(r.Service)}</th><td>{escape(r.Arrival)}</td>
            <td><div class="track" aria-hidden="true">
            <i class="zero" style="left:{pos(0)}%"></i>
            <i class="band" style="left:{pos(r.Q10)}%;width:{pos(r.Q90) - pos(r.Q10)}%"></i>
            <i class="dot" style="left:{pos(r.Median)}%"></i>
            <i class="tick" style="left:{pos(r.Buffer)}%"></i>{mark}</div></td>
            <td>{r.Q10:.1f} to {r.Q90:.1f}</td><td>{r.Median:.1f}</td>
            <td><b>{r.Buffer}</b></td>{outcome}</tr>""")
    st.html(f"""<div class="board" tabindex="0" role="region" aria-label="Train delays in minutes">
      <table><thead><tr><th>Train</th><th>Arrival</th>
      <th class="axis">Delay in minutes &nbsp; {low:.0f} → {high:.0f}</th>
      <th>Q10 to Q90</th><th>Median</th><th>Buffer</th>{extra}</tr></thead>
      <tbody>{"".join(rows)}</tbody></table></div>""")


def dashboard(result):
    controls, action = st.columns([3, 1], vertical_alignment="center")
    risk = controls.slider("Risk tolerance", 0, 100, step=5, key="risk", format="%d / 100")
    controls.caption("0 · Cautious (q90)    |    100 · More risk (median)    |    10 min minimum")
    shown = st.session_state.show_truth
    action.button(
        "Hide actual outcomes" if shown else "Reveal actual outcomes",
        type="primary",
        on_click=toggle,
        width="stretch",
    )
    try:
        df = plan_buffers(result, risk)
        if shown:
            df = reveal(df, pd.read_csv(DATA / "rail_holdout_truth.csv"))
    except ValueError as exc:
        st.warning(str(exc))
        return
    cols = st.columns(4)
    cols[0].metric("Trains", len(df))
    cols[1].metric("Extra buffer", int((df.Buffer > 10).sum()))
    cols[2].metric("Mean buffer", f"{df.Buffer.mean():.1f} min")
    cols[3].metric("Covered", f"{df.Covered.sum()} / {len(df)}" if shown else "Hidden")
    if shown:
        st.success(
            f"Your plan covers {df.Covered.sum()} of {len(df)} arrivals. A fixed 10-minute "
            f"buffer covers {(df.Actual <= 10).sum()}. Mean absolute error is "
            f"{(df.Median - df.Actual).abs().mean():.2f} min."
        )
    st.subheader("Arrival board")
    key = '<span class="ink">◆ Recorded</span>' if shown else ""
    st.html(f"""<div class="legend"><span>▬ Q10–Q90 range</span> <span>● Median</span>
             <span class="red">┃ Planned buffer</span> {key}</div>""")
    board(df)
    st.caption(
        "Berlin local time · Negative delays mean early arrivals. The model range is uncalibrated. "
        "The slider blends q90 and median times, then rounds up. It does not estimate a probability."
    )
    st.download_button("Download current plan", df.to_csv(index=False), "rail-plan.csv", "text/csv")


def main():
    st.set_page_config(page_title="Santa’s Railway Control Room", page_icon="🚆", layout="wide")
    st.session_state.setdefault("show_truth", False)
    st.html(ROOT / "control.css")
    art = base64.b64encode((ROOT / "station.svg").read_bytes()).decode()
    st.html(f"""<div class="hero"><div><strong>TABPFN EXPRESS　 /　 BERLIN HBF</strong>
    <h1>Santa’s Railway Control Room</h1>
    <span>24 December 2024　·　Historical replay</span></div>
    <img alt="" src="data:image/svg+xml;base64,{art}"></div>""")
    result = get_result()
    if not result:
        return
    route = result["route"]
    tool = {"prediction": "TabPFN 4", "lookup": "pandas", "clarify": "More detail needed"}[route]
    mode = "Live run" if st.session_state.scenario == LIVE else "Saved run"
    st.html(f"""<div class="route"><b>{mode}　/　{route.title()} → {tool}</b>
            <span>{escape(result["reason"])}</span></div>""")
    if route == "prediction":
        dashboard(result)
    else:
        st.write(result["answer"])
        if result.get("rows"):
            st.dataframe(pd.DataFrame(result["rows"]), hide_index=True)
    with st.expander("Inspect the agent’s plan"):
        st.json(result["plan"])
        if "preflight" in result:
            st.json(result["preflight"])


if __name__ == "__main__":
    main()
