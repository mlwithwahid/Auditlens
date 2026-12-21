"""Streamlit frontend for the local AuditLens API."""

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("AUDITLENS_API_URL", "http://127.0.0.1:8000").rstrip("/")
BADGE_COLORS = {
    "VERIFIED": "green",
    "MISMATCH": "red",
    "UNVERIFIABLE": "orange",
    "NOT_RUN": "gray",
}


def _api_error(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return "The API returned an invalid response."
    code = payload.get("detail", payload.get("code", "API_ERROR"))
    if isinstance(code, dict):
        code = code.get("code", "API_ERROR")
    return f"Request failed ({code})."


def _post_upload(uploaded_file: Any) -> dict[str, Any]:
    response = httpx.post(
        f"{API_URL}/datasets",
        files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
        timeout=120,
    )
    if response.is_error:
        raise RuntimeError(_api_error(response))
    return response.json()


def _render_profile(profile: dict[str, Any]) -> None:
    st.subheader("Dataset profile")
    st.caption(f"{profile['row_count']} rows · {profile['column_count']} columns")
    if profile["pii_columns"]:
        st.warning("Sensitive columns detected; sample values are hidden.")
    st.dataframe(
        [
            {
                "Column": column["name"],
                "Type": column["inferred_type"],
                "Missing": column["missing_count"],
                "Distinct": column["distinct_count"],
            }
            for column in profile["columns"]
        ],
        use_container_width=True,
        hide_index=True,
    )


def _render_analysis(result: dict[str, Any]) -> None:
    st.subheader("Analysis")
    if result["cleaning_summary"]:
        st.markdown("**Cleaning summary**")
        for item in result["cleaning_summary"]:
            st.write(f"- {item}")
    else:
        st.write("No cleaning changes or flags.")
    if result["flagged_columns"]:
        st.warning(f"Flagged columns: {', '.join(result['flagged_columns'])}")
    st.caption(
        f"Cost: ${result['cost_usd']:.6f} · "
        f"Latency: {result['latency_seconds']:.2f} s · "
        f"Models: {', '.join(result['models_used'])}"
    )
    if result["reply_type"] == "refusal":
        st.info(result["message"])
        return
    if result["reply_type"] == "clarification":
        st.warning(result["message"])
        return

    if result["assumptions"]:
        with st.expander("Assumptions"):
            for assumption in result["assumptions"]:
                st.write(f"- {assumption}")

    for index, figure in enumerate(result["figures"]):
        ledger = (
            result["ledger_entries"][index]
            if index < len(result["ledger_entries"])
            else {
                "status": "NOT_RUN",
                "verifier_value": None,
                "verifier_sql": None,
                "reason": "No ledger entry was returned for this figure.",
            }
        )
        status = ledger["status"]
        with st.container(border=True):
            st.badge(status, color=BADGE_COLORS.get(status, "gray"))
            st.markdown(f"**{figure['label']}**")
            st.write(f"Analyst value: {figure['value']} {figure['unit']}".rstrip())
            st.write(f"Verifier value: {ledger['verifier_value']}")
            st.caption(ledger["reason"])
            with st.expander("Show the verifier SQL"):
                st.code(ledger["verifier_sql"] or "No verifier SQL was produced.", language="sql")

def main() -> None:
    st.set_page_config(page_title="AuditLens")
    st.title("AuditLens")
    st.caption("Upload a dataset, ask a question, and inspect independently verified figures.")

    uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
    if uploaded_file is not None and st.button("Upload dataset"):
        try:
            upload = _post_upload(uploaded_file)
        except httpx.HTTPError:
            st.error("Could not reach the AuditLens API. Check that it is running.")
        except RuntimeError as error:
            st.error(str(error))
        else:
            st.session_state["dataset_id"] = upload["dataset_id"]
            st.session_state["dataset_profile"] = upload["profile"]
            st.session_state.pop("analysis_result", None)

    dataset_id = st.session_state.get("dataset_id")
    if not dataset_id:
        return

    st.caption(f"Dataset: `{dataset_id}`")
    _render_profile(st.session_state["dataset_profile"])
    with st.form("question_form"):
        question = st.text_input("Question", max_chars=500)
        submitted = st.form_submit_button("Analyze")
    if submitted:
        try:
            response = httpx.post(
                f"{API_URL}/datasets/{dataset_id}/ask",
                json={"question": question},
                timeout=300,
            )
            if response.is_error:
                st.error(_api_error(response))
            else:
                st.session_state["analysis_result"] = response.json()
        except httpx.HTTPError:
            st.error("Could not reach the AuditLens API. Check that it is running.")

    result = st.session_state.get("analysis_result")
    if result is not None:
        _render_analysis(result)


if __name__ == "__main__":
    main()
