import streamlit as st
from agents import run_research_pipeline, run_critic_review

st.set_page_config(
    page_title="Multi-Agent Research Team",
    page_icon="🧠",
    layout="centered",
)

st.title("🧠 Multi-Agent Deep Research Team")
st.caption("Search Agent → Reader Agent → Writer Agent → Critic Agent")

# Keep results in session_state so they survive reruns (e.g. when you scroll
# or interact with the page after generation finishes).
if "report" not in st.session_state:
    st.session_state.report = None
if "critic" not in st.session_state:
    st.session_state.critic = None
if "topic" not in st.session_state:
    st.session_state.topic = ""

with st.form("research_form"):
    topic = st.text_input(
        "Enter your research topic",
        placeholder="e.g. impact of quantum computing on cryptography",
    )
    submitted = st.form_submit_button("Start Research", use_container_width=True)

if submitted:
    if not topic.strip():
        st.error("Topic cannot be empty.")
    else:
        st.session_state.topic = topic.strip()

        with st.spinner("Step 1 & 2: Searching and reading sources, then writing the report..."):
            try:
                st.session_state.report = run_research_pipeline(st.session_state.topic)
            except Exception as e:
                st.session_state.report = None
                st.error(f"Research pipeline failed: {e}")

        if st.session_state.report:
            with st.spinner("Step 3: Critic is reviewing the report..."):
                try:
                    st.session_state.critic = run_critic_review(st.session_state.report)
                except Exception as e:
                    st.session_state.critic = None
                    st.error(f"Critic review failed: {e}")

# ---- Render results, each agent's output in its own section ----

if st.session_state.report:
    st.divider()
    st.subheader("📄 Research Report")
    st.markdown(st.session_state.report)
    st.download_button(
        "Download report as .md",
        data=st.session_state.report,
        file_name=f"report_{st.session_state.topic.replace(' ', '_')}.md",
        mime="text/markdown",
        use_container_width=True,
    )

if st.session_state.critic:
    st.divider()
    st.subheader("🧪 Critic Review")
    st.markdown(st.session_state.critic)

if not st.session_state.report and not submitted:
    st.info("Enter a topic above and click **Start Research** to run the pipeline.")
