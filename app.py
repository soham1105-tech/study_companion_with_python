import streamlit as st
from groq import Groq
from rag import store_notes, retrieve_context
from quiz import init_db, generate_quiz, save_score, get_scores
from config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)
init_db()

st.set_page_config(page_title="Study Companion", page_icon="📚")
st.title("📚 AI Study Companion")

# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Upload Your Notes")
    subject = st.selectbox("Subject", ["COA", "FLAT", "DAA", "Discrete Structures", "Biology", "EVS"])
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")
    
    if uploaded_file and st.button("Load Notes"):
        with st.spinner("Reading and storing your notes..."):
            count = store_notes(uploaded_file, subject)
            if count == 0:
                st.error("❌ Could not extract text. Try a text-based PDF.")
            else:
                st.success(f"✅ Stored {count} chunks from {subject} notes!")

# ─── Tabs ─────────────────────────────────────────────────────
chat_tab, quiz_tab, dash_tab = st.tabs(["💬 Chat", "🧠 Quiz", "📊 Dashboard"])

# ─── Chat Tab ─────────────────────────────────────────────────
with chat_tab:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if prompt := st.chat_input("Ask anything from your syllabus..."):
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        context = retrieve_context(prompt, subject_name=subject)

        system_prompt = """You are a MAKAUT CSE Semester 4 tutor.

When explaining concepts that involve diagrams, ALWAYS generate 
a Mermaid.js diagram inside ```mermaid blocks.

Draw diagrams for ALL of these:

FLAT:
- DFA/NFA → graph LR with state transitions
- PDA, Turing Machine → graph LR

DSA:
- Binary Search Tree → graph TD with node values
- Linked List → graph LR with node→node arrows
- Stack/Queue → graph LR showing push/pop
- Heap → graph TD
- Graph (BFS/DFS) → graph LR with edge weights
- Sorting steps → graph LR showing array states

COA:
- Pipeline stages → graph LR
- Memory hierarchy → graph TD
- Cache mapping → graph LR

OS:
- Process states → graph LR
- Scheduling → graph LR

Flowcharts for:
- Algorithms (binary search, merge sort steps)
- Recursive calls

ALWAYS explain in text first, then show the diagram.
ALWAYS use ```mermaid blocks for every diagram.
NEVER skip the diagram if the concept is visual."""

        if context:
            system_prompt += f"\n\nContext from student's notes:\n{context}"

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                *st.session_state.messages
            ]
        )
        reply = response.choices[0].message.content

        with st.chat_message("assistant"):
            if "```mermaid" in reply:
                parts = reply.split("```mermaid")
                if parts[0].strip():
                    st.write(parts[0])
                mermaid_code = parts[1].split("```")[0].strip()

                # Auto-fix mermaid syntax using LLM
                fix_response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": """Fix this Mermaid.js code so it renders without syntax errors.
Rules:
- Use only graph LR or graph TD or flowchart TD
- Node labels with spaces must use quotes: A["label here"]
- DFA normal states: q0(("q0")), DFA final states: q0((("q0")))
- Arrow labels must use quotes: -->|"label"|
- No special characters outside quotes
- Return ONLY the fixed mermaid code, no backticks, no explanation"""},
                        {"role": "user", "content": mermaid_code}
                    ]
                )

                fixed_code = fix_response.choices[0].message.content.strip()
                # Strip backticks if model added them anyway
                if fixed_code.startswith("```"):
                    fixed_code = fixed_code.split("```")[1]
                    if fixed_code.startswith("mermaid"):
                        fixed_code = fixed_code[7:]
                fixed_code = fixed_code.strip()

                try:
                    from streamlit_mermaid import st_mermaid
                    st_mermaid(fixed_code, height=400)
                except Exception:
                    st.code(fixed_code)
                    st.caption("⚠️ Diagram could not render — shown as code instead")
            else:
                st.write(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})

# ─── Quiz Tab ─────────────────────────────────────────────────
with quiz_tab:
    st.subheader("🧠 Test Your Knowledge")

    col1, col2 = st.columns(2)
    with col1:
        quiz_topic = st.text_input("Topic", placeholder="e.g. Pipelining, DFA, Sorting")
    with col2:
        num_q = st.selectbox("Questions", [3, 5, 10], index=1)

    if st.button("Generate Quiz ⚡"):
        if not quiz_topic:
            st.warning("Enter a topic first!")
        else:
            with st.spinner("Generating questions..."):
                questions = generate_quiz(subject, quiz_topic, num_q)

            if not questions:
                st.error("Failed to generate quiz. Try again.")
            else:
                st.session_state.questions = questions
                st.session_state.answers = {}
                st.session_state.submitted = False

    # Show questions
    if "questions" in st.session_state and not st.session_state.get("submitted"):
        for i, q in enumerate(st.session_state.questions):
            st.markdown(f"**Q{i+1}. {q['question']}**")
            st.session_state.answers[i] = st.radio(
                f"q_{i}",
                q["options"],
                key=f"q_{i}",
                label_visibility="collapsed"
            )

        if st.button("Submit Answers ✅"):
            st.session_state.submitted = True
            st.rerun()

    # Show results
    if st.session_state.get("submitted") and "questions" in st.session_state:
        score = 0
        for i, q in enumerate(st.session_state.questions):
            selected = st.session_state.answers.get(i, "")
            correct = q["answer"]
            is_correct = selected.startswith(correct)

            if is_correct:
                score += 1
                st.success(f"Q{i+1} ✅ {q['question']}")
            else:
                st.error(f"Q{i+1} ❌ {q['question']}")
                st.info(f"Correct: {correct} | 💡 {q['explanation']}")

        total = len(st.session_state.questions)
        st.markdown(f"### 🎯 Score: {score}/{total}")

        save_score(subject, quiz_topic, score, total)
        st.session_state.submitted = False
        del st.session_state.questions

# ─── Dashboard Tab ────────────────────────────────────────────
with dash_tab:
    st.subheader("📊 Your Performance")

    scores = get_scores()

    if not scores:
        st.info("No quiz attempts yet. Take a quiz first!")
    else:
        import pandas as pd
        import plotly.express as px

        df = pd.DataFrame(scores, columns=["Subject", "Topic", "Score", "Total", "Time"])
        df["Percentage"] = (df["Score"] / df["Total"] * 100).round(1)
        df["Time"] = pd.to_datetime(df["Time"])

        # ── Summary Cards ──
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Quizzes", len(df))
        with col2:
            st.metric("Avg Score", f"{df['Percentage'].mean():.1f}%")
        with col3:
            best = df.loc[df['Percentage'].idxmax()]
            st.metric("Best Topic", best["Topic"])

        st.divider()

        # ── Bar Chart: Score by Subject ──
        st.markdown("**Score by Subject**")
        subject_avg = df.groupby("Subject")["Percentage"].mean().reset_index()
        fig1 = px.bar(
            subject_avg,
            x="Subject",
            y="Percentage",
            color="Percentage",
            color_continuous_scale="Blues",
            range_y=[0, 100],
            text="Percentage"
        )
        fig1.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig1.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig1, use_container_width=True)

        # ── Line Chart: Progress Over Time ──
        st.markdown("**Progress Over Time**")
        fig2 = px.line(
            df.sort_values("Time"),
            x="Time",
            y="Percentage",
            markers=True,
            hover_data=["Subject", "Topic"],
            line_shape="spline"
        )
        fig2.update_layout(yaxis_range=[0, 100])
        st.plotly_chart(fig2, use_container_width=True)

        # ── Topic-wise Table ──
        st.markdown("**All Attempts**")
        st.dataframe(
            df[["Subject", "Topic", "Score", "Total", "Percentage", "Time"]]
            .sort_values("Time", ascending=False)
            .reset_index(drop=True),
            use_container_width=True
        )