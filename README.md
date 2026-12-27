# 🏋️‍♂️ AI Real-time GYM Coach (Apna AI Coach)

> **Real-time pose detection, proactive AI voice coaching, Indian-diet RAG, persistent workout memory, vision-based meal analysis, guardrails, observability, and LLM evaluation — all inside one clean Streamlit app.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose%20Tracking-0097A7?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-LLM%20%26%20Vision-F55036?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-RAG-blueviolet?style=for-the-badge)
![SQLite](https://img.shields.io/badge/SQLite-Memory-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Langfuse](https://img.shields.io/badge/Langfuse-Observability-000000?style=for-the-badge)

---

## ✨ Key Features

- **📹 Real-Time Pose Tracking (`MediaPipe` + `streamlit-webrtc`)**
  - Live webcam form analysis for **5 exercises**: Squats, Push-ups, Biceps Curls (Dumbbell), Shoulder Press, and Lunges.
  - Real-time rep & set counting with live joint-angle metrics (knee angle, elbow angle, back alignment, depth status, swing detection, balance, etc.).

- **🔊 Proactive AI Voice Coaching**
  - Event-driven voice feedback (`workout_started`, `workout_completed`, set milestones) powered by Groq LLM + TTS autoplay.

- **🧠 Step 1 — RAG Knowledge Base (`ChromaDB`)**
  - Grounded retrieval over curated Markdown knowledge (`exercises.md`, `nutrition_india.md`, `recovery_safety.md`) for exercise form cues, Indian nutrition, and recovery advice.

- **🤖 Step 2 — Agentic AI Coach, Memory & Vision**
  - Clean, Gemini-style chat interface powered by `openai/gpt-oss-120b` on Groq.
  - Tool-calling loop:
    - `retrieve_context` — Searches the ChromaDB fitness & Indian diet knowledge base.
    - `log_workout` — Automatically logs workouts mentioned in chat without manual *"save kar de"* commands.
    - `get_workout_history` — Answers **day-wise queries** (e.g., *"Sunday ko maine kitne squats maare?"*).
  - **Dual-Layer Auto-Persistence (`SQLite`)**:
    - Live camera sessions are stored in `data.db` (`exercise_repository`) for the dashboard table.
    - Clicking **End Workout** also auto-syncs the session (exact sets, reps-per-set, and weekday) into the agent's long-term memory (`services/agent/workout_history.db`).
  - **Vision-Based Diet Image Analysis**:
    - Built-in `+` file attachment inside `st.chat_input` (`accept_file=True`).
    - Upload any meal photo (`png`, `jpg`, `jpeg`, `webp`) and get approximate calories, macros, and gym-friendly suggestions via **`qwen/qwen3.8-27b`** on Groq.

- **🛡️ Step 3 — Guardrails *(Executed)***
  - Safety, injury-disclaimer enforcement, prompt-injection protection, and strict dietary moderation (e.g., ensuring vegetarian queries never return egg/meat options).

- **📊 Step 4 — Observability *(Planned)***
  - End-to-end LLM tracing, latency tracking, token usage monitoring, and tool-call debugging using **Langfuse**.

- **✅ Step 5 — LLM Evaluation *(Planned)***
  - Automated evaluation pipeline for RAG retrieval relevance, factual faithfulness, diet accuracy, and agent tool-selection reliability.

---

## 🏗️ System Architecture

```text
+------------------------------------------------------------------------------+
|                        USER (Browser / Streamlit UI)                         |
|   [ Sidebar: Workout Plan & Live Metrics ]   [ Main: Camera + Chat + '+' ]   |
+---------------------+------------------------------------+-------------------+
                      |                                    |
        Live Video    |                                    |  Text Query /
        (WebRTC)      v                                    v  Meal Image
+-------------------------------------+    +-----------------------------------+
|      REAL-TIME VISION PIPELINE      |    |     INPUT / OUTPUT GUARDRAILS     |
|  - streamlit-webrtc                 |    |  (Step 3: Safety, Diet Rules,     |
|  - MediaPipe Pose Detection         |    |   Injury Disclaimers, Moderation) |
|  - Angle / Form / Rep Counting      |    +-----------------+-----------------+
|  - Proactive Voice (LLM + TTS)      |                      |
+------------------+------------------+                      v
                   |                       +-----------------------------------+
         On End    |                       |      AGENTIC AI ORCHESTRATOR      |
         Workout   |                       |  services/agent/coach_agent.py    |
                   |                       |                                   |
                   |                       |  [Text]  openai/gpt-oss-120b      |
                   |                       |  [Image] qwen/qwen3.8-27b         |
                   |                       +----+--------------+---------------+
                   |                            |              |
                   |                            | Tool Calls   | Direct Vision
                   |                            v              v
                   |             +---------------------+  +------------------+
                   |             |   RAG RETRIEVAL     |  |  MACRO / DIET    |
                   |             |  ChromaDB Vector DB |  |  ANALYSIS REPLY  |
                   |             |  - exercises.md     |  +------------------+
                   |             |  - nutrition_in.md  |
                   |             |  - recovery.md      |
                   |             +---------------------+
                   |                            |
                   v                            v
+------------------------------------------------------------------------------+
|                       DUAL-LAYER SQLITE PERSISTENCE                          |
|  +----------------------------------+  +----------------------------------+  |
|  | data.db (exercise_repository)    |  | workout_history.db (memory_db)   |  |
|  | - Live session history table     |  | - Auto-saved chat + live logs    |  |
|  | - Aggregated reps/sets/time      |  | - Weekday (%A) day-wise queries  |  |
|  +----------------------------------+  +----------------------------------+  |
+------------------------------------------------------------------------------+
                                     |
                                     v
+------------------------------------------------------------------------------+
|                  OBSERVABILITY & LLM EVALUATION (Steps 4 & 5)                |
|  +----------------------------------+  +----------------------------------+  |
|  | Langfuse Tracing                 |  | Automated LLM Eval               |  |
|  | - Latency, tokens & tool logs    |  | - Faithfulness & RAG relevance   |  |
|  +----------------------------------+  +----------------------------------+  |
+------------------------------------------------------------------------------+



📂 Project Structure

AI-REALTIME-GYM-COACH/
├── main.py                         # Streamlit entrypoint (UI, WebRTC, Chat, Auto-save)
├── services/
│   ├── agent/
│   │   ├── coach_agent.py          # Tool-calling agent loop + Vision diet analyzer
│   │   ├── memory_db.py            # SQLite long-term workout memory (with weekday)
│   │   └── tools.py                # Tool schemas & executors
│   ├── auth/
│   │   └── login_wall.py           # User login wall
│   ├── coaching/
│   │   ├── llm.py                  # Groq LLM wrapper for live coaching
│   │   ├── tts.py                  # Text-to-speech engine
│   │   └── voice_pipeline.py       # Event-driven voice coach + audio autoplay
│   ├── config/
│   │   └── workout_config.py       # Supported exercise definitions
│   ├── persistence/
│   │   └── exercise_repository.py  # Live workout DB (data.db)
│   ├── rag/
│   │   ├── knowledge_base/         # exercises.md, nutrition_india.md, recovery_safety.md
│   │   ├── build_index.py          # ChromaDB indexer
│   │   └── retriever.py            # Vector similarity search
│   ├── state/
│   │   └── session_defaults.py     # Streamlit session state defaults
│   ├── tracking/
│   │   └── metrics.py              # Syncs WebRTC processor metrics to UI
│   ├── ui/
│   │   └── style_loader.py         # Custom CSS, fonts & WebRTC styling
│   └── vision/
│       └── exercise_video_processor.py  # MediaPipe pose tracking & rep logic
├── static/                         # Custom CSS & font assets
├── .github/workflows/ci.yml        # GitHub Actions CI (install + compileall check)
├── requirements.txt
└── .env                            # API keys (ignored by Git)

## 🛠️ Tech Stack

- **Frontend / UI:** Streamlit, Custom CSS, `st.chat_input` (`accept_file=True`)
- **Computer Vision:** MediaPipe Pose, OpenCV, `streamlit-webrtc`
- **Agentic LLM:** Groq API (`openai/gpt-oss-120b`)
- **Vision LLM:** Groq API (`qwen/qwen3.8-27b`)
- **RAG / Vector DB:** ChromaDB (`services/rag/`)
- **Persistence:** SQLite (`data.db` & `services/agent/workout_history.db`)
- **Guardrails *(Planned)*:** Input/Output safety filters & strict dietary checks
- **Observability *(Planned)*:** Langfuse tracing
- **CI/CD & Tooling:** GitHub Actions, `uv`, Python 3.11

🚀 Getting Started

 Clone the repository
git clone [https://github.com/sameerjain084/AI-GYM-TRAINNER.git](https://github.com/sameerjain084/AI-GYM-TRAINNER.git)
cd AI-GYM-TRAINNER

 Install dependencies
uv pip install -r requirements.txt

 Run the application
 uv run streamlit run main.py

 💬 Example Prompts to Try
RAG / Indian Diet: "Squats ke liye Indian high-protein vegetarian diet kya lu?"

Auto-Log Workout: "Aaj maine 3x12 pushups maare, felt strong."

Day-Wise Memory: "Sunday ko maine kitne squats maare the?"

Vision Meal Analysis: Click + in the chat box, upload a meal photo, and ask: "Isme approx kitna protein hai aur gym ke liye kaisa hai?"

🗺️ Roadmap
[x] Step 1: RAG Knowledge Base & ChromaDB Retrieval Pipeline

[x] Step 2: Agentic AI Coach, Tool Calling, SQLite Auto-Save & Vision Diet Analysis

[ ] Step 3: Guardrails (safety, injury disclaimers & strict dietary moderation)

[ ] Step 4: Observability (Langfuse tracing, latency & token monitoring)

[ ] Step 5: LLM Evaluation (automated RAG relevance, faithfulness & tool-call accuracy)

👤 Author
Sameer Jain — B.Tech CSE (Cloud Computing & Automation), VIT Bhopal

