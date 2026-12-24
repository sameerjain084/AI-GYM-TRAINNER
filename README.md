
<div align="center">

# 🏋️ AI GYM COACH

### Your Personal AI-Powered Real-Time Fitness Trainer

**Train Smarter. Perfect Your Form. Get Stronger.**

An intelligent fitness coaching application that uses Computer Vision, Machine Learning, and Generative AI to analyze workout movements, count repetitions, monitor exercise form, and deliver personalized voice coaching in real time.

<br>

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive_App-FF4B4B?logo=streamlit)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose_Detection-4285F4?logo=google)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv)
![Groq](https://img.shields.io/badge/Groq-AI_Coaching-orange)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite)



</div>

---

## 📖 Overview

**AI Gym Coach** is an AI-powered fitness application designed to bring intelligent workout assistance to everyday training.

Using a live camera feed, the application analyzes body posture and movement through Computer Vision. Exercise-specific detection algorithms process body landmarks and joint angles to count repetitions, monitor movement patterns, and identify potential form issues.

The application combines this analysis with workout tracking and an AI-powered coaching pipeline to provide real-time feedback through a visual dashboard and voice assistance.

Unlike traditional workout trackers that focus primarily on recording exercise statistics, AI Gym Coach aims to provide an interactive training experience that helps users understand and improve their exercise performance.

## ✨ Key Features

### 🎥 Real-Time Computer Vision
- Live webcam-based workout monitoring.
- AI-powered body pose and landmark detection.
- Real-time movement analysis.
- Visual feedback through the application interface.

### 🔁 Intelligent Exercise Tracking
- Automatic repetition counting.
- Exercise-specific movement detection.
- Workout target and set tracking.
- Real-time performance metrics.

### 🧍 Exercise Form Analysis
- Joint-angle and posture analysis.
- Movement-stage detection.
- Exercise-specific form evaluation.
- Feedback for potential movement and posture issues.

### 🧠 AI-Powered Coaching
- LLM-based workout feedback using Groq.
- Context-aware coaching based on workout metrics.
- Personalized verbal guidance.
- Event-triggered coaching during exercise sessions.

### 🔊 Voice Feedback
- Text-to-Speech integration.
- Spoken workout announcements.
- Exercise guidance and coaching feedback.
- Interactive audio-assisted training.

### 📊 Workout Dashboard
- Interactive Streamlit interface.
- Live exercise metrics.
- Workout session monitoring.
- Exercise configuration and target selection.

### 🔐 User Authentication & History
- User login system.
- Persistent workout records.
- Exercise history management.
- SQLite-based data storage.

## 🏋️ Supported Exercises

| Exercise | Training Analysis |
|---|---|
| Squats | Lower-body movement and repetition tracking |
| Push-ups | Upper-body movement and form analysis |
| Biceps Curls | Arm movement and repetition counting |
| Shoulder Press | Shoulder and arm movement tracking |
| Lunges | Lower-body movement and exercise tracking |

## 🛠️ Tech Stack

| Technology | Application |
|---|---|
| Python | Core application development |
| Streamlit | Interactive web interface |
| MediaPipe | Body pose estimation and landmark detection |
| OpenCV | Image and video processing |
| WebRTC | Real-time webcam streaming |
| NumPy | Numerical calculations and landmark processing |
| Groq API | LLM-powered coaching feedback |
| gTTS / TTS | Spoken feedback generation |
| SQLite | Workout history and user data persistence |

## 🏗️ System Architecture

The application follows a modular architecture that separates the interface, computer vision processing, exercise analysis, coaching logic, and persistence services.

```mermaid
flowchart TD
    A[User] --> B[Streamlit Application]
    B --> C[Authentication]
    B --> D[Workout Configuration]
    D --> E[Live Camera Stream]

    E --> F[Video Processing]
    F --> G[MediaPipe Pose Detection]
    G --> H[Body Landmark Extraction]

    H --> I[Exercise Detection]
    I --> J[Joint Angle Calculation]
    J --> K[Repetition & Form Analysis]

    K --> L[Workout Metrics]
    L --> M[AI Coaching Pipeline]

    M --> N[Groq LLM]
    N --> O[Coaching Feedback]
    O --> P[Text-to-Speech]
    P --> Q[Voice Feedback]

    L --> R[SQLite Database]
    R --> S[Workout History]

    L --> T[Live Dashboard]
```

## 📂 Project Structure

```text
AI-GYM-COACH/
│
├── LandingPage/
│   ├── IMGs/
│   ├── fonts/
│   ├── videos_add_your_own/
│   ├── index.html
│   └── style.css
│
├── Main App/
│   │
│   ├── core/
│   │   └── base_exercise.py
│   │
│   ├── detectors/
│   │   ├── squat.py
│   │   ├── pushup.py
│   │   ├── biceps_curl.py
│   │   ├── shoulder_press.py
│   │   └── lunges.py
│   │
│   ├── ml_models/
│   │   └── pose_landmarker_full.task
│   │
│   ├── pages/
│   │
│   ├── services/
│   │   ├── vision/
│   │   │   └── exercise_video_processor.py
│   │   │
│   │   ├── tracking/
│   │   │   └── metrics.py
│   │   │
│   │   ├── coaching/
│   │   │   ├── llm.py
│   │   │   ├── tts.py
│   │   │   └── voice_pipeline.py
│   │   │
│   │   ├── persistence/
│   │   │   └── exercise_repository.py
│   │   │
│   │   ├── auth/
│   │   │   └── login_wall.py
│   │   │
│   │   ├── config/
│   │   │   └── workout_config.py
│   │   │
│   │   └── state/
│   │       └── session_defaults.py
│   │
│   ├── static/
│   │
│   ├── main.py
│   ├── packages.txt
│   └── requirements.txt
│
├── .gitignore
└── README.md
```

## 🧩 Component Breakdown

### 1. Core (`core/`)

Contains the foundational logic used across the exercise detection system.

**`base_exercise.py`**

- Provides a shared base for exercise-specific detectors.
- Establishes a common structure for workout analysis.
- Supports reusable movement-analysis logic.
- Helps maintain consistency across different exercise implementations.

### 2. Exercise Detectors (`detectors/`)

Contains individual detection modules responsible for analyzing specific workout movements.

| File | Responsibility |
|---|---|
| `squat.py` | Squat movement analysis and repetition tracking |
| `pushup.py` | Push-up movement and form detection |
| `biceps_curl.py` | Arm movement and curl repetition tracking |
| `shoulder_press.py` | Shoulder press movement analysis |
| `lunges.py` | Lunge movement and exercise tracking |

Each detector processes pose information and applies exercise-specific logic to identify movement stages, count repetitions, and evaluate form.

### 3. Machine Learning Models (`ml_models/`)

Contains the model assets used by the Computer Vision pipeline.

**`pose_landmarker_full.task`**

- Supports human pose estimation.
- Detects body landmarks from video frames.
- Provides landmark coordinates for movement analysis.
- Supplies the pose information required by exercise detectors.

### 4. Vision Service (`services/vision/`)

**`exercise_video_processor.py`**

Responsible for processing live workout video.

- Receives camera frames.
- Processes frames using the pose estimation model.
- Extracts body landmark information.
- Passes pose data to the selected exercise detector.
- Integrates exercise analysis with the live workout pipeline.

### 5. Tracking Service (`services/tracking/`)

**`metrics.py`**

Responsible for workout performance tracking.

- Maintains repetition and set progress.
- Tracks exercise metrics.
- Synchronizes workout analysis with the application.
- Supports completed-set tracking and workout history updates.

### 6. Coaching Service (`services/coaching/`)

This module combines AI-generated feedback with spoken coaching.

**`llm.py`**
- Integrates with the Groq API.
- Generates intelligent workout feedback.
- Uses workout-related information to provide coaching responses.

**`tts.py`**
- Converts coaching text into spoken audio.
- Supports voice-based workout assistance.

**`voice_pipeline.py`**
- Connects workout events with the AI coaching system.
- Coordinates LLM feedback generation and speech output.
- Enables event-driven coaching during workout sessions.

### 7. Persistence Service (`services/persistence/`)

**`exercise_repository.py`**

Handles the application's data persistence layer.

- Stores workout records.
- Retrieves exercise history.
- Manages workout-related database operations.
- Connects application logic with SQLite storage.

### 8. Authentication Service (`services/auth/`)

**`login_wall.py`**

Provides the authentication entry point for the application.

- Displays the login interface.
- Supports user identification.
- Connects users with their workout records and history.

### 9. Configuration Service (`services/config/`)

**`workout_config.py`**

Maintains workout-related configuration.

- Exercise selection.
- Workout targets.
- Exercise-specific parameters.
- Shared configuration for video processing and workout analysis.

### 10. Session State (`services/state/`)

**`session_defaults.py`**

Initializes and maintains application session state.

- Sets default session values.
- Supports workout initialization.
- Maintains application state during interactive sessions.

### 11. Application Interface (`main.py`, `pages/`)

Built using Streamlit.

- Provides the main application entry point.
- Displays workout configuration and metrics.
- Connects the user interface with backend services.
- Supports interactive workout sessions.

### 12. Static Assets (`static/`)

Contains the visual assets used by the application.

- Custom styling.
- Interface resources.
- Fonts and design elements.

### 13. Landing Page (`LandingPage/`)

Contains the public-facing project landing page.

- Project introduction.
- Fitness-related visuals.
- Website styling and presentation.
- Supporting images, fonts, and videos.

## ⚙️ How It Works

```text
1. User opens the AI Gym Coach application
                ↓
2. User logs in and selects a workout
                ↓
3. Camera captures live exercise movements
                ↓
4. Video processor analyzes camera frames
                ↓
5. MediaPipe detects body landmarks
                ↓
6. Exercise detector analyzes joint angles
                ↓
7. Repetitions and form metrics are calculated
                ↓
8. Workout metrics are displayed on dashboard
                ↓
9. AI coaching system generates feedback
                ↓
10. TTS converts feedback into spoken guidance
                ↓
11. Workout progress and history are saved
```

## 🚀 Installation & Setup

### Prerequisites

- Python 3.10 or compatible version.
- Webcam or camera access.
- Internet connection for API-powered coaching.
- Groq API key for LLM-based feedback.

### 1. Clone the Repository

```bash
git clone https://github.com/shradha-khapra/ai-gym-coach.git
```

### 2. Navigate to the Main Application

```bash
cd "ai-gym-coach/Main App"
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure API Credentials

Create a `.env` file in the application's configuration location, or configure the key using your deployment platform's secrets management.

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit your real API key to GitHub.

### 6. Run the Application

```bash
streamlit run main.py
```

Open the local Streamlit URL displayed in the terminal.

## 🔑 Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API credential used for AI-powered coaching |

## 🔮 Future Enhancements

- Personalized workout plans based on fitness goals.
- Advanced exercise form evaluation.
- Improved movement and posture accuracy.
- Workout analytics and progress visualization.
- Adaptive AI coaching based on training history.
- Support for additional exercises.
- Fitness recommendations based on performance patterns.

## 🎯 Project Objectives

- Apply Computer Vision to real-world fitness problems.
- Build an interactive real-time AI application.
- Combine pose estimation with movement analysis.
- Integrate LLMs into practical user-facing applications.
- Develop a modular and extensible AI software architecture.

## 👨‍💻 Developer

Developed by **Sameer Jain**

[GitHub Repository](https://github.com/sameerjain084/AI-GYM-TRAINNER)

## 🤝 Contributing

Contributions, ideas, and suggestions are welcome.

1. Fork the repository.
2. Create a new feature branch.
3. Commit your changes.
4. Submit a Pull Request.

## ⭐ Support

If you find this project useful or interesting, consider giving the repository a star!

---

<div align="center">

### Built with ❤️ using Python, Computer Vision & AI

**Your AI Coach. Your Better Form. Your Stronger Self.**

</div>
