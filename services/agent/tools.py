import json
from services.rag.retriever import retrieve_context
from services.agent.memory_db import log_workout, get_workout_history

# 1. Groq ke liye Tool Definitions (JSON Schema)
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "retrieve_context",
            "description": (
                "Search the gym coach knowledge base (exercises, form cues, "
                "Indian nutrition/diet, recovery, and safety). Use this whenever "
                "the user asks about exercise technique, diet, or injury prevention."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query to look up in the knowledge base.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of relevant chunks to retrieve (default 3).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "log_workout",
            "description": (
                "Save a completed workout session to the user's SQLite workout history. "
                "Use this when the user explicitly reports completing an exercise "
                "(e.g., 'I did 3x15 squats')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exercise": {
                        "type": "string",
                        "description": "Name of the exercise (e.g., 'squats', 'pushups').",
                    },
                    "reps": {
                        "type": "integer",
                        "description": "Number of repetitions per set.",
                    },
                    "sets": {
                        "type": "integer",
                        "description": "Number of sets completed (default 1).",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional notes about form, weight, or energy level.",
                    },
                },
                "required": ["exercise", "reps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_workout_history",
            "description": (
                "Fetch the user's past logged workouts from SQLite. Use this when "
                "the user asks about their previous sessions, progress, or when you "
                "need history to suggest progressive overload."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exercise": {
                        "type": "string",
                        "description": "Optional exercise name to filter history (e.g., 'squats').",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of recent records to return (default 5).",
                    },
                },
            },
        },
    },
]


# 2. Tool Dispatcher: Groq ke tool call ko asli Python function se jodta hai
def execute_tool(tool_name: str, arguments: dict) -> str:
    """Run the requested tool safely and return a string result for the LLM."""
    try:
        if tool_name == "retrieve_context":
            query = arguments.get("query", "")
            top_k = arguments.get("top_k", 3)
            return str(retrieve_context(query=query, top_k=top_k))

        if tool_name == "log_workout":
            return log_workout(
                exercise=arguments["exercise"],
                reps=int(arguments["reps"]),
                sets=int(arguments.get("sets", 1)),
                notes=arguments.get("notes", ""),
            )

        if tool_name == "get_workout_history":
            return get_workout_history(
                exercise=arguments.get("exercise"),
                limit=int(arguments.get("limit", 5)),
            )

        return f"Unknown tool: {tool_name}"
    except Exception as e:
        return f"Tool execution error ({tool_name}): {e}"


if __name__ == "__main__":
    print("--- Testing get_workout_history via execute_tool ---")
    print(execute_tool("get_workout_history", {"limit": 3}))
    print("\n--- Testing retrieve_context via execute_tool ---")
    print(execute_tool("retrieve_context", {"query": "squat form", "top_k": 2}))