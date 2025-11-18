import mesop as me
import mesop.labs as mel
import httpx
import json

# FastAPI backend URL
API_URL = "http://localhost:8000/api/chat/stream"

@me.stateclass
class State:
    session_id: str
    user_id: str

@me.page(path="/", title="AI Travel Assistant")
def chat_page():
    mel.chat(transform, title="AI Travel Assistant 🌍", bot_user="Travel Agent")

def transform(input: str, history: list[mel.ChatMessage]):
    """Stream responses from FastAPI SSE endpoint."""
    state = me.state(State)
    current_event = None

    # Initialize user_id if not set
    if not state.user_id:
        state.user_id = "user0001"

    # Build params with session if available
    params = {"q": input, "user": state.user_id}
    if state.session_id:
        params["session"] = state.session_id

    with httpx.stream("GET", API_URL, params=params, timeout=60.0) as response:
        for line in response.iter_lines():
            line = line.strip()

            # Parse SSE format: "event: <type>" and "data: <content>"
            if line.startswith("event: "):
                current_event = line[7:]  # Remove "event: " prefix

            elif line.startswith("data: "):
                data = line[6:]  # Remove "data: " prefix

                if current_event == "session":
                    # Parse and store session_id from server
                    try:
                        session_info = json.loads(data)
                        state.session_id = session_info.get("session_id", "")
                    except json.JSONDecodeError:
                        pass

                elif current_event == "token":
                    # Yield individual tokens as they arrive
                    yield data

                elif current_event == "tool_start":
                    try:
                        tool_info = json.loads(data)
                        yield f"\n🔧 Using tool: {tool_info['tool']}...\n"
                    except json.JSONDecodeError:
                        pass

                elif current_event == "tool_end":
                    try:
                        tool_info = json.loads(data)
                        yield f"✅ Tool {tool_info['tool']} completed\n"
                    except json.JSONDecodeError:
                        pass

                # Skip "final" event since Mesop accumulates all yielded tokens
