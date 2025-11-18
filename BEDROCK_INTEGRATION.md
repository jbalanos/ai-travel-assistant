# Bedrock AgentCore Integration

This document explains the Bedrock AgentCore integration for the AI Travel Assistant.

## Overview

The `bedrock_entrypoint.py` provides a production-ready entrypoint that wraps the LangGraph travel swarm and exposes it as a Bedrock AgentCore service with streaming SSE support.

## Key Changes

### 1. Async SQLite Connection

**File:** [src/ai_travel_assistant/new_agent/swarm.py](src/ai_travel_assistant/new_agent/swarm.py)

Changed `create_travel_swarm()` from synchronous to async to properly await the aiosqlite connection:

```python
async def create_travel_swarm():
    # ... agent setup ...

    # Await the aiosqlite connection before passing to AsyncSqliteSaver
    conn = await aiosqlite.connect(str(db_path))
    checkpointer = AsyncSqliteSaver(conn=conn)
    return swarm.compile(checkpointer=checkpointer)
```

This ensures proper async connection handling and prevents potential database locking issues.

### 2. Updated All Callers

All files that call `create_travel_swarm()` have been updated to await the async function:

- [src/ai_travel_assistant/cli/swarm_cli.py](src/ai_travel_assistant/cli/swarm_cli.py) - Interactive and single query modes
- [src/ai_travel_assistant/new_agent/cli.py](src/ai_travel_assistant/new_agent/cli.py) - Conversation and single query modes
- [test_handoff_logging.py](test_handoff_logging.py) - Handoff scenario tests
- [test_enhanced_flight_booking.py](test_enhanced_flight_booking.py) - Flight booking tests

## Bedrock Entrypoint Features

**File:** [bedrock_entrypoint.py](bedrock_entrypoint.py)

### Endpoints

- **`/ping`**: Health check endpoint (returns `HEALTHY` status)
- **`/invocations`**: Main streaming endpoint for agent interactions

### Streaming Strategy

The entrypoint tries multiple streaming methods in order of preference:

1. **`astream_events()`** - Richest event stream with tool calls, model deltas, etc.
2. **`astream()`** - Standard async streaming
3. **`invoke()`** - Fallback for non-streaming graphs (simulates streaming by chunking response)

### Input Format

Accepts both message-based and prompt-based inputs:

```json
{
  "messages": [
    {"role": "user", "content": "Book a flight to Paris"}
  ],
  "parameters": {},
  "runtimeSessionId": "optional-session-id"
}
```

or

```json
{
  "prompt": "Book a flight to Paris",
  "parameters": {},
  "runtimeSessionId": "optional-session-id"
}
```

### Session Management

Session IDs are resolved from multiple sources (in priority order):
1. Request body `runtimeSessionId`
2. Header `x-bedrock-runtime-session-id`
3. Header `x-runtime-session-id`
4. Header `x-session-id`
5. Default: `"local-session"`

Session IDs are used by the checkpointer to maintain conversation state across requests.

### Output Format

Streaming responses yield JSON objects:

```json
{"chunk": "text token", "index": 0, "session_id": "..."}
{"chunk": "more text", "index": 1, "session_id": "..."}
{"result": "DONE", "chunks": 42, "session_id": "..."}
```

### Lazy Graph Initialization

The graph is built lazily on first request and cached for subsequent requests. An async lock ensures thread-safe initialization.

## Running the Service

### Local Development

```bash
# Install bedrock-agentcore SDK first
uv add bedrock-agentcore

# Run the service (binds to 0.0.0.0:8080)
uv run python bedrock_entrypoint.py
```

### Docker Deployment

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# Copy project files
COPY . /app

# Install dependencies
RUN pip install uv && uv sync

# Expose port
EXPOSE 8080

# Run the entrypoint
CMD ["uv", "run", "python", "bedrock_entrypoint.py"]
```

### Testing

```bash
# Ping endpoint
curl http://localhost:8080/ping

# Single query
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the weather in Paris?",
    "runtimeSessionId": "test-session-123"
  }'

# Multi-turn conversation (use same session ID)
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  -H "x-session-id: my-session" \
  -d '{
    "messages": [
      {"role": "user", "content": "Book a flight to NYC"}
    ]
  }'
```

## Architecture Benefits

1. **Streaming**: Real-time response streaming via SSE for better UX
2. **Session Persistence**: SQLite checkpointer maintains conversation context
3. **Lazy Loading**: Graph built once and cached across requests
4. **Flexible Input**: Supports both message arrays and simple prompts
5. **Error Handling**: Graceful fallbacks and detailed error reporting
6. **Production Ready**: Thread-safe, async, with proper resource management

## Migration Notes

If you have existing code calling `create_travel_swarm()`:

**Before:**
```python
swarm = create_travel_swarm()
```

**After:**
```python
swarm = await create_travel_swarm()
```

Make sure the calling function is also `async`.

## Dependencies

Add to your `pyproject.toml`:

```toml
[project]
dependencies = [
    # ... existing deps ...
    "bedrock-agentcore>=1.0.0",
]
```

## Next Steps

1. Add authentication/authorization middleware if needed
2. Configure logging for production (structured logs, metrics)
3. Add health checks for database connection status
4. Set up monitoring and alerting
5. Configure rate limiting for production use
6. Add OpenTelemetry instrumentation for observability
