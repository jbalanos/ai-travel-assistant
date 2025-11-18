# How to Run the AI Travel Assistant Agents

## Installation

First, make sure you have `uv` installed on your system:

```bash
pip install uv
```

Then sync dependencies and install the package in development mode:

```bash
uv sync
uv pip install -e .
```

## Environment Setup

Before running the agents, you need to set up your environment variables. Copy the example environment file:

```bash
cp .env.example .env
```

Then add your API keys to the `.env` file:
- `OPENAI_API_KEY` - Your OpenAI API key
- `AMADEUS_API_KEY` - Your Amadeus API key (for flight/hotel data)
- `AMADEUS_API_SECRET` - Your Amadeus API secret

## Running the Agents via CLI

### Interactive Mode

Start an interactive session with the multi-agent system:

```bash
python -m ai_travel_assistant.new_agent.cli
```

This will launch an interactive CLI where you can:
- Ask questions about flights, hotels, or weather
- Book travel arrangements
- Switch between different agents seamlessly
- Get follow-up information

### Single Query Mode

For a single query without an interactive session:

```bash
python -m ai_travel_assistant.new_agent.cli "What's the weather in Paris?"
```

Replace the text in quotes with your specific query.

### Using uv run Command

You can also run the swarm agent using the uv run command:

```bash
uv run python -m ai_travel_assistant.new_agent.cli --agent swarm
```

Or for a single query with uv run:

```bash
uv run python -m ai_travel_assistant.new_agent.cli --agent swarm "What's the weather in Paris?"
```

## Notes

- The newer multi-agent implementation (`new_agent` folder) is the recommended approach
- The system includes Flight, Hotel, and Weather assistants that can hand off conversations seamlessly
- Bookings are persisted in a local SQLite database
- Make sure your API keys are properly configured before running the agents