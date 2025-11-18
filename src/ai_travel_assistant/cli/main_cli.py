#!/usr/bin/env python3
"""
Main CLI entry point with agent selection.

Supports multiple agent versions:
- old: Old deterministic agent (v0.1-v0.3)
- supervisor: Supervisor pattern multi-agent
- swarm: Swarm pattern with enhanced flight agent (default)
"""

import sys
import click
from dotenv import load_dotenv

from . import old_agent_cli, supervisor_cli, swarm_cli

# Load environment variables
load_dotenv()


@click.command()
@click.option(
    '--agent', '-a',
    type=click.Choice(['old', 'supervisor', 'swarm'], case_sensitive=False),
    default='swarm',
    help='Agent version to use (default: swarm)'
)
@click.option(
    '--query', '-q',
    type=str,
    default=None,
    help='Single query to process (non-interactive mode)'
)
@click.option(
    '--mlflow/--no-mlflow',
    default=False,
    help='Enable MLflow tracking (only for old agent)'
)
def main(agent: str, query: str, mlflow: bool):
    """
    AI Travel Assistant - Multi-version CLI.

    Choose between different agent implementations:

    \b
    • old       - Deterministic LangGraph agent (v0.1-v0.3)
    • supervisor - Supervisor pattern multi-agent system
    • swarm     - Swarm pattern with enhanced flight agent (default)

    \b
    Examples:
      # Interactive mode with swarm agent (default)
      uv run python -m ai_travel_assistant.cli

    \b
      # Interactive mode with old agent
      uv run python -m ai_travel_assistant.cli --agent old

    \b
      # Single query with supervisor
      uv run python -m ai_travel_assistant.cli -a supervisor -q "Book a flight to Paris"

    \b
      # Old agent with MLflow tracking
      uv run python -m ai_travel_assistant.cli -a old --mlflow
    """

    # Determine if interactive mode
    interactive = query is None

    # Route to appropriate CLI based on agent selection
    if agent == 'old':
        old_agent_cli.main(interactive=interactive, query=query, mlflow=mlflow)
    elif agent == 'supervisor':
        if mlflow:
            click.echo(click.style("⚠️  MLflow is only supported with --agent old", fg="yellow"))
        supervisor_cli.main(interactive=interactive, query=query)
    elif agent == 'swarm':
        if mlflow:
            click.echo(click.style("⚠️  MLflow is only supported with --agent old", fg="yellow"))
        swarm_cli.main(interactive=interactive, query=query)
    else:
        click.echo(click.style(f"❌ Unknown agent: {agent}", fg="red"))
        sys.exit(1)


if __name__ == "__main__":
    main()
