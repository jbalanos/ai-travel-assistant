#!/usr/bin/env python3
"""Common utilities for CLI interfaces across all agent versions."""

import uuid
import click
from typing import Optional


def generate_session_id() -> str:
    """Generate a unique session ID for conversations."""
    return str(uuid.uuid4())


def generate_thread_id(user_id: str = "cli_user", session_id: Optional[str] = None) -> tuple[str, str]:
    """
    Generate or use existing thread ID for conversation tracking.

    Args:
        user_id: User identifier
        session_id: Optional session ID (generates new if None)

    Returns:
        Tuple of (thread_id, session_id)
    """
    if session_id is None:
        session_id = generate_session_id()

    thread_id = f"{user_id}_{session_id}"
    return thread_id, session_id


def print_banner(title: str, subtitle: Optional[str] = None):
    """Print a formatted CLI banner."""
    click.echo(click.style("=" * 80, fg="blue"))
    click.echo(click.style(f"🤖 {title}", fg="blue", bold=True))
    if subtitle:
        click.echo(click.style(f"   {subtitle}", fg="cyan"))
    click.echo(click.style("=" * 80, fg="blue"))


def print_help():
    """Print help examples for travel queries."""
    click.echo(click.style("\n📚 Example queries:", fg="yellow", bold=True))
    click.echo("  • Book a flight from BOS to JFK on 2025-10-15")
    click.echo("  • What's the weather in Paris?")
    click.echo("  • Find hotels in New York for next weekend")
    click.echo("  • I need to travel to San Francisco next month")


def print_commands():
    """Print available CLI commands."""
    click.echo(click.style("\n⌨️  Commands:", fg="yellow", bold=True))
    click.echo("  /clear  - Clear conversation history")
    click.echo("  /exit   - Exit the chat (or: quit, bye)")
    click.echo("  /help   - Show example queries")


def handle_exit_command(user_input: str) -> bool:
    """
    Check if user wants to exit.

    Returns:
        True if exit command detected
    """
    return user_input.lower() in ["/exit", "/quit", "exit", "quit", "bye", "q"]


def is_help_command(user_input: str) -> bool:
    """Check if user requested help."""
    return user_input.lower() in ["/help", "help"]


def is_clear_command(user_input: str) -> bool:
    """Check if user requested to clear conversation."""
    return user_input.lower() in ["/clear", "clear"]


def get_user_input(prompt: str = "You") -> str:
    """
    Get user input with styled prompt.

    Args:
        prompt: Prompt text to display

    Returns:
        User input string (stripped)
    """
    return click.prompt(click.style(f"\n👤 {prompt}", fg="cyan"), type=str).strip()


def print_session_info(session_id: str, agent_name: str):
    """Print session information."""
    click.echo(click.style(f"\n📋 Session: {session_id[:8]}... | Agent: {agent_name}", fg="magenta"))
