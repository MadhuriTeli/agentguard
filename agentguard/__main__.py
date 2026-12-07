"""``python -m agentguard`` — same as the ``agentguard`` console script."""

from agentguard.cli import app

if __name__ == "__main__":
    app(prog_name="agentguard")
