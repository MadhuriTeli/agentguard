"""Human- and machine-readable reports for suite runs."""

from agentguard.reporting.model import build_report
from agentguard.reporting.render import render_html, render_markdown

__all__ = ["build_report", "render_html", "render_markdown"]
