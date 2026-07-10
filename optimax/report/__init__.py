"""Report module for Optimax."""

from optimax.report.report import Report, generate_report
from optimax.report.formatters import JSONFormatter, HTMLFormatter, MarkdownFormatter, ConsoleFormatter

__all__ = [
    "Report",
    "generate_report",
    "JSONFormatter",
    "HTMLFormatter",
    "MarkdownFormatter",
    "ConsoleFormatter",
]
