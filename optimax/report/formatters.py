"""Report formatters for Optimax."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from jinja2 import Template

if TYPE_CHECKING:
    from optimax.report.report import Report


class JSONFormatter:
    """Formats a report as JSON."""

    def format(self, report: Report) -> str:
        """Format the report as JSON.

        Args:
            report: The report to format.

        Returns:
            JSON string.
        """
        return report.to_json()


class HTMLFormatter:
    """Formats a report as HTML."""

    def format(self, report: Report) -> str:
        """Format the report as HTML.

        Args:
            report: The report to format.

        Returns:
            HTML string.
        """
        template = Template("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Optimax Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background: #f9f9f9; }
        h1 { color: #333; }
        h2 { color: #555; border-bottom: 1px solid #ddd; padding-bottom: 4px; }
        table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background: #f2f2f2; }
        .success { color: green; }
        .failure { color: red; }
        .metric { font-weight: bold; }
    </style>
</head>
<body>
    <h1>Optimax Optimization Report</h1>
    {% if report.hardware %}
    <h2>Hardware</h2>
    <p>CPU: {{ report.hardware.cpu.brand }} ({{ report.hardware.cpu.cores }} cores)</p>
    <p>GPUs: {{ report.hardware.gpus | length }} detected</p>
    <p>Memory: {{ report.hardware.memory.total_mb }} MB total</p>
    {% endif %}
    {% if report.profile %}
    <h2>Model Profile</h2>
    <p>Parameters: {{ report.profile.total_parameters }}</p>
    <p>Trainable: {{ report.profile.trainable_parameters }}</p>
    <p>Model Size: {{ "%.2f" | format(report.profile.model_size_mb) }} MB</p>
    {% endif %}
    {% if report.recommendations %}
    <h2>Recommendations</h2>
    <table>
        <tr><th>Name</th><th>Reason</th><th>Speedup</th><th>Risk</th></tr>
        {% for r in report.recommendations %}
        <tr>
            <td>{{ r.name }}</td>
            <td>{{ r.reason }}</td>
            <td>{{ r.expected_speedup or "N/A" }}</td>
            <td>{{ r.risk_level.value }}</td>
        </tr>
        {% endfor %}
    </table>
    {% endif %}
    {% if report.pass_results %}
    <h2>Optimization Passes</h2>
    <table>
        <tr><th>Pass</th><th>Success</th><th>Message</th></tr>
        {% for p in report.pass_results %}
        <tr>
            <td>{{ p.pass_name }}</td>
            <td class="{{ 'success' if p.success else 'failure' }}">{{ p.success }}</td>
            <td>{{ p.message }}</td>
        </tr>
        {% endfor %}
    </table>
    {% endif %}
    {% if report.comparison %}
    <h2>Benchmark Comparison</h2>
    <p>Speedup: {{ "%.2fx" | format(report.comparison.speedup) }}</p>
    {% endif %}
</body>
</html>
        """)
        return template.render(report=report)


class MarkdownFormatter:
    """Formats a report as Markdown."""

    def format(self, report: Report) -> str:
        """Format the report as Markdown.

        Args:
            report: The report to format.

        Returns:
            Markdown string.
        """
        lines: list[str] = ["# Optimax Report\n"]
        if report.hardware:
            lines.append("## Hardware\n")
            lines.append(f"- CPU: {report.hardware.cpu.brand} ({report.hardware.cpu.cores} cores)")
            lines.append(f"- GPUs: {len(report.hardware.gpus)} detected")
            lines.append(f"- Memory: {report.hardware.memory.total_mb} MB total\n")
        if report.profile:
            lines.append("## Model Profile\n")
            lines.append(f"- Parameters: {report.profile.total_parameters}")
            lines.append(f"- Trainable: {report.profile.trainable_parameters}")
            lines.append(f"- Model Size: {report.profile.model_size_mb:.2f} MB\n")
        if report.recommendations:
            lines.append("## Recommendations\n")
            for r in report.recommendations:
                lines.append(f"### {r.name}")
                lines.append(f"- Reason: {r.reason}")
                lines.append(f"- Expected Speedup: {r.expected_speedup or 'N/A'}")
                lines.append(f"- Risk: {r.risk_level.value}")
                lines.append("")
        if report.pass_results:
            lines.append("## Optimization Passes\n")
            for p in report.pass_results:
                status = "✅" if p.success else "❌"
                lines.append(f"- {status} **{p.pass_name}**: {p.message}")
            lines.append("")
        if report.comparison:
            lines.append("## Benchmark Comparison\n")
            lines.append(f"- Speedup: {report.comparison.speedup:.2f}x")
            if report.comparison.memory_reduction is not None:
                lines.append(f"- Memory Reduction: {report.comparison.memory_reduction:.2%}")
            lines.append("")
        return "\n".join(lines)


class ConsoleFormatter:
    """Formats a report for console display."""

    def format(self, report: Report) -> str:
        """Format the report for console.

        Args:
            report: The report to format.

        Returns:
            Console-formatted string.
        """
        lines: list[str] = ["=" * 50, "Optimax Report", "=" * 50]
        if report.hardware:
            lines.append("")
            lines.append("Hardware:")
            lines.append(f"  CPU: {report.hardware.cpu.brand}")
            lines.append(f"  Cores: {report.hardware.cpu.cores}")
            lines.append(f"  GPUs: {len(report.hardware.gpus)}")
        if report.profile:
            lines.append("")
            lines.append("Model Profile:")
            lines.append(f"  Parameters: {report.profile.total_parameters}")
            lines.append(f"  Size: {report.profile.model_size_mb:.2f} MB")
        if report.recommendations:
            lines.append("")
            lines.append("Recommendations:")
            for r in report.recommendations:
                speedup = f"{r.expected_speedup:.2f}x" if r.expected_speedup else "N/A"
                lines.append(f"  - {r.name} (speedup {speedup}, risk {r.risk_level.value})")
        if report.pass_results:
            lines.append("")
            lines.append("Optimization Passes:")
            for p in report.pass_results:
                status = "OK" if p.success else "FAIL"
                lines.append(f"  [{status}] {p.pass_name}: {p.message}")
        if report.comparison:
            lines.append("")
            lines.append(f"Benchmark Speedup: {report.comparison.speedup:.2f}x")
        lines.append("")
        lines.append("=" * 50)
        return "\n".join(lines)
