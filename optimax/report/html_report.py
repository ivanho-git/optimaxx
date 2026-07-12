"""Dynamic HTML Report Generator for Optimaxx.

Generates interactive HTML reports with Plotly visualizations
for optimization results, benchmark comparisons, and hardware profiles.

Phase 13: Dynamic HTML Report
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from optimax.logging import get_logger

logger = get_logger(__name__)


@dataclass
class HTMLReportConfig:
    """Configuration for HTML report generation.

    Attributes:
        title: Report title.
        include_charts: Whether to include Plotly charts.
        theme: Color theme (light or dark).
        width: Chart width in pixels.
        height: Chart height in pixels.
    """

    title: str = "Optimaxx Optimization Report"
    include_charts: bool = True
    theme: str = "light"
    width: int = 800
    height: int = 400


class HTMLReportGenerator:
    """Generates interactive HTML reports with embedded visualizations."""

    def __init__(self, config: Optional[HTMLReportConfig] = None) -> None:
        """Initialize the HTML report generator.

        Args:
            config: Report configuration.
        """
        self.config = config or HTMLReportConfig()

    def _generate_chart_js(self, data: dict[str, Any], chart_type: str = "bar") -> str:
        """Generate Plotly chart JavaScript code.

        Args:
            data: Chart data with 'labels' and 'values' keys.
            chart_type: Type of chart (bar, line, pie).

        Returns:
            JavaScript code for the chart.
        """
        labels = json.dumps(data.get("labels", []))
        values = json.dumps(data.get("values", []))
        title = json.dumps(data.get("title", "Chart"))

        if chart_type == "bar":
            return f"""
            Plotly.newPlot('chart-{chart_type}', [{{
                x: {labels},
                y: {values},
                type: 'bar',
                marker: {{ color: '#3b82f6' }}
            }}], {{
                title: {title},
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                margin: {{ t: 40, b: 60 }}
            }}, {{responsive: true}});
            """
        elif chart_type == "line":
            return f"""
            Plotly.newPlot('chart-{chart_type}', [{{
                x: {labels},
                y: {values},
                type: 'scatter',
                mode: 'lines+markers',
                line: {{ color: '#3b82f6', width: 3 }},
                marker: {{ size: 8 }}
            }}], {{
                title: {title},
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                margin: {{ t: 40, b: 60 }}
            }}, {{responsive: true}});
            """
        elif chart_type == "pie":
            return f"""
            Plotly.newPlot('chart-{chart_type}', [{{
                labels: {labels},
                values: {values},
                type: 'pie',
                hole: 0.4
            }}], {{
                title: {title},
                paper_bgcolor: 'rgba(0,0,0,0)',
                margin: {{ t: 40, b: 40 }}
            }}, {{responsive: true}});
            """
        return ""

    def generate(
        self,
        report_data: dict[str, Any],
        output_path: str = "optimax_report.html",
    ) -> Path:
        """Generate an HTML report from optimization data.

        Args:
            report_data: Dictionary containing optimization results.
            output_path: Output file path.

        Returns:
            Path to the generated HTML file.
        """
        charts_html = ""
        charts_js = ""

        if self.config.include_charts:
            # Speedup comparison chart
            if "speedups" in report_data:
                charts_html += '<div id="chart-bar" style="width:100%;height:400px;"></div>\n'
                charts_js += self._generate_chart_js(
                    report_data["speedups"], "bar"
                )

            # Memory usage chart
            if "memory" in report_data:
                charts_html += '<div id="chart-line" style="width:100%;height:400px;"></div>\n'
                charts_js += self._generate_chart_js(
                    report_data["memory"], "line"
                )

            # Pass distribution chart
            if "pass_distribution" in report_data:
                charts_html += '<div id="chart-pie" style="width:100%;height:400px;"></div>\n'
                charts_js += self._generate_chart_js(
                    report_data["pass_distribution"], "pie"
                )

        # Build sections
        sections_html = ""
        if "summary" in report_data:
            sections_html += self._generate_summary_section(report_data["summary"])
        if "details" in report_data:
            sections_html += self._generate_details_section(report_data["details"])
        if "recommendations" in report_data:
            sections_html += self._generate_recommendations_section(
                report_data["recommendations"]
            )

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.config.title}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {{
            --bg-color: {('#ffffff' if self.config.theme == 'light' else '#1a1a2e')};
            --text-color: {('#1f2937' if self.config.theme == 'light' else '#e0e0e0')};
            --card-bg: {('#f8fafc' if self.config.theme == 'light' else '#16213e')};
            --border-color: {('#e2e8f0' if self.config.theme == 'light' else '#0f3460')};
            --accent: #3b82f6;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: var(--bg-color);
            color: var(--text-color);
            margin: 0;
            padding: 2rem;
            line-height: 1.6;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1 {{
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
            color: var(--accent);
        }}
        .subtitle {{
            color: var(--text-color);
            opacity: 0.7;
            font-size: 1.1rem;
            margin-bottom: 2rem;
        }}
        .card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        .metric {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1rem;
            text-align: center;
        }}
        .metric-value {{
            font-size: 2rem;
            font-weight: 700;
            color: var(--accent);
        }}
        .metric-label {{
            font-size: 0.875rem;
            opacity: 0.7;
            margin-top: 0.25rem;
        }}
        .badge {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.875rem;
            font-weight: 500;
        }}
        .badge-success {{ background: var(--success); color: white; }}
        .badge-warning {{ background: var(--warning); color: white; }}
        .badge-danger {{ background: var(--danger); color: white; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 1rem;
        }}
        th, td {{
            padding: 0.75rem;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }}
        th {{
            font-weight: 600;
            opacity: 0.8;
        }}
        .chart-container {{
            margin: 2rem 0;
        }}
        footer {{
            text-align: center;
            margin-top: 3rem;
            padding-top: 2rem;
            border-top: 1px solid var(--border-color);
            opacity: 0.6;
            font-size: 0.875rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{self.config.title}</h1>
        <div class="subtitle">Generated by Optimaxx v1.0</div>

        {sections_html}

        {charts_html}
    </div>

    <footer>
        <p>Optimaxx - Intelligent AI Model Optimization Framework</p>
    </footer>

    <script>
        {charts_js}
    </script>
</body>
</html>"""

        output = Path(output_path)
        output.write_text(html, encoding="utf-8")
        logger.info("HTML report generated: %s", output)
        return output

    def _generate_summary_section(self, summary: dict[str, Any]) -> str:
        """Generate summary metrics HTML."""
        metrics = summary.get("metrics", [])
        metrics_html = ""
        for metric in metrics:
            value = metric.get("value", "N/A")
            label = metric.get("label", "")
            color = metric.get("color", "accent")
            metrics_html += f"""
            <div class="metric">
                <div class="metric-value" style="color: var(--{color});">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """

        return f"""
        <div class="card">
            <h2>Summary</h2>
            <div class="metric-grid">
                {metrics_html}
            </div>
            <p>{summary.get("description", "")}</p>
        </div>
        """

    def _generate_details_section(self, details: list[dict[str, Any]]) -> str:
        """Generate detailed results table HTML."""
        if not details:
            return ""

        headers = list(details[0].keys())
        headers_html = "".join(f"<th>{h}</th>" for h in headers)

        rows_html = ""
        for row in details:
            cells = "".join(f"<td>{row.get(h, '')}</td>" for h in headers)
            rows_html += f"<tr>{cells}</tr>\n"

        return f"""
        <div class="card">
            <h2>Detailed Results</h2>
            <table>
                <thead><tr>{headers_html}</tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        """

    def _generate_recommendations_section(
        self, recommendations: list[dict[str, Any]]
    ) -> str:
        """Generate recommendations HTML."""
        items_html = ""
        for rec in recommendations:
            priority = rec.get("priority", "medium")
            badge_class = {
                "high": "badge-danger",
                "medium": "badge-warning",
                "low": "badge-success",
            }.get(priority, "badge-warning")

            items_html += f"""
            <div style="margin-bottom: 1rem; padding: 1rem; background: var(--card-bg);
                        border-left: 4px solid var(--{'danger' if priority == 'high' else 'warning' if priority == 'medium' else 'success'});
                        border-radius: 0 8px 8px 0;">
                <span class="badge {badge_class}">{priority.upper()}</span>
                <strong>{rec.get('title', '')}</strong>
                <p style="margin: 0.5rem 0 0 0;">{rec.get('description', '')}</p>
            </div>
            """

        return f"""
        <div class="card">
            <h2>Recommendations</h2>
            {items_html}
        </div>
        """


def generate_html_report(
    data: dict[str, Any],
    output_path: str = "optimax_report.html",
    title: str = "Optimaxx Optimization Report",
) -> Path:
    """Convenience function to generate an HTML report.

    Args:
        data: Report data dictionary.
        output_path: Output file path.
        title: Report title.

    Returns:
        Path to the generated HTML file.
    """
    config = HTMLReportConfig(title=title)
    generator = HTMLReportGenerator(config=config)
    return generator.generate(data, output_path)
