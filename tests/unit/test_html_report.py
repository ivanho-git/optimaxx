"""Tests for the HTML Report Generator."""

from pathlib import Path

import pytest

from optimax.report.html_report import HTMLReportConfig, HTMLReportGenerator, generate_html_report


class TestHTMLReportConfig:
    def test_default_config(self) -> None:
        cfg = HTMLReportConfig()
        assert cfg.title == "Optimaxx Optimization Report"
        assert cfg.include_charts is True
        assert cfg.theme == "light"
        assert cfg.width == 800
        assert cfg.height == 400

    def test_custom_config(self) -> None:
        cfg = HTMLReportConfig(title="Custom", theme="dark", include_charts=False)
        assert cfg.title == "Custom"
        assert cfg.theme == "dark"
        assert cfg.include_charts is False


class TestHTMLReportGenerator:
    def test_init_default(self) -> None:
        gen = HTMLReportGenerator()
        assert gen.config.title == "Optimaxx Optimization Report"

    def test_init_custom(self) -> None:
        cfg = HTMLReportConfig(title="Test")
        gen = HTMLReportGenerator(config=cfg)
        assert gen.config.title == "Test"

    def test_generate_basic(self, tmp_path: object) -> None:
        from pathlib import Path
        gen = HTMLReportGenerator()
        data = {"summary": {"description": "Test", "metrics": []}}
        out = gen.generate(data, output_path=str(Path(str(tmp_path)) / "report.html"))
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "Optimaxx" in content
        assert "Test" in content

    def test_generate_with_charts(self, tmp_path: object) -> None:
        from pathlib import Path
        gen = HTMLReportGenerator(HTMLReportConfig(include_charts=True))
        data = {
            "summary": {"description": "Test", "metrics": [{"value": "1.5x", "label": "Speedup"}]},
            "speedups": {"labels": ["A", "B"], "values": [1.0, 1.5], "title": "Speedups"},
            "memory": {"labels": ["A", "B"], "values": [100, 80], "title": "Memory"},
            "pass_distribution": {"labels": ["A", "B"], "values": [50, 50], "title": "Passes"},
        }
        out = gen.generate(data, output_path=str(Path(str(tmp_path)) / "report.html"))
        content = out.read_text(encoding="utf-8")
        assert "Plotly" in content
        assert "chart-bar" in content

    def test_generate_without_charts(self, tmp_path: object) -> None:
        from pathlib import Path
        gen = HTMLReportGenerator(HTMLReportConfig(include_charts=False))
        data = {
            "summary": {"description": "Test", "metrics": []},
            "speedups": {"labels": ["A"], "values": [1.0], "title": "Speedups"},
        }
        out = gen.generate(data, output_path=str(Path(str(tmp_path)) / "report.html"))
        content = out.read_text(encoding="utf-8")
        # Without include_charts, charts should not be in output
        assert "chart-bar" not in content

    def test_generate_dark_theme(self, tmp_path: object) -> None:
        from pathlib import Path
        gen = HTMLReportGenerator(HTMLReportConfig(theme="dark"))
        data = {"summary": {"description": "Test", "metrics": []}}
        out = gen.generate(data, output_path=str(Path(str(tmp_path)) / "report.html"))
        content = out.read_text(encoding="utf-8")
        assert "#1a1a2e" in content  # dark background color

    def test_generate_recommendations(self, tmp_path: object) -> None:
        from pathlib import Path
        gen = HTMLReportGenerator()
        data = {
            "summary": {"description": "Test", "metrics": []},
            "recommendations": [
                {"title": "Use AMP", "description": "Enable mixed precision", "priority": "high"},
                {"title": "Compile", "description": "Use torch.compile", "priority": "medium"},
                {"title": "Quantize", "description": "Use INT8", "priority": "low"},
            ],
        }
        out = gen.generate(data, output_path=str(Path(str(tmp_path)) / "report.html"))
        content = out.read_text(encoding="utf-8")
        assert "Use AMP" in content
        assert "Compile" in content

    def test_generate_details(self, tmp_path: object) -> None:
        from pathlib import Path
        gen = HTMLReportGenerator()
        data = {
            "summary": {"description": "Test", "metrics": []},
            "details": [
                {"Pass": "AMP", "Speedup": "1.5x", "Memory": "-20%"},
                {"Pass": "Compile", "Speedup": "1.2x", "Memory": "+5%"},
            ],
        }
        out = gen.generate(data, output_path=str(Path(str(tmp_path)) / "report.html"))
        content = out.read_text(encoding="utf-8")
        assert "AMP" in content
        assert "1.5x" in content

    def test_generate_chart_js_bar(self) -> None:
        gen = HTMLReportGenerator()
        data = {"labels": ["A", "B"], "values": [1, 2], "title": "Test"}
        js = gen._generate_chart_js(data, "bar")
        assert "Plotly.newPlot" in js
        assert "bar" in js

    def test_generate_chart_js_line(self) -> None:
        gen = HTMLReportGenerator()
        data = {"labels": ["A", "B"], "values": [1, 2], "title": "Test"}
        js = gen._generate_chart_js(data, "line")
        assert "scatter" in js
        assert "lines+markers" in js

    def test_generate_chart_js_pie(self) -> None:
        gen = HTMLReportGenerator()
        data = {"labels": ["A", "B"], "values": [50, 50], "title": "Test"}
        js = gen._generate_chart_js(data, "pie")
        assert "pie" in js
        assert "hole" in js

    def test_generate_chart_js_unknown(self) -> None:
        gen = HTMLReportGenerator()
        data = {"labels": [], "values": [], "title": ""}
        js = gen._generate_chart_js(data, "unknown")
        assert js == ""

    def test_generate_summary_section(self) -> None:
        gen = HTMLReportGenerator()
        summary = {
            "description": "Test summary",
            "metrics": [
                {"value": "1.5x", "label": "Speedup", "color": "accent"},
                {"value": "10ms", "label": "Latency", "color": "success"},
            ],
        }
        html = gen._generate_summary_section(summary)
        assert "1.5x" in html
        assert "10ms" in html
        assert "Test summary" in html

    def test_generate_details_section_empty(self) -> None:
        gen = HTMLReportGenerator()
        html = gen._generate_details_section([])
        assert html == ""

    def test_generate_details_section(self) -> None:
        gen = HTMLReportGenerator()
        details = [{"Pass": "AMP", "Speedup": "1.5x"}, {"Pass": "Compile", "Speedup": "1.2x"}]
        html = gen._generate_details_section(details)
        assert "AMP" in html
        assert "Compile" in html
        assert "<table>" in html

    def test_generate_recommendations_section(self) -> None:
        gen = HTMLReportGenerator()
        recs = [
            {"title": "High", "description": "Important", "priority": "high"},
            {"title": "Medium", "description": "Nice", "priority": "medium"},
            {"title": "Low", "description": "Optional", "priority": "low"},
        ]
        html = gen._generate_recommendations_section(recs)
        assert "High" in html
        assert "Medium" in html
        assert "Low" in html

    def test_convenience_function(self, tmp_path: object) -> None:
        from pathlib import Path
        data = {"summary": {"description": "Test", "metrics": []}}
        out = generate_html_report(data, output_path=str(Path(str(tmp_path)) / "report.html"))
        assert out.exists()
