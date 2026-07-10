"""Tests for the report module."""

import pytest

from optimax.report import Report, generate_report
from optimax.report.formatters import JSONFormatter, HTMLFormatter, MarkdownFormatter, ConsoleFormatter
from optimax.analyzer.models import ModelProfile
from optimax.hardware.models import HardwareProfile, CPUInfo, MemoryInfo, SoftwareInfo
from optimax.analyzer.recommendation import Recommendation, RiskLevel, Compatibility
from optimax.optimizer.base import PassResult


class TestReport:
    """Test suite for report generation."""

    def test_generate_report(self) -> None:
        report = generate_report()
        assert isinstance(report, Report)

    def test_report_to_dict(self) -> None:
        report = generate_report()
        d = report.to_dict()
        assert isinstance(d, dict)
        assert "metadata" in d

    def test_report_with_hardware(self) -> None:
        hw = HardwareProfile(
            cpu=CPUInfo(brand="Test", cores=4, threads=8, frequency_mhz=2400.0, architecture="x86_64"),
            gpus=[],
            memory=MemoryInfo(total_mb=16384, available_mb=8192, used_mb=8192, percent_used=50.0),
            software=SoftwareInfo(os="Linux", os_version="5.0", python_version="3.10", pytorch_version="2.1.0"),
        )
        report = generate_report(hardware=hw)
        d = report.to_dict()
        assert d["hardware"] is not None
        assert d["hardware"]["cpu"]["brand"] == "Test"

    def test_report_with_profile(self) -> None:
        profile = ModelProfile(
            total_parameters=1000,
            trainable_parameters=1000,
            frozen_parameters=0,
            model_size_mb=1.0,
            estimated_memory_mb=2.0,
        )
        report = generate_report(profile=profile)
        d = report.to_dict()
        assert d["profile"]["total_parameters"] == 1000

    def test_report_with_recommendations(self) -> None:
        recs = [
            Recommendation(
                name="Test Rec",
                description="A test",
                reason="Because",
                expected_speedup=1.2,
                risk_level=RiskLevel.LOW,
                compatibility=Compatibility.FULL,
            )
        ]
        report = generate_report(recommendations=recs)
        assert len(report.recommendations) == 1

    def test_report_with_pass_results(self) -> None:
        results = [PassResult(success=True, pass_name="test", message="ok")]
        report = generate_report(pass_results=results)
        assert len(report.pass_results) == 1

    def test_json_formatter(self) -> None:
        report = generate_report()
        formatter = JSONFormatter()
        text = formatter.format(report)
        assert isinstance(text, str)
        assert "metadata" in text

    def test_html_formatter(self) -> None:
        report = generate_report()
        formatter = HTMLFormatter()
        text = formatter.format(report)
        assert "<html" in text
        assert "Optimax" in text

    def test_markdown_formatter(self) -> None:
        report = generate_report()
        formatter = MarkdownFormatter()
        text = formatter.format(report)
        assert "# Optimax Report" in text

    def test_console_formatter(self) -> None:
        report = generate_report()
        formatter = ConsoleFormatter()
        text = formatter.format(report)
        assert "Optimax Report" in text
        assert "=" in text

    def test_report_to_json(self) -> None:
        report = generate_report()
        text = report.to_json()
        assert isinstance(text, str)

    def test_report_to_html(self) -> None:
        report = generate_report()
        text = report.to_html()
        assert "<html" in text

    def test_report_to_markdown(self) -> None:
        report = generate_report()
        text = report.to_markdown()
        assert "# Optimax Report" in text

    def test_report_to_console(self) -> None:
        report = generate_report()
        text = report.to_console()
        assert "Optimax Report" in text
