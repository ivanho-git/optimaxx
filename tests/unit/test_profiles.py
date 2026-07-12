"""Tests for optimization profiles."""

import pytest

from optimax.profiles import (
    OptimizationProfile,
    ProfileRegistry,
    get_profile,
    list_profiles,
)


class TestProfiles:
    """Test built-in optimization profiles."""

    def test_list_profiles(self) -> None:
        profiles = list_profiles()
        assert isinstance(profiles, list)
        assert len(profiles) > 0
        expected = ["training", "inference", "edge_device", "gpu_server", "cpu_only", "llm", "vision", "diffusion"]
        for p in expected:
            assert p in profiles

    def test_get_profile_training(self) -> None:
        profile = get_profile("training")
        assert profile is not None
        assert profile.name == "training"
        assert "mixed_precision" in profile.passes or "gradient_checkpointing" in profile.passes
        assert profile.goal == "throughput"

    def test_get_profile_inference(self) -> None:
        profile = get_profile("inference")
        assert profile is not None
        assert profile.name == "inference"
        assert profile.goal == "latency"

    def test_get_profile_edge_device(self) -> None:
        profile = get_profile("edge_device")
        assert profile is not None
        assert profile.name == "edge_device"
        assert profile.goal == "memory"
        assert profile.precision == "int8"

    def test_get_profile_gpu_server(self) -> None:
        profile = get_profile("gpu_server")
        assert profile is not None
        assert profile.name == "gpu_server"
        assert profile.use_compile
        assert profile.use_amp

    def test_get_profile_cpu_only(self) -> None:
        profile = get_profile("cpu_only")
        assert profile is not None
        assert profile.name == "cpu_only"
        assert profile.goal == "latency"
        assert profile.precision == "int8"

    def test_get_profile_llm(self) -> None:
        profile = get_profile("llm")
        assert profile is not None
        assert profile.name == "llm"
        assert "flash_attention" in profile.passes or "mixed_precision" in profile.passes

    def test_get_profile_vision(self) -> None:
        profile = get_profile("vision")
        assert profile is not None
        assert profile.name == "vision"
        assert profile.goal == "throughput"
        assert profile.use_channels_last

    def test_get_profile_diffusion(self) -> None:
        profile = get_profile("diffusion")
        assert profile is not None
        assert profile.name == "diffusion"
        assert profile.goal == "latency"
        assert profile.use_cuda_graphs

    def test_get_profile_unknown(self) -> None:
        profile = get_profile("nonexistent")
        assert profile is None

    def test_profile_to_dict(self) -> None:
        profile = get_profile("training")
        assert profile is not None
        d = profile.to_dict()
        assert d["name"] == "training"
        assert isinstance(d["passes"], list)
        assert d["goal"] == "throughput"

    def test_profile_registry_register(self) -> None:
        custom = OptimizationProfile(
            name="custom_test",
            description="A custom test profile",
            passes=["torch_compile"],
            goal="latency",
        )
        ProfileRegistry.register(custom)
        assert "custom_test" in list_profiles()

    def test_profile_registry_get(self) -> None:
        p = ProfileRegistry.get("training")
        assert p is not None
        assert p.name == "training"
