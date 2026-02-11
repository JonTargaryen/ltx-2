"""
Test: Star Wars Content Pipeline
TDD: End-to-end Star Wars themed video generation.
"""

import sys
from pathlib import Path

import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — Prompt Library
# ═══════════════════════════════════════════════════════════════════════════════

class TestStarWarsPrompts:
    """Test Star Wars prompt library."""

    @pytest.mark.unit
    @pytest.mark.starwars
    def test_import_pipeline(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from pipelines.starwars import StarWarsPipeline
        assert StarWarsPipeline is not None

    @pytest.mark.unit
    @pytest.mark.starwars
    def test_scene_categories(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from pipelines.starwars import StarWarsPipeline
        
        pipeline = StarWarsPipeline()
        categories = pipeline.get_scene_categories()
        
        assert "space_battles" in categories
        assert "lightsaber_duels" in categories
        assert "planets" in categories
        assert "ships" in categories
        assert "characters" in categories

    @pytest.mark.unit
    @pytest.mark.starwars
    def test_get_prompts_by_category(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from pipelines.starwars import StarWarsPipeline
        
        pipeline = StarWarsPipeline()
        prompts = pipeline.get_prompts("space_battles")
        
        assert len(prompts) > 0
        assert all(isinstance(p, dict) for p in prompts)
        assert all("prompt" in p for p in prompts)
        assert all("camera" in p for p in prompts)

    @pytest.mark.unit
    @pytest.mark.starwars
    def test_generate_batch_config(self, repo_root):
        sys.path.insert(0, str(repo_root))
        from pipelines.starwars import StarWarsPipeline
        
        pipeline = StarWarsPipeline()
        config = pipeline.generate_batch_config(
            categories=["space_battles"],
            num_variations=3,
            seed_start=42,
        )
        
        assert len(config) >= 3
        assert all("prompt" in c for c in config)
        assert all("seed" in c for c in config)

    @pytest.mark.unit
    @pytest.mark.starwars
    def test_prompt_quality(self, repo_root):
        """Prompts should have cinematic quality descriptors."""
        sys.path.insert(0, str(repo_root))
        from pipelines.starwars import StarWarsPipeline
        
        pipeline = StarWarsPipeline()
        all_prompts = pipeline.get_all_prompts()
        
        quality_words = ["cinematic", "dramatic", "volumetric", "epic", "detailed"]
        for p in all_prompts:
            text = p["prompt"].lower()
            has_quality = any(w in text for w in quality_words)
            assert has_quality, f"Prompt lacks quality descriptors: {p['prompt'][:80]}..."


# ═══════════════════════════════════════════════════════════════════════════════
# E2E TESTS — Full Star Wars Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

class TestStarWarsGeneration:
    """End-to-end Star Wars video generation."""

    @pytest.mark.gpu
    @pytest.mark.slow
    @pytest.mark.e2e
    @pytest.mark.starwars
    def test_generate_single_scene(self, repo_root, outputs_dir):
        sys.path.insert(0, str(repo_root))
        from pipelines.starwars import StarWarsPipeline
        
        pipeline = StarWarsPipeline(output_dir=str(outputs_dir / "starwars"))
        result = pipeline.generate_scene(
            category="space_battles",
            scene_index=0,
            pipeline_type="distilled",
            num_frames=9,
            height=512,
            width=768,
            seed=42,
        )
        
        assert result["status"] == "success"
        assert Path(result["output_path"]).exists()

    @pytest.mark.gpu
    @pytest.mark.slow
    @pytest.mark.e2e
    @pytest.mark.starwars
    def test_batch_generate_scenes(self, repo_root, outputs_dir):
        sys.path.insert(0, str(repo_root))
        from pipelines.starwars import StarWarsPipeline
        
        pipeline = StarWarsPipeline(output_dir=str(outputs_dir / "starwars_batch"))
        results = pipeline.batch_generate(
            categories=["space_battles"],
            num_per_category=2,
            pipeline_type="distilled",
            num_frames=9,
            height=512,
            width=768,
        )
        
        assert len(results) == 2
        successes = [r for r in results if r["status"] == "success"]
        assert len(successes) >= 1, "At least one scene should succeed"
