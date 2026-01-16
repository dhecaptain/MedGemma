"""
Tests for MedGemma Model Wrapper

These tests verify the functionality of the model wrapper without
requiring the actual model to be loaded (uses mocking).
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from PIL import Image
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import MedGemmaModel, MedGemmaPipeline, create_model
from src.utils import (
    load_image,
    image_to_base64,
    base64_to_image,
    validate_image,
    create_image_grid,
    truncate_text,
    Timer,
)
from src.prompts import (
    get_system_prompt,
    get_analysis_prompt,
    get_qa_prompt,
    SYSTEM_PROMPTS,
    ANALYSIS_PROMPTS,
)


class TestMedGemmaModel:
    """Tests for MedGemmaModel class."""
    
    def test_model_initialization(self):
        """Test model initialization without loading."""
        model = MedGemmaModel("medgemma-4b-it", load_immediately=False)
        assert model.model_name == "medgemma-4b-it"
        assert model.model_id == "google/medgemma-4b-it"
        assert model._is_loaded == False
        
    def test_available_models(self):
        """Test that model registry contains expected models."""
        expected_models = [
            "medgemma-4b-it",
            "medgemma-4b-pt",
            "medgemma-27b-it",
            "medgemma-27b-text-it",
        ]
        for model_name in expected_models:
            assert model_name in MedGemmaModel.AVAILABLE_MODELS
            
    def test_model_id_mapping(self):
        """Test model ID mapping."""
        model = MedGemmaModel("medgemma-4b-it")
        assert model.model_id == "google/medgemma-4b-it"
        
        model = MedGemmaModel("medgemma-27b-text-it")
        assert model.model_id == "google/medgemma-27b-text-it"
        
    @patch('src.model.MedGemmaModel.load_image')
    def test_load_image_pil(self, mock_load):
        """Test loading PIL image."""
        # Create a test image
        test_image = Image.new('RGB', (100, 100), color='red')
        
        # The static method should return the image as-is
        result = MedGemmaModel.load_image(test_image)
        assert isinstance(result, Image.Image)


class TestUtils:
    """Tests for utility functions."""
    
    def test_validate_image_valid(self):
        """Test image validation with valid image."""
        image = Image.new('RGB', (200, 200), color='blue')
        is_valid, error = validate_image(image)
        assert is_valid == True
        assert error is None
        
    def test_validate_image_too_small(self):
        """Test image validation with too small image."""
        image = Image.new('RGB', (32, 32), color='blue')
        is_valid, error = validate_image(image, min_size=(64, 64))
        assert is_valid == False
        assert "too small" in error.lower()
        
    def test_validate_image_too_large(self):
        """Test image validation with too large image."""
        image = Image.new('RGB', (5000, 5000), color='blue')
        is_valid, error = validate_image(image, max_size=(4096, 4096))
        assert is_valid == False
        assert "too large" in error.lower()
        
    def test_validate_image_wrong_mode(self):
        """Test image validation with wrong mode."""
        image = Image.new('CMYK', (200, 200))
        is_valid, error = validate_image(image, allowed_modes=['RGB'])
        assert is_valid == False
        assert "mode" in error.lower()
        
    def test_image_to_base64_roundtrip(self):
        """Test base64 encoding and decoding."""
        original = Image.new('RGB', (100, 100), color='green')
        
        # Encode
        b64_string = image_to_base64(original)
        assert isinstance(b64_string, str)
        assert len(b64_string) > 0
        
        # Decode
        decoded = base64_to_image(b64_string)
        assert isinstance(decoded, Image.Image)
        assert decoded.size == original.size
        
    def test_create_image_grid(self):
        """Test image grid creation."""
        images = [
            Image.new('RGB', (100, 100), color='red'),
            Image.new('RGB', (100, 100), color='green'),
            Image.new('RGB', (100, 100), color='blue'),
            Image.new('RGB', (100, 100), color='yellow'),
        ]
        
        grid = create_image_grid(images, cols=2, padding=10)
        assert isinstance(grid, Image.Image)
        # Grid should be larger than individual images
        assert grid.size[0] > 100
        assert grid.size[1] > 100
        
    def test_create_image_grid_empty(self):
        """Test image grid with empty list raises error."""
        with pytest.raises(ValueError):
            create_image_grid([])
            
    def test_truncate_text_short(self):
        """Test truncating short text (no change)."""
        text = "Hello"
        result = truncate_text(text, max_length=10)
        assert result == "Hello"
        
    def test_truncate_text_long(self):
        """Test truncating long text."""
        text = "This is a very long string that should be truncated"
        result = truncate_text(text, max_length=20, suffix="...")
        assert len(result) == 20
        assert result.endswith("...")
        
    def test_timer_context_manager(self):
        """Test Timer context manager."""
        import time
        
        with Timer("Test operation") as timer:
            time.sleep(0.1)
            
        assert timer.duration >= 0.1
        assert timer.duration < 0.2


class TestPrompts:
    """Tests for prompt templates."""
    
    def test_get_system_prompt_radiologist(self):
        """Test getting radiologist system prompt."""
        prompt = get_system_prompt("radiologist")
        assert isinstance(prompt, str)
        assert len(prompt) > 0
        assert "radiologist" in prompt.lower()
        
    def test_get_system_prompt_default(self):
        """Test getting default system prompt."""
        prompt = get_system_prompt("unknown_role")
        assert isinstance(prompt, str)
        assert prompt == SYSTEM_PROMPTS["clinician"]
        
    def test_get_analysis_prompt_chest_xray(self):
        """Test getting chest X-ray analysis prompt."""
        prompt = get_analysis_prompt("chest_xray")
        assert isinstance(prompt, str)
        assert "chest" in prompt.lower() or "x-ray" in prompt.lower()
        
    def test_get_analysis_prompt_dermatology(self):
        """Test getting dermatology analysis prompt."""
        prompt = get_analysis_prompt("dermatology")
        assert isinstance(prompt, str)
        assert "skin" in prompt.lower() or "lesion" in prompt.lower()
        
    def test_all_system_prompts_non_empty(self):
        """Test all system prompts are non-empty."""
        for role, prompt in SYSTEM_PROMPTS.items():
            assert isinstance(prompt, str)
            assert len(prompt) > 50, f"Prompt for {role} is too short"
            
    def test_all_analysis_prompts_non_empty(self):
        """Test all analysis prompts are non-empty."""
        for image_type, prompt in ANALYSIS_PROMPTS.items():
            assert isinstance(prompt, str)
            assert len(prompt) > 50, f"Prompt for {image_type} is too short"


class TestAgents:
    """Tests for agentic components."""
    
    def test_agent_state_initialization(self):
        """Test AgentState initialization."""
        from src.agents import AgentState, AgentMessage
        
        state = AgentState()
        assert state.messages == []
        assert state.current_step == 0
        assert state.is_complete == False
        assert state.error is None
        
    def test_agent_message_creation(self):
        """Test AgentMessage creation."""
        from src.agents import AgentMessage
        
        message = AgentMessage(
            role="radiologist",
            content="Test analysis content",
            metadata={"test": True}
        )
        
        assert message.role == "radiologist"
        assert message.content == "Test analysis content"
        assert message.metadata["test"] == True
        assert message.timestamp is not None
        
    def test_agent_state_add_message(self):
        """Test adding message to state."""
        from src.agents import AgentState, AgentMessage
        
        state = AgentState()
        message = AgentMessage(role="test", content="Test content")
        
        state.add_message(message)
        
        assert len(state.messages) == 1
        assert state.get_last_message() == message
        
    def test_agent_message_to_dict(self):
        """Test message serialization."""
        from src.agents import AgentMessage
        
        message = AgentMessage(
            role="test",
            content="Test content",
            metadata={"key": "value"}
        )
        
        result = message.to_dict()
        
        assert result["role"] == "test"
        assert result["content"] == "Test content"
        assert result["metadata"]["key"] == "value"
        assert "timestamp" in result


class TestPipeline:
    """Tests for MedGemmaPipeline."""
    
    def test_pipeline_initialization(self):
        """Test pipeline can be initialized."""
        # Note: This won't load the model, just create the wrapper
        with patch('src.model.MedGemmaModel.load'):
            pipeline = MedGemmaPipeline("medgemma-4b-it")
            assert pipeline.model is not None


# Fixtures

@pytest.fixture
def sample_image():
    """Create a sample test image."""
    return Image.new('RGB', (256, 256), color='gray')


@pytest.fixture
def sample_xray_like_image():
    """Create an image that looks vaguely like an X-ray."""
    # Create a grayscale image with some structure
    arr = np.random.randint(50, 200, (512, 512), dtype=np.uint8)
    return Image.fromarray(arr, mode='L').convert('RGB')


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
