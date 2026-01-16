"""
Utility Functions for MedGemma

This module provides helper functions for image processing, data handling,
and other common tasks.
"""

import os
import base64
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Optional, Union, List, Dict, Any, Tuple
from datetime import datetime

from PIL import Image
import numpy as np


def load_image(
    source: Union[str, Path, Image.Image, bytes],
    max_size: Optional[Tuple[int, int]] = (1024, 1024),
    convert_mode: str = "RGB"
) -> Image.Image:
    """
    Load an image from various sources and optionally resize.
    
    Args:
        source: Image source (URL, path, PIL Image, or bytes)
        max_size: Maximum size (width, height) to resize to, None to keep original
        convert_mode: PIL image mode to convert to
        
    Returns:
        PIL Image
    """
    import requests
    
    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, bytes):
        image = Image.open(BytesIO(source))
    elif isinstance(source, (str, Path)):
        source = str(source)
        if source.startswith(("http://", "https://")):
            response = requests.get(
                source,
                headers={"User-Agent": "MedGemma-Demo"},
                stream=True,
                timeout=30
            )
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
        else:
            image = Image.open(source)
    else:
        raise ValueError(f"Unsupported image source type: {type(source)}")
    
    # Convert mode if needed
    if image.mode != convert_mode:
        image = image.convert(convert_mode)
    
    # Resize if max_size is specified
    if max_size is not None:
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
    
    return image


def image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """
    Convert a PIL Image to base64 string.
    
    Args:
        image: PIL Image
        format: Image format (PNG, JPEG, etc.)
        
    Returns:
        Base64 encoded string
    """
    buffer = BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def base64_to_image(b64_string: str) -> Image.Image:
    """
    Convert a base64 string to PIL Image.
    
    Args:
        b64_string: Base64 encoded image string
        
    Returns:
        PIL Image
    """
    image_data = base64.b64decode(b64_string)
    return Image.open(BytesIO(image_data))


def compute_image_hash(image: Image.Image) -> str:
    """
    Compute a hash for an image for caching/deduplication.
    
    Args:
        image: PIL Image
        
    Returns:
        MD5 hash string
    """
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return hashlib.md5(buffer.getvalue()).hexdigest()


def validate_image(
    image: Image.Image,
    min_size: Tuple[int, int] = (64, 64),
    max_size: Tuple[int, int] = (4096, 4096),
    allowed_modes: List[str] = ["RGB", "L", "RGBA"]
) -> Tuple[bool, Optional[str]]:
    """
    Validate an image meets requirements.
    
    Args:
        image: PIL Image to validate
        min_size: Minimum (width, height)
        max_size: Maximum (width, height)
        allowed_modes: Allowed image modes
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    width, height = image.size
    
    if width < min_size[0] or height < min_size[1]:
        return False, f"Image too small: {width}x{height}, minimum: {min_size[0]}x{min_size[1]}"
    
    if width > max_size[0] or height > max_size[1]:
        return False, f"Image too large: {width}x{height}, maximum: {max_size[0]}x{max_size[1]}"
    
    if image.mode not in allowed_modes:
        return False, f"Invalid image mode: {image.mode}, allowed: {allowed_modes}"
    
    return True, None


def create_image_grid(
    images: List[Image.Image],
    cols: int = 2,
    padding: int = 10,
    background_color: Tuple[int, int, int] = (255, 255, 255)
) -> Image.Image:
    """
    Create a grid of images.
    
    Args:
        images: List of PIL Images
        cols: Number of columns
        padding: Padding between images
        background_color: Background color (RGB)
        
    Returns:
        Combined grid image
    """
    if not images:
        raise ValueError("No images provided")
    
    # Ensure all images are the same size (use first image size)
    target_size = images[0].size
    resized_images = [img.resize(target_size, Image.Resampling.LANCZOS) for img in images]
    
    rows = (len(images) + cols - 1) // cols
    
    grid_width = cols * target_size[0] + (cols + 1) * padding
    grid_height = rows * target_size[1] + (rows + 1) * padding
    
    grid = Image.new("RGB", (grid_width, grid_height), background_color)
    
    for idx, img in enumerate(resized_images):
        row = idx // cols
        col = idx % cols
        x = padding + col * (target_size[0] + padding)
        y = padding + row * (target_size[1] + padding)
        grid.paste(img, (x, y))
    
    return grid


def format_timestamp(dt: Optional[datetime] = None) -> str:
    """Format a datetime for display."""
    if dt is None:
        dt = datetime.now()
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def sanitize_filename(filename: str) -> str:
    """Sanitize a filename to be safe for saving."""
    # Remove/replace unsafe characters
    unsafe_chars = '<>:"/\\|?*'
    for char in unsafe_chars:
        filename = filename.replace(char, '_')
    return filename


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure a directory exists, creating it if necessary."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_device_info() -> Dict[str, Any]:
    """Get information about available compute devices."""
    import torch
    
    info = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": 0,
        "cuda_devices": [],
        "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
    }
    
    if torch.cuda.is_available():
        info["cuda_device_count"] = torch.cuda.device_count()
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["cuda_devices"].append({
                "name": props.name,
                "total_memory_gb": props.total_memory / (1024**3),
                "major": props.major,
                "minor": props.minor,
            })
    
    return info


def estimate_memory_usage(model_name: str) -> Dict[str, float]:
    """
    Estimate memory requirements for a model.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Dictionary with memory estimates in GB
    """
    # Approximate memory requirements
    estimates = {
        "medgemma-4b-it": {"bf16": 8, "fp16": 8, "4bit": 3, "8bit": 5},
        "medgemma-4b-pt": {"bf16": 8, "fp16": 8, "4bit": 3, "8bit": 5},
        "medgemma-27b-it": {"bf16": 54, "fp16": 54, "4bit": 16, "8bit": 30},
        "medgemma-27b-text-it": {"bf16": 54, "fp16": 54, "4bit": 16, "8bit": 30},
    }
    
    return estimates.get(model_name, {"bf16": 10, "fp16": 10, "4bit": 4, "8bit": 6})


def truncate_text(text: str, max_length: int = 500, suffix: str = "...") -> str:
    """Truncate text to a maximum length."""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def format_medical_text(text: str) -> str:
    """
    Format medical text for better readability.
    Handles common formatting issues in medical reports.
    """
    # Normalize whitespace
    lines = text.split('\n')
    formatted_lines = []
    
    for line in lines:
        line = line.strip()
        if line:
            formatted_lines.append(line)
    
    return '\n'.join(formatted_lines)


class Timer:
    """Simple context manager for timing operations."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
        
    def __enter__(self):
        self.start_time = datetime.now()
        return self
        
    def __exit__(self, *args):
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        print(f"{self.name} completed in {duration:.2f} seconds")
        
    @property
    def duration(self) -> float:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return 0.0


class RateLimiter:
    """Simple rate limiter for API calls."""
    
    def __init__(self, max_calls: int, period_seconds: float = 60.0):
        self.max_calls = max_calls
        self.period = period_seconds
        self.calls = []
        
    def can_call(self) -> bool:
        """Check if a call can be made."""
        now = datetime.now()
        self.calls = [t for t in self.calls if (now - t).total_seconds() < self.period]
        return len(self.calls) < self.max_calls
        
    def record_call(self):
        """Record that a call was made."""
        self.calls.append(datetime.now())
        
    def wait_time(self) -> float:
        """Get the time to wait before next call is allowed."""
        if self.can_call():
            return 0.0
        oldest_call = min(self.calls)
        return self.period - (datetime.now() - oldest_call).total_seconds()
