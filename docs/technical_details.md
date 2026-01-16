# Technical Documentation

## Architecture Overview

This document provides detailed technical documentation for the MedGemma Radiology Assistant application.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Presentation Layer                             │
│  ┌──────────────────────┐  ┌──────────────────────┐                     │
│  │   Gradio Interface   │  │ Streamlit Interface  │                     │
│  │      (app.py)        │  │  (streamlit_app.py)  │                     │
│  └──────────────────────┘  └──────────────────────┘                     │
├─────────────────────────────────────────────────────────────────────────┤
│                           Application Layer                              │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                  Agentic Orchestrator (agents.py)                 │   │
│  │  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐              │   │
│  │  │  Radiology   │ │   Triage     │ │  Summarizer  │              │   │
│  │  │    Agent     │ │   Agent      │ │    Agent     │              │   │
│  │  └──────────────┘ └──────────────┘ └──────────────┘              │   │
│  └──────────────────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────────────────┤
│                             Core Layer                                   │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                    MedGemmaModel (model.py)                       │   │
│  │  - Model loading and management                                   │   │
│  │  - Inference with images and text                                 │   │
│  │  - Task-specific methods (analyze, report, qa)                    │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│  ┌─────────────────────┐  ┌─────────────────────┐                       │
│  │  Prompts (prompts.py)│  │  Utils (utils.py)   │                       │
│  │  - System prompts   │  │  - Image processing │                       │
│  │  - Task templates   │  │  - Data validation  │                       │
│  └─────────────────────┘  └─────────────────────┘                       │
├─────────────────────────────────────────────────────────────────────────┤
│                           Model Layer                                    │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │              MedGemma 4B IT (google/medgemma-4b-it)               │   │
│  │  - Hugging Face Transformers                                      │   │
│  │  - Optional: 4-bit/8-bit quantization                             │   │
│  │  - Flash Attention 2 support                                      │   │
│  └──────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Model Wrapper (`src/model.py`)

The `MedGemmaModel` class provides a high-level interface to MedGemma:

```python
class MedGemmaModel:
    """
    Key methods:
    - load(): Load model and processor
    - generate(): General text/image generation
    - analyze_xray(): Specialized X-ray analysis
    - generate_report(): Radiology report generation
    - answer_question(): Medical Q&A
    """
```

**Key Features:**
- Lazy loading for efficient memory management
- Support for multiple quantization modes (4-bit, 8-bit, full precision)
- Automatic device selection (CUDA, MPS, CPU)
- Configurable generation parameters

### 2. Agentic System (`src/agents.py`)

The agentic system implements the Multi-Agent architecture:

```python
class MedicalAgentOrchestrator:
    """
    Orchestrates multiple agents for complex workflows.
    
    Default Agents:
    - RadiologyAgent: Image analysis
    - TriageAgent: Urgency assessment
    - SummarizerAgent: Report summarization
    
    Default Workflows:
    - full_analysis: radiology -> triage -> summarizer
    - quick_screen: radiology -> summarizer
    """
```

**Agent Communication:**
- Agents communicate via `AgentState` objects
- Each agent adds messages with role, content, and metadata
- Results are accumulated in `state.results`

### 3. Prompt Engineering (`src/prompts.py`)

Carefully crafted prompts for medical AI tasks:

```python
# System prompts for different roles
SYSTEM_PROMPTS = {
    "radiologist": "...",
    "clinician": "...",
    "educator": "...",
}

# Task-specific prompts for different image types
ANALYSIS_PROMPTS = {
    "chest_xray": "...",
    "dermatology": "...",
    "pathology": "...",
    "ophthalmology": "...",
}
```

## Deployment Configurations

### Local Development

```bash
# Standard setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860
CMD ["python", "app.py"]
```

### GPU Docker Deployment

```dockerfile
FROM nvidia/cuda:12.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y python3 python3-pip
WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY . .

ENV NVIDIA_VISIBLE_DEVICES=all
EXPOSE 7860
CMD ["python3", "app.py"]
```

### Hugging Face Spaces

```yaml
# spaces.yaml
title: MedGemma Radiology Assistant
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
hardware: t4-medium  # or a10g-small for better performance
```

## Performance Optimization

### Memory Optimization

```python
# 4-bit quantization (recommended for limited VRAM)
model = create_model("medgemma-4b-it", quantization="4bit")
# Reduces memory from ~8GB to ~3GB

# 8-bit quantization (balanced)
model = create_model("medgemma-4b-it", quantization="8bit")
# Reduces memory to ~5GB
```

### Inference Optimization

```python
# Enable Flash Attention 2 (if available)
model = create_model("medgemma-4b-it", use_flash_attention=True)

# Use bfloat16 for better performance on modern GPUs
model = create_model("medgemma-4b-it", torch_dtype=torch.bfloat16)
```

### Batching for Throughput

```python
# Process multiple images in batch (future enhancement)
async def batch_analyze(images: List[Image.Image]) -> List[str]:
    tasks = [analyze_image_async(img) for img in images]
    return await asyncio.gather(*tasks)
```

## API Reference

### MedGemmaModel

| Method | Parameters | Returns | Description |
|--------|------------|---------|-------------|
| `load()` | None | None | Load model into memory |
| `unload()` | None | None | Free model memory |
| `generate()` | prompt, image, system_prompt, max_new_tokens, temperature, top_p, do_sample | str | Generate response |
| `analyze_xray()` | image, additional_context | Dict[str, str] | Analyze chest X-ray |
| `generate_report()` | image, study_type, clinical_history | str | Generate radiology report |
| `answer_question()` | question, image, context | str | Answer medical question |

### MedicalAgentOrchestrator

| Method | Parameters | Returns | Description |
|--------|------------|---------|-------------|
| `register_agent()` | name, agent | None | Register a new agent |
| `register_workflow()` | name, agent_sequence | None | Register a workflow |
| `run_workflow()` | workflow_name, input_data, initial_state | AgentState | Run a complete workflow |
| `run_single_agent()` | agent_name, input_data, state | AgentState | Run a single agent |

## Testing

### Unit Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### Manual Testing

```python
# Test model loading
from src.model import create_model
model = create_model("medgemma-4b-it", quantization="4bit")

# Test image analysis
result = model.analyze_xray(
    "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
)
print(result)
```

## Error Handling

The application implements comprehensive error handling:

```python
try:
    result = model.generate(prompt=prompt, image=image)
except torch.cuda.OutOfMemoryError:
    # Handle GPU memory issues
    model.unload()
    torch.cuda.empty_cache()
    # Retry with reduced batch size or quantization
except Exception as e:
    # Log and return user-friendly error
    logger.error(f"Generation failed: {e}")
    return f"Error: {str(e)}"
```

## Security Considerations

### Data Privacy
- All processing happens locally (no external API calls)
- Images are processed in memory and not persisted
- No patient data is logged or stored

### Model Security
- Model weights are loaded from trusted source (Hugging Face)
- Input validation prevents injection attacks
- Rate limiting prevents abuse

### Deployment Security
- HTTPS recommended for production
- Authentication can be added via Gradio/Streamlit
- API keys should be stored securely (environment variables)

## Future Enhancements

1. **Fine-tuning Pipeline**: Add support for fine-tuning on custom datasets
2. **DICOM Support**: Direct integration with PACS systems
3. **Multi-image Analysis**: Compare current and prior studies
4. **FHIR Integration**: Connect with EHR systems
5. **Voice Input**: Add MedASR for voice-based interaction
6. **Batch Processing**: Process multiple studies efficiently
