"""
MedGemma Model Wrapper

This module provides a high-level interface to MedGemma models for medical
image and text comprehension tasks.
"""

import torch
from PIL import Image
from typing import Optional, Union, List, Dict, Any
import requests
from io import BytesIO


class MedGemmaModel:
    """
    Wrapper class for MedGemma models.
    
    Supports both MedGemma 4B (multimodal) and MedGemma 27B variants.
    """
    
    AVAILABLE_MODELS = {
        "medgemma-4b-it": "google/medgemma-4b-it",
        "medgemma-4b-pt": "google/medgemma-4b-pt",
        "medgemma-27b-it": "google/medgemma-27b-it",
        "medgemma-27b-text-it": "google/medgemma-27b-text-it",
        "medgemma-1.5-4b-it": "google/medgemma-1.5-4b-it",
    }
    
    def __init__(
        self,
        model_name: str = "medgemma-4b-it",
        device: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        use_flash_attention: bool = True,
        quantization: Optional[str] = None,  # "4bit" or "8bit"
    ):
        """
        Initialize MedGemma model.
        
        Args:
            model_name: Name of the model to use
            device: Device to use ("auto", "cuda", "cpu")
            torch_dtype: Torch dtype for model weights
            use_flash_attention: Whether to use flash attention
            quantization: Optional quantization ("4bit", "8bit", or None)
        """
        self.model_name = model_name
        self.model_id = self.AVAILABLE_MODELS.get(model_name, model_name)
        self.device = device
        self.torch_dtype = torch_dtype
        self.use_flash_attention = use_flash_attention
        self.quantization = quantization
        
        self.model = None
        self.processor = None
        self._is_loaded = False
        
    def load(self):
        """Load the model and processor."""
        if self._is_loaded:
            return
            
        from transformers import AutoProcessor, AutoModelForImageTextToText
        
        # Build model kwargs
        model_kwargs = {
            "torch_dtype": self.torch_dtype,
            "device_map": self.device,
        }
        
        # Add flash attention if available
        if self.use_flash_attention:
            try:
                model_kwargs["attn_implementation"] = "flash_attention_2"
            except Exception:
                pass  # Flash attention not available
        
        # Add quantization config if specified
        if self.quantization:
            from transformers import BitsAndBytesConfig
            
            if self.quantization == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=self.torch_dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            elif self.quantization == "8bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                )
        
        print(f"Loading model: {self.model_id}")
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            **model_kwargs
        )
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self._is_loaded = True
        print("Model loaded successfully!")
        
    def unload(self):
        """Unload the model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        self._is_loaded = False
        torch.cuda.empty_cache()
        
    @staticmethod
    def load_image(image_source: Union[str, Image.Image]) -> Image.Image:
        """
        Load an image from various sources.
        
        Args:
            image_source: URL, file path, or PIL Image
            
        Returns:
            PIL Image
        """
        if isinstance(image_source, Image.Image):
            return image_source
        elif isinstance(image_source, str):
            if image_source.startswith(("http://", "https://")):
                response = requests.get(
                    image_source, 
                    headers={"User-Agent": "MedGemma-Demo"},
                    stream=True
                )
                return Image.open(BytesIO(response.content))
            else:
                return Image.open(image_source)
        else:
            raise ValueError(f"Unsupported image source type: {type(image_source)}")
    
    def generate(
        self,
        prompt: str,
        image: Optional[Union[str, Image.Image, List[Union[str, Image.Image]]]] = None,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
        **kwargs
    ) -> str:
        """
        Generate a response from the model.
        
        Args:
            prompt: The user prompt
            image: Optional image(s) to include
            system_prompt: Optional system prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling
            **kwargs: Additional generation parameters
            
        Returns:
            Generated text response
        """
        if not self._is_loaded:
            self.load()
        
        # Build messages
        messages = []
        
        # Add system message if provided
        if system_prompt:
            messages.append({
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}]
            })
        
        # Build user content
        user_content = []
        
        # Add images if provided
        if image is not None:
            images = image if isinstance(image, list) else [image]
            for img in images:
                loaded_image = self.load_image(img)
                user_content.append({"type": "image", "image": loaded_image})
        
        # Add text prompt
        user_content.append({"type": "text", "text": prompt})
        
        messages.append({
            "role": "user",
            "content": user_content
        })
        
        # Process inputs
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device, dtype=self.torch_dtype)
        
        input_len = inputs["input_ids"].shape[-1]
        
        # Generate
        with torch.inference_mode():
            generation = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                do_sample=do_sample,
                **kwargs
            )
            generation = generation[0][input_len:]
        
        # Decode
        response = self.processor.decode(generation, skip_special_tokens=True)
        return response
    
    def analyze_xray(
        self,
        image: Union[str, Image.Image],
        additional_context: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Analyze a chest X-ray image.
        
        Args:
            image: The X-ray image
            additional_context: Optional additional clinical context
            
        Returns:
            Dictionary with analysis results
        """
        system_prompt = """You are an expert radiologist assistant. Analyze the provided 
chest X-ray image and provide a detailed, structured analysis. Be thorough but 
concise. Always note that your analysis is for educational/assistive purposes 
and requires verification by a qualified radiologist."""

        context = ""
        if additional_context:
            context = f"\n\nAdditional clinical context: {additional_context}"
        
        prompt = f"""Please analyze this chest X-ray and provide:

1. **Image Quality Assessment**: Comment on positioning, exposure, and any artifacts
2. **Findings**: Describe any abnormalities or notable features observed
3. **Comparison**: Note if comparison with prior studies would be helpful
4. **Impression**: Summarize the key findings

{context}

Provide your analysis in a structured format."""

        response = self.generate(
            prompt=prompt,
            image=image,
            system_prompt=system_prompt,
            max_new_tokens=1024,
            temperature=0.3,  # Lower temperature for more focused analysis
            do_sample=True,
        )
        
        return {
            "analysis": response,
            "model": self.model_name,
            "disclaimer": "This analysis is for educational/assistive purposes only and requires verification by a qualified radiologist."
        }
    
    def generate_report(
        self,
        image: Union[str, Image.Image],
        study_type: str = "Chest X-Ray",
        clinical_history: Optional[str] = None,
    ) -> str:
        """
        Generate a radiology report for a medical image.
        
        Args:
            image: The medical image
            study_type: Type of imaging study
            clinical_history: Patient's clinical history
            
        Returns:
            Generated radiology report
        """
        system_prompt = """You are an expert radiologist. Generate a professional 
radiology report based on the provided image. Follow standard radiology reporting 
conventions with FINDINGS and IMPRESSION sections."""

        history = clinical_history or "Not provided"
        
        prompt = f"""Generate a radiology report for this {study_type}.

Clinical History: {history}

Please format the report with the following sections:
- TECHNIQUE: Brief description of the imaging technique
- COMPARISON: Note if priors are available
- FINDINGS: Detailed systematic findings
- IMPRESSION: Numbered summary of key findings and recommendations"""

        response = self.generate(
            prompt=prompt,
            image=image,
            system_prompt=system_prompt,
            max_new_tokens=1024,
            temperature=0.3,
            do_sample=True,
        )
        
        return response
    
    def answer_question(
        self,
        question: str,
        image: Optional[Union[str, Image.Image]] = None,
        context: Optional[str] = None,
    ) -> str:
        """
        Answer a medical question, optionally with an image.
        
        Args:
            question: The question to answer
            image: Optional medical image
            context: Optional additional context
            
        Returns:
            Answer to the question
        """
        system_prompt = """You are a knowledgeable medical AI assistant. Provide 
accurate, evidence-based answers to medical questions. Always note that your 
responses are for educational purposes and do not constitute medical advice."""

        prompt_parts = [question]
        if context:
            prompt_parts.insert(0, f"Context: {context}\n\nQuestion:")
        
        response = self.generate(
            prompt="\n".join(prompt_parts),
            image=image,
            system_prompt=system_prompt,
            max_new_tokens=512,
            temperature=0.5,
            do_sample=True,
        )
        
        return response


class MedGemmaPipeline:
    """
    High-level pipeline interface for MedGemma, similar to Transformers pipelines.
    """
    
    def __init__(self, model_name: str = "medgemma-4b-it", **kwargs):
        """Initialize the pipeline with a model."""
        self.model = MedGemmaModel(model_name, **kwargs)
        
    def __call__(
        self,
        prompt: str,
        image: Optional[Union[str, Image.Image]] = None,
        **kwargs
    ) -> str:
        """Run the pipeline."""
        return self.model.generate(prompt=prompt, image=image, **kwargs)


def create_model(
    model_name: str = "medgemma-4b-it",
    load_immediately: bool = True,
    **kwargs
) -> MedGemmaModel:
    """
    Factory function to create a MedGemma model.
    
    Args:
        model_name: Name of the model to create
        load_immediately: Whether to load the model immediately
        **kwargs: Additional arguments passed to MedGemmaModel
        
    Returns:
        MedGemmaModel instance
    """
    model = MedGemmaModel(model_name, **kwargs)
    if load_immediately:
        model.load()
    return model


# Example usage
if __name__ == "__main__":
    # Create and load the model
    model = create_model("medgemma-4b-it", quantization="4bit")
    
    # Example: Analyze a chest X-ray
    image_url = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
    
    result = model.analyze_xray(image_url)
    print("Analysis:", result["analysis"])
    print("\nDisclaimer:", result["disclaimer"])
