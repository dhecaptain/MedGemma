"""
MedGemma Impact Challenge - Gradio Demo Application

A comprehensive demo application showcasing MedGemma's capabilities for
medical image analysis, report generation, and clinical Q&A.
"""

import os
import gradio as gr
from PIL import Image
from typing import Optional, Tuple, List
import torch

# Set environment variables before imports
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Import local modules
from src.model import MedGemmaModel, create_model
from src.agents import MedicalAgentOrchestrator, create_orchestrator, AgentState
from src.prompts import get_system_prompt, get_analysis_prompt


# Global model instance (lazy loaded)
_model: Optional[MedGemmaModel] = None
_orchestrator: Optional[MedicalAgentOrchestrator] = None


def get_model() -> MedGemmaModel:
    """Get or create the model instance."""
    global _model
    if _model is None:
        # Use 4-bit quantization for lower memory usage
        _model = create_model(
            "medgemma-4b-it",
            quantization="4bit",
            load_immediately=True,
        )
    return _model


def get_orchestrator() -> MedicalAgentOrchestrator:
    """Get or create the orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = create_orchestrator(get_model())
    return _orchestrator


# ============================================================================
# Core Functions
# ============================================================================

def analyze_image(
    image: Optional[Image.Image],
    image_type: str,
    clinical_history: str,
    analysis_depth: str,
) -> str:
    """
    Analyze a medical image.
    
    Args:
        image: The uploaded image
        image_type: Type of medical image
        clinical_history: Patient's clinical history
        analysis_depth: Quick, Standard, or Comprehensive
        
    Returns:
        Analysis results as text
    """
    if image is None:
        return "⚠️ Please upload an image to analyze."
    
    try:
        model = get_model()
        
        # Adjust parameters based on depth
        max_tokens = {"Quick": 256, "Standard": 512, "Comprehensive": 1024}[analysis_depth]
        
        # Get appropriate prompt
        prompt_map = {
            "Chest X-Ray": "chest_xray",
            "CT Scan": "chest_xray",  # Reuse for now
            "MRI": "chest_xray",
            "Dermatology": "dermatology",
            "Pathology/Histology": "pathology",
            "Ophthalmology": "ophthalmology",
        }
        
        analysis_prompt = get_analysis_prompt(prompt_map.get(image_type, "chest_xray"))
        
        context = f"Clinical History: {clinical_history}\n\n" if clinical_history else ""
        full_prompt = f"{context}{analysis_prompt}"
        
        result = model.generate(
            prompt=full_prompt,
            image=image,
            system_prompt=get_system_prompt("radiologist"),
            max_new_tokens=max_tokens,
            temperature=0.3,
        )
        
        disclaimer = "\n\n---\n⚠️ **Disclaimer**: This analysis is for educational/demonstration purposes only and requires verification by a qualified healthcare professional."
        
        return result + disclaimer
        
    except Exception as e:
        return f"❌ Error analyzing image: {str(e)}"


def generate_report(
    image: Optional[Image.Image],
    study_type: str,
    clinical_history: str,
    comparison_available: bool,
) -> str:
    """Generate a radiology report."""
    if image is None:
        return "⚠️ Please upload an image to generate a report."
    
    try:
        model = get_model()
        
        comparison = "No prior studies available for comparison." if not comparison_available else "Comparison with prior studies should be performed."
        
        prompt = f"""Generate a comprehensive radiology report for this {study_type}.

Clinical History: {clinical_history if clinical_history else "Not provided"}
Comparison: {comparison}

Format the report with the following sections:
1. EXAMINATION
2. TECHNIQUE
3. COMPARISON
4. FINDINGS (systematic and thorough)
5. IMPRESSION (numbered list of key findings)

Use professional radiology reporting conventions."""

        result = model.generate(
            prompt=prompt,
            image=image,
            system_prompt=get_system_prompt("radiologist"),
            max_new_tokens=1024,
            temperature=0.2,
        )
        
        return result
        
    except Exception as e:
        return f"❌ Error generating report: {str(e)}"


def answer_question(
    image: Optional[Image.Image],
    question: str,
    include_image: bool,
) -> str:
    """Answer a medical question."""
    if not question.strip():
        return "⚠️ Please enter a question."
    
    try:
        model = get_model()
        
        result = model.answer_question(
            question=question,
            image=image if include_image else None,
        )
        
        return result
        
    except Exception as e:
        return f"❌ Error answering question: {str(e)}"


def run_agentic_workflow(
    image: Optional[Image.Image],
    symptoms: str,
    clinical_history: str,
    vital_signs_str: str,
    workflow_type: str,
) -> Tuple[str, str, str]:
    """
    Run an agentic workflow for comprehensive analysis.
    
    Returns radiology analysis, triage assessment, and summary.
    """
    try:
        orchestrator = get_orchestrator()
        
        # Parse vital signs
        vital_signs = {}
        if vital_signs_str.strip():
            for line in vital_signs_str.split("\n"):
                if ":" in line:
                    key, value = line.split(":", 1)
                    try:
                        vital_signs[key.strip()] = float(value.strip())
                    except ValueError:
                        vital_signs[key.strip()] = value.strip()
        
        input_data = {
            "image": image,
            "modality": "chest_xray",
            "symptoms": symptoms,
            "history": clinical_history,
            "vital_signs": vital_signs,
        }
        
        workflow = "full_analysis" if workflow_type == "Full Analysis" else "quick_screen"
        result = orchestrator.run_workflow(workflow, input_data)
        
        if result.error:
            return f"❌ Error: {result.error}", "", ""
        
        radiology = result.results.get("radiology_analysis", "No radiology analysis available")
        triage = result.results.get("triage_assessment", "No triage assessment available")
        summary = result.results.get("summary", "No summary available")
        
        return radiology, triage, summary
        
    except Exception as e:
        return f"❌ Error: {str(e)}", "", ""


# ============================================================================
# Build the Gradio Interface
# ============================================================================

def create_demo():
    """Create and return the Gradio demo interface."""
    
    # Custom CSS for better styling
    custom_css = """
    .disclaimer {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 12px;
        margin: 10px 0;
    }
    .header-text {
        text-align: center;
        margin-bottom: 20px;
    }
    """
    
    with gr.Blocks(
        title="MedGemma Impact Challenge Demo",
        theme=gr.themes.Soft(),
        css=custom_css,
    ) as demo:
        
        # Header
        gr.Markdown("""
        # 🏥 MedGemma Radiology Assistant
        
        **An AI-powered assistant for medical image analysis using Google's MedGemma**
        
        This demo showcases the capabilities of MedGemma for:
        - Medical image analysis
        - Radiology report generation  
        - Clinical question answering
        - Agentic workflows for comprehensive analysis
        
        ⚠️ **Disclaimer**: This is a demonstration for the MedGemma Impact Challenge. 
        All outputs require verification by qualified healthcare professionals and should 
        not be used for clinical decision-making.
        """, elem_classes=["header-text"])
        
        # Tabs for different functionalities
        with gr.Tabs():
            
            # Tab 1: Image Analysis
            with gr.TabItem("🔬 Image Analysis"):
                gr.Markdown("### Analyze Medical Images")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        img_input = gr.Image(
                            label="Upload Medical Image",
                            type="pil",
                            height=400,
                        )
                        image_type = gr.Dropdown(
                            choices=[
                                "Chest X-Ray",
                                "CT Scan",
                                "MRI",
                                "Dermatology",
                                "Pathology/Histology",
                                "Ophthalmology",
                            ],
                            value="Chest X-Ray",
                            label="Image Type",
                        )
                        clinical_history = gr.Textbox(
                            label="Clinical History (Optional)",
                            placeholder="Enter relevant clinical history...",
                            lines=3,
                        )
                        analysis_depth = gr.Radio(
                            choices=["Quick", "Standard", "Comprehensive"],
                            value="Standard",
                            label="Analysis Depth",
                        )
                        analyze_btn = gr.Button("🔍 Analyze Image", variant="primary")
                        
                    with gr.Column(scale=1):
                        analysis_output = gr.Markdown(
                            label="Analysis Results",
                            value="Upload an image and click 'Analyze' to see results.",
                        )
                
                analyze_btn.click(
                    fn=analyze_image,
                    inputs=[img_input, image_type, clinical_history, analysis_depth],
                    outputs=analysis_output,
                )
                
                # Example images
                gr.Examples(
                    examples=[
                        ["https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"],
                    ],
                    inputs=img_input,
                    label="Example Images",
                )
            
            # Tab 2: Report Generation
            with gr.TabItem("📝 Report Generation"):
                gr.Markdown("### Generate Radiology Reports")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        report_img = gr.Image(
                            label="Upload Medical Image",
                            type="pil",
                            height=400,
                        )
                        study_type = gr.Dropdown(
                            choices=[
                                "Chest X-Ray (PA and Lateral)",
                                "Chest X-Ray (Portable)",
                                "CT Chest without contrast",
                                "CT Chest with contrast",
                                "MRI Brain without contrast",
                            ],
                            value="Chest X-Ray (PA and Lateral)",
                            label="Study Type",
                        )
                        report_history = gr.Textbox(
                            label="Clinical History",
                            placeholder="e.g., 65-year-old male with cough and dyspnea",
                            lines=2,
                        )
                        comparison_available = gr.Checkbox(
                            label="Prior studies available for comparison",
                            value=False,
                        )
                        generate_btn = gr.Button("📄 Generate Report", variant="primary")
                        
                    with gr.Column(scale=1):
                        report_output = gr.Markdown(
                            label="Generated Report",
                            value="Upload an image and click 'Generate Report' to see results.",
                        )
                
                generate_btn.click(
                    fn=generate_report,
                    inputs=[report_img, study_type, report_history, comparison_available],
                    outputs=report_output,
                )
            
            # Tab 3: Q&A
            with gr.TabItem("❓ Medical Q&A"):
                gr.Markdown("### Ask Questions About Medical Images or Topics")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        qa_img = gr.Image(
                            label="Upload Image (Optional)",
                            type="pil",
                            height=300,
                        )
                        include_image = gr.Checkbox(
                            label="Include image in question",
                            value=True,
                        )
                        
                    with gr.Column(scale=1):
                        question_input = gr.Textbox(
                            label="Your Question",
                            placeholder="What findings are visible in this image?",
                            lines=3,
                        )
                        ask_btn = gr.Button("🤔 Ask Question", variant="primary")
                        answer_output = gr.Markdown(
                            label="Answer",
                            value="Enter a question and click 'Ask' to get an answer.",
                        )
                
                ask_btn.click(
                    fn=answer_question,
                    inputs=[qa_img, question_input, include_image],
                    outputs=answer_output,
                )
                
                # Example questions
                gr.Examples(
                    examples=[
                        ["What are the signs of pneumonia on a chest X-ray?"],
                        ["How do you differentiate between viral and bacterial pneumonia?"],
                        ["What is the significance of cardiomegaly?"],
                    ],
                    inputs=question_input,
                    label="Example Questions",
                )
            
            # Tab 4: Agentic Workflow
            with gr.TabItem("🤖 Agentic Workflow"):
                gr.Markdown("""
                ### Comprehensive Analysis with Multiple AI Agents
                
                This workflow combines multiple specialized agents:
                1. **Radiology Agent**: Analyzes the medical image
                2. **Triage Agent**: Assesses urgency based on findings and symptoms
                3. **Summarizer Agent**: Creates a concise summary
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        agent_img = gr.Image(
                            label="Upload Medical Image",
                            type="pil",
                            height=300,
                        )
                        symptoms_input = gr.Textbox(
                            label="Current Symptoms",
                            placeholder="e.g., Cough for 5 days, fever, shortness of breath",
                            lines=2,
                        )
                        agent_history = gr.Textbox(
                            label="Clinical History",
                            placeholder="e.g., History of COPD, current smoker",
                            lines=2,
                        )
                        vitals_input = gr.Textbox(
                            label="Vital Signs (one per line, format: name: value)",
                            placeholder="Temperature: 38.5\nHeart Rate: 95\nOxygen Saturation: 94",
                            lines=4,
                        )
                        workflow_type = gr.Radio(
                            choices=["Full Analysis", "Quick Screen"],
                            value="Full Analysis",
                            label="Workflow Type",
                        )
                        run_workflow_btn = gr.Button("🚀 Run Workflow", variant="primary")
                        
                    with gr.Column(scale=1):
                        with gr.Accordion("📊 Radiology Analysis", open=True):
                            radiology_output = gr.Markdown("")
                        with gr.Accordion("🚨 Triage Assessment", open=True):
                            triage_output = gr.Markdown("")
                        with gr.Accordion("📋 Summary", open=True):
                            summary_output = gr.Markdown("")
                
                run_workflow_btn.click(
                    fn=run_agentic_workflow,
                    inputs=[agent_img, symptoms_input, agent_history, vitals_input, workflow_type],
                    outputs=[radiology_output, triage_output, summary_output],
                )
        
        # Footer
        gr.Markdown("""
        ---
        ### About This Demo
        
        This application was built for the [MedGemma Impact Challenge](https://www.kaggle.com/competitions/med-gemma-impact-challenge) 
        using Google's MedGemma model from the Health AI Developer Foundations (HAI-DEF).
        
        **Resources:**
        - [MedGemma on Hugging Face](https://huggingface.co/google/medgemma-4b-it)
        - [HAI-DEF Documentation](https://developers.google.com/health-ai-developer-foundations)
        - [Competition Page](https://www.kaggle.com/competitions/med-gemma-impact-challenge)
        
        **License:** CC BY 4.0 | **Model:** MedGemma 4B IT
        """)
    
    return demo


# Main entry point
if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
