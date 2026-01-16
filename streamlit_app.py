"""
MedGemma Impact Challenge - Streamlit Demo Application

Alternative demo interface using Streamlit for showcasing MedGemma capabilities.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from PIL import Image
import requests
from io import BytesIO
from typing import Optional

# Configure page
st.set_page_config(
    page_title="MedGemma Radiology Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================
# Session State and Model Loading
# ============================================================================

@st.cache_resource
def load_model():
    """Load and cache the MedGemma model."""
    from src.model import create_model
    
    with st.spinner("Loading MedGemma model... This may take a few minutes."):
        model = create_model(
            "medgemma-4b-it",
            quantization="4bit",
            load_immediately=True,
        )
    return model


@st.cache_resource
def load_orchestrator():
    """Load and cache the orchestrator."""
    from src.agents import create_orchestrator
    
    model = load_model()
    return create_orchestrator(model)


def load_image_from_url(url: str) -> Image.Image:
    """Load an image from a URL."""
    response = requests.get(url, headers={"User-Agent": "MedGemma-Demo"}, stream=True)
    return Image.open(BytesIO(response.content))


# ============================================================================
# UI Components
# ============================================================================

def render_header():
    """Render the application header."""
    st.markdown("""
    # 🏥 MedGemma Radiology Assistant
    
    **AI-powered medical image analysis using Google's MedGemma**
    
    ---
    """)
    
    # Disclaimer
    st.warning("""
    ⚠️ **Disclaimer**: This is a demonstration application for the MedGemma Impact Challenge. 
    All outputs are for educational purposes only and require verification by qualified 
    healthcare professionals. This tool should not be used for clinical decision-making.
    """)


def render_sidebar():
    """Render the sidebar with settings and information."""
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        
        # Model settings
        st.markdown("### Model Configuration")
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.1,
            help="Lower values produce more focused outputs",
        )
        max_tokens = st.slider(
            "Max Tokens",
            min_value=128,
            max_value=2048,
            value=512,
            step=128,
            help="Maximum length of generated response",
        )
        
        st.markdown("---")
        
        # Information
        st.markdown("### 📚 Resources")
        st.markdown("""
        - [MedGemma Model](https://huggingface.co/google/medgemma-4b-it)
        - [HAI-DEF](https://developers.google.com/health-ai-developer-foundations)
        - [Competition](https://kaggle.com/competitions/med-gemma-impact-challenge)
        """)
        
        st.markdown("---")
        
        # Model info
        st.markdown("### 🤖 Model Info")
        st.markdown("""
        - **Model**: MedGemma 4B IT
        - **Quantization**: 4-bit
        - **Context Length**: 128K tokens
        """)
        
    return {"temperature": temperature, "max_tokens": max_tokens}


def render_image_analysis_tab():
    """Render the image analysis tab."""
    st.markdown("## 🔬 Medical Image Analysis")
    st.markdown("Upload a medical image for AI-powered analysis.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Image upload
        uploaded_file = st.file_uploader(
            "Upload Medical Image",
            type=["png", "jpg", "jpeg", "webp"],
            help="Supported formats: PNG, JPG, JPEG, WebP",
        )
        
        # Or use example
        use_example = st.checkbox("Use example chest X-ray")
        
        if use_example:
            image = load_image_from_url(
                "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png"
            )
            st.image(image, caption="Example Chest X-Ray", use_column_width=True)
        elif uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
        else:
            image = None
        
        # Settings
        image_type = st.selectbox(
            "Image Type",
            ["Chest X-Ray", "CT Scan", "MRI", "Dermatology", "Pathology", "Ophthalmology"],
        )
        
        clinical_history = st.text_area(
            "Clinical History (Optional)",
            placeholder="Enter relevant clinical history...",
            height=100,
        )
        
        analyze_button = st.button("🔍 Analyze Image", type="primary", use_container_width=True)
    
    with col2:
        st.markdown("### Analysis Results")
        
        if analyze_button and image is not None:
            model = load_model()
            
            with st.spinner("Analyzing image..."):
                from src.prompts import get_system_prompt, get_analysis_prompt
                
                prompt_map = {
                    "Chest X-Ray": "chest_xray",
                    "CT Scan": "chest_xray",
                    "MRI": "chest_xray",
                    "Dermatology": "dermatology",
                    "Pathology": "pathology",
                    "Ophthalmology": "ophthalmology",
                }
                
                analysis_prompt = get_analysis_prompt(prompt_map.get(image_type, "chest_xray"))
                context = f"Clinical History: {clinical_history}\n\n" if clinical_history else ""
                
                result = model.generate(
                    prompt=f"{context}{analysis_prompt}",
                    image=image,
                    system_prompt=get_system_prompt("radiologist"),
                    max_new_tokens=1024,
                    temperature=0.3,
                )
                
                st.markdown(result)
                
                st.info("⚠️ This analysis requires verification by a qualified healthcare professional.")
        
        elif analyze_button:
            st.error("Please upload an image or select the example image.")
        else:
            st.info("Upload an image and click 'Analyze Image' to see results.")


def render_report_generation_tab():
    """Render the report generation tab."""
    st.markdown("## 📝 Radiology Report Generation")
    st.markdown("Generate professional radiology reports from medical images.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload Medical Image",
            type=["png", "jpg", "jpeg", "webp"],
            key="report_uploader",
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
        else:
            image = None
        
        study_type = st.selectbox(
            "Study Type",
            [
                "Chest X-Ray (PA and Lateral)",
                "Chest X-Ray (Portable)",
                "CT Chest without contrast",
                "CT Chest with contrast",
            ],
        )
        
        clinical_history = st.text_area(
            "Clinical History",
            placeholder="e.g., 65-year-old male with cough and dyspnea",
            height=100,
            key="report_history",
        )
        
        comparison_available = st.checkbox("Prior studies available for comparison")
        
        generate_button = st.button("📄 Generate Report", type="primary", use_container_width=True)
    
    with col2:
        st.markdown("### Generated Report")
        
        if generate_button and image is not None:
            model = load_model()
            
            with st.spinner("Generating report..."):
                comparison = "No prior studies available." if not comparison_available else "Comparison with prior studies should be performed."
                
                prompt = f"""Generate a comprehensive radiology report for this {study_type}.

Clinical History: {clinical_history if clinical_history else "Not provided"}
Comparison: {comparison}

Format with: EXAMINATION, TECHNIQUE, COMPARISON, FINDINGS, IMPRESSION"""

                from src.prompts import get_system_prompt
                
                result = model.generate(
                    prompt=prompt,
                    image=image,
                    system_prompt=get_system_prompt("radiologist"),
                    max_new_tokens=1024,
                    temperature=0.2,
                )
                
                st.markdown(result)
        
        elif generate_button:
            st.error("Please upload an image.")
        else:
            st.info("Upload an image and click 'Generate Report' to create a report.")


def render_qa_tab():
    """Render the Q&A tab."""
    st.markdown("## ❓ Medical Q&A")
    st.markdown("Ask questions about medical images or general medical topics.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload Image (Optional)",
            type=["png", "jpg", "jpeg", "webp"],
            key="qa_uploader",
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
        else:
            image = None
        
        include_image = st.checkbox("Include image in question", value=True)
        
        question = st.text_area(
            "Your Question",
            placeholder="What findings are visible in this image?",
            height=100,
        )
        
        # Example questions
        st.markdown("**Example Questions:**")
        example_questions = [
            "What are the signs of pneumonia on a chest X-ray?",
            "How do you differentiate between viral and bacterial pneumonia?",
            "What is the significance of cardiomegaly?",
        ]
        
        for eq in example_questions:
            if st.button(eq, key=f"eq_{eq[:20]}"):
                question = eq
        
        ask_button = st.button("🤔 Ask Question", type="primary", use_container_width=True)
    
    with col2:
        st.markdown("### Answer")
        
        if ask_button and question:
            model = load_model()
            
            with st.spinner("Generating answer..."):
                result = model.answer_question(
                    question=question,
                    image=image if include_image else None,
                )
                
                st.markdown(result)
        
        elif ask_button:
            st.error("Please enter a question.")
        else:
            st.info("Enter a question and click 'Ask Question' to get an answer.")


def render_agentic_tab():
    """Render the agentic workflow tab."""
    st.markdown("## 🤖 Agentic Workflow")
    st.markdown("""
    Run a comprehensive analysis using multiple AI agents:
    1. **Radiology Agent**: Analyzes the medical image
    2. **Triage Agent**: Assesses urgency based on findings
    3. **Summarizer Agent**: Creates a concise summary
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload Medical Image",
            type=["png", "jpg", "jpeg", "webp"],
            key="agent_uploader",
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
        else:
            image = None
        
        symptoms = st.text_area(
            "Current Symptoms",
            placeholder="e.g., Cough for 5 days, fever, shortness of breath",
            height=80,
        )
        
        clinical_history = st.text_area(
            "Clinical History",
            placeholder="e.g., History of COPD, current smoker",
            height=80,
            key="agent_history",
        )
        
        vitals = st.text_area(
            "Vital Signs (one per line)",
            placeholder="Temperature: 38.5\nHeart Rate: 95\nOxygen Saturation: 94",
            height=100,
        )
        
        workflow_type = st.radio(
            "Workflow Type",
            ["Full Analysis", "Quick Screen"],
            horizontal=True,
        )
        
        run_button = st.button("🚀 Run Workflow", type="primary", use_container_width=True)
    
    with col2:
        if run_button:
            orchestrator = load_orchestrator()
            
            # Parse vital signs
            vital_signs = {}
            if vitals.strip():
                for line in vitals.split("\n"):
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
            
            with st.spinner("Running agentic workflow..."):
                result = orchestrator.run_workflow(workflow, input_data)
            
            if result.error:
                st.error(f"Error: {result.error}")
            else:
                with st.expander("📊 Radiology Analysis", expanded=True):
                    st.markdown(result.results.get("radiology_analysis", "N/A"))
                
                if "triage_assessment" in result.results:
                    with st.expander("🚨 Triage Assessment", expanded=True):
                        st.markdown(result.results.get("triage_assessment", "N/A"))
                
                with st.expander("📋 Summary", expanded=True):
                    st.markdown(result.results.get("summary", "N/A"))
        else:
            st.info("Configure the inputs and click 'Run Workflow' to start.")


# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main application entry point."""
    render_header()
    settings = render_sidebar()
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔬 Image Analysis",
        "📝 Report Generation",
        "❓ Medical Q&A",
        "🤖 Agentic Workflow",
    ])
    
    with tab1:
        render_image_analysis_tab()
    
    with tab2:
        render_report_generation_tab()
    
    with tab3:
        render_qa_tab()
    
    with tab4:
        render_agentic_tab()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Built for the [MedGemma Impact Challenge](https://www.kaggle.com/competitions/med-gemma-impact-challenge)**
    
    Using [MedGemma](https://huggingface.co/google/medgemma-4b-it) from Google's Health AI Developer Foundations
    
    License: CC BY 4.0
    """)


if __name__ == "__main__":
    main()
