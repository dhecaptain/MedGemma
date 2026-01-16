"""
Agentic Workflows for MedGemma

This module implements agentic components for building more complex
AI-powered medical applications. These agents can be used for the
Agentic Workflow Prize track.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable, Union
from enum import Enum
from datetime import datetime
import json

from PIL import Image


class AgentRole(Enum):
    """Roles that agents can play in the medical AI system."""
    RADIOLOGIST = "radiologist"
    CLINICIAN = "clinician"
    TRIAGE = "triage"
    SUMMARIZER = "summarizer"
    EXTRACTOR = "extractor"
    COORDINATOR = "coordinator"


@dataclass
class AgentMessage:
    """A message in the agent communication system."""
    role: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    images: List[Image.Image] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (excluding images)."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "has_images": len(self.images) > 0,
        }


@dataclass
class AgentState:
    """State object for tracking agent execution."""
    messages: List[AgentMessage] = field(default_factory=list)
    current_step: int = 0
    is_complete: bool = False
    error: Optional[str] = None
    results: Dict[str, Any] = field(default_factory=dict)
    
    def add_message(self, message: AgentMessage):
        """Add a message to the state."""
        self.messages.append(message)
        
    def get_last_message(self) -> Optional[AgentMessage]:
        """Get the last message."""
        return self.messages[-1] if self.messages else None


class BaseAgent(ABC):
    """Base class for all agents."""
    
    def __init__(self, name: str, model=None, role: AgentRole = AgentRole.CLINICIAN):
        self.name = name
        self.model = model
        self.role = role
        self.tools: Dict[str, Callable] = {}
        
    def register_tool(self, name: str, func: Callable, description: str = ""):
        """Register a tool that this agent can use."""
        self.tools[name] = {
            "function": func,
            "description": description,
        }
        
    @abstractmethod
    def process(self, state: AgentState, input_data: Dict[str, Any]) -> AgentState:
        """Process input and update state."""
        pass
    
    def __call__(self, state: AgentState, input_data: Dict[str, Any]) -> AgentState:
        """Make the agent callable."""
        return self.process(state, input_data)


class RadiologyAgent(BaseAgent):
    """
    Agent specialized in radiology image analysis.
    
    This agent can analyze medical images and generate radiology reports.
    """
    
    def __init__(self, model, name: str = "RadiologyAgent"):
        super().__init__(name=name, model=model, role=AgentRole.RADIOLOGIST)
        self.supported_modalities = ["chest_xray", "ct", "mri", "ultrasound"]
        
    def process(self, state: AgentState, input_data: Dict[str, Any]) -> AgentState:
        """
        Process a radiology analysis request.
        
        Args:
            state: Current agent state
            input_data: Dict with 'image' and optionally 'modality', 'clinical_history'
        """
        image = input_data.get("image")
        modality = input_data.get("modality", "chest_xray")
        clinical_history = input_data.get("clinical_history", "")
        task = input_data.get("task", "analyze")  # analyze, report, or qa
        
        if image is None:
            state.error = "No image provided"
            return state
            
        # Build the prompt based on task
        if task == "report":
            result = self.model.generate_report(
                image=image,
                study_type=modality,
                clinical_history=clinical_history,
            )
        elif task == "qa" and "question" in input_data:
            result = self.model.answer_question(
                question=input_data["question"],
                image=image,
                context=clinical_history,
            )
        else:
            result = self.model.analyze_xray(
                image=image,
                additional_context=clinical_history,
            )
            result = result.get("analysis", str(result))
        
        # Update state
        message = AgentMessage(
            role=self.role.value,
            content=result,
            metadata={"modality": modality, "task": task},
            images=[image] if isinstance(image, Image.Image) else [],
        )
        state.add_message(message)
        state.results["radiology_analysis"] = result
        state.current_step += 1
        
        return state


class TriageAgent(BaseAgent):
    """
    Agent for medical triage based on symptoms and findings.
    
    This agent assesses urgency and recommends care pathways.
    """
    
    URGENCY_LEVELS = {
        1: "Emergency - Immediate attention required",
        2: "Urgent - Needs attention within hours",
        3: "Semi-urgent - Needs attention within 24 hours",
        4: "Non-urgent - Routine care appropriate",
        5: "Self-care - Can be managed at home",
    }
    
    def __init__(self, model, name: str = "TriageAgent"):
        super().__init__(name=name, model=model, role=AgentRole.TRIAGE)
        
    def process(self, state: AgentState, input_data: Dict[str, Any]) -> AgentState:
        """
        Perform triage assessment.
        
        Args:
            state: Current agent state
            input_data: Dict with 'symptoms', 'vital_signs', 'history'
        """
        symptoms = input_data.get("symptoms", "")
        vital_signs = input_data.get("vital_signs", {})
        history = input_data.get("history", "")
        image = input_data.get("image")
        
        # Get previous analysis if available
        previous_analysis = state.results.get("radiology_analysis", "")
        
        # Build triage prompt
        prompt = f"""Perform a medical triage assessment based on the following information:

SYMPTOMS:
{symptoms}

VITAL SIGNS:
{json.dumps(vital_signs, indent=2) if vital_signs else "Not provided"}

MEDICAL HISTORY:
{history if history else "Not provided"}

IMAGING FINDINGS:
{previous_analysis if previous_analysis else "Not provided"}

Please provide:
1. URGENCY LEVEL (1-5, where 1 is most urgent)
2. KEY CONCERNS identified
3. RECOMMENDED CARE SETTING (Emergency, Urgent Care, Primary Care, Self-care)
4. IMMEDIATE ACTIONS to consider
5. RED FLAGS to watch for

Base your assessment on clinical guidelines and best practices."""

        system_prompt = """You are an experienced emergency medicine triage specialist.
Your role is to assess patient urgency and recommend appropriate care pathways.
Always err on the side of caution for potentially serious conditions.
Your assessment helps prioritize care but does not replace clinical judgment."""

        result = self.model.generate(
            prompt=prompt,
            image=image,
            system_prompt=system_prompt,
            max_new_tokens=768,
            temperature=0.3,
        )
        
        message = AgentMessage(
            role=self.role.value,
            content=result,
            metadata={"symptoms": symptoms[:100]},
        )
        state.add_message(message)
        state.results["triage_assessment"] = result
        state.current_step += 1
        
        return state


class SummarizerAgent(BaseAgent):
    """
    Agent for summarizing medical information.
    
    This agent creates concise summaries of clinical data, reports, and findings.
    """
    
    def __init__(self, model, name: str = "SummarizerAgent"):
        super().__init__(name=name, model=model, role=AgentRole.SUMMARIZER)
        
    def process(self, state: AgentState, input_data: Dict[str, Any]) -> AgentState:
        """
        Summarize medical information.
        
        Args:
            state: Current agent state
            input_data: Dict with 'content' to summarize
        """
        content = input_data.get("content", "")
        summary_type = input_data.get("type", "clinical")  # clinical, patient, handoff
        
        if not content:
            # Summarize all previous messages
            content = "\n\n".join([m.content for m in state.messages])
            
        prompts = {
            "clinical": """Create a concise clinical summary of the following information.
Focus on key findings, diagnoses, and recommendations.""",
            "patient": """Create a patient-friendly summary in plain language.
Avoid medical jargon and explain findings in accessible terms.""",
            "handoff": """Create a structured handoff summary for the next care provider.
Include: Key issues, pending items, and critical follow-ups.""",
        }
        
        prompt = f"""{prompts.get(summary_type, prompts['clinical'])}

CONTENT TO SUMMARIZE:
{content}

Provide a structured, concise summary."""

        result = self.model.generate(
            prompt=prompt,
            system_prompt="You are a medical documentation specialist skilled at creating clear, accurate summaries.",
            max_new_tokens=512,
            temperature=0.3,
        )
        
        message = AgentMessage(
            role=self.role.value,
            content=result,
            metadata={"summary_type": summary_type},
        )
        state.add_message(message)
        state.results["summary"] = result
        state.current_step += 1
        
        return state


class MedicalAgentOrchestrator:
    """
    Orchestrates multiple agents for complex medical AI workflows.
    
    This is the main entry point for the agentic workflow system.
    """
    
    def __init__(self, model):
        self.model = model
        self.agents: Dict[str, BaseAgent] = {}
        self.workflows: Dict[str, List[str]] = {}
        
        # Register default agents
        self._setup_default_agents()
        self._setup_default_workflows()
        
    def _setup_default_agents(self):
        """Set up default agents."""
        self.register_agent("radiology", RadiologyAgent(self.model))
        self.register_agent("triage", TriageAgent(self.model))
        self.register_agent("summarizer", SummarizerAgent(self.model))
        
    def _setup_default_workflows(self):
        """Set up default workflows."""
        self.register_workflow(
            "full_analysis",
            ["radiology", "triage", "summarizer"]
        )
        self.register_workflow(
            "quick_screen",
            ["radiology", "summarizer"]
        )
        
    def register_agent(self, name: str, agent: BaseAgent):
        """Register an agent."""
        self.agents[name] = agent
        
    def register_workflow(self, name: str, agent_sequence: List[str]):
        """Register a workflow as a sequence of agents."""
        self.workflows[name] = agent_sequence
        
    def run_workflow(
        self,
        workflow_name: str,
        input_data: Dict[str, Any],
        initial_state: Optional[AgentState] = None,
    ) -> AgentState:
        """
        Run a complete workflow.
        
        Args:
            workflow_name: Name of the workflow to run
            input_data: Input data for the workflow
            initial_state: Optional initial state
            
        Returns:
            Final agent state
        """
        if workflow_name not in self.workflows:
            raise ValueError(f"Unknown workflow: {workflow_name}")
            
        state = initial_state or AgentState()
        agent_sequence = self.workflows[workflow_name]
        
        for agent_name in agent_sequence:
            if agent_name not in self.agents:
                state.error = f"Unknown agent: {agent_name}"
                return state
                
            agent = self.agents[agent_name]
            
            try:
                state = agent(state, input_data)
            except Exception as e:
                state.error = f"Agent {agent_name} failed: {str(e)}"
                return state
                
            if state.error:
                return state
                
        state.is_complete = True
        return state
        
    def run_single_agent(
        self,
        agent_name: str,
        input_data: Dict[str, Any],
        state: Optional[AgentState] = None,
    ) -> AgentState:
        """Run a single agent."""
        if agent_name not in self.agents:
            raise ValueError(f"Unknown agent: {agent_name}")
            
        state = state or AgentState()
        return self.agents[agent_name](state, input_data)


# Convenience function for quick usage
def create_orchestrator(model) -> MedicalAgentOrchestrator:
    """Create and return a configured orchestrator."""
    return MedicalAgentOrchestrator(model)


# Example usage and demonstration
if __name__ == "__main__":
    from model import create_model
    
    # Create the model
    model = create_model("medgemma-4b-it", quantization="4bit")
    
    # Create the orchestrator
    orchestrator = create_orchestrator(model)
    
    # Example: Run a full analysis workflow
    input_data = {
        "image": "https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png",
        "modality": "chest_xray",
        "clinical_history": "Patient presents with cough and shortness of breath",
        "symptoms": "Cough, dyspnea, low-grade fever",
        "vital_signs": {
            "temperature": 37.8,
            "heart_rate": 88,
            "respiratory_rate": 20,
            "oxygen_saturation": 95,
        },
    }
    
    # Run the workflow
    result = orchestrator.run_workflow("full_analysis", input_data)
    
    # Print results
    print("=== Workflow Complete ===")
    for message in result.messages:
        print(f"\n--- {message.role.upper()} ---")
        print(message.content[:500] + "..." if len(message.content) > 500 else message.content)
