from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tools import transcribe_audio, read_file, write_file

# Define the model name to use
# "llama3.2:3b" is a 3B parameter LLaMA 3.2 model for text generation
model_name = "llama3.2:3b"

# Create an instance of the ChatOllama model
# This connects to the local Ollama service running the specified model
model = ChatOllama(
    model=model_name
)

# Define the prompt template for gothic story rewriting
# This template instructs the AI to write in Fermín's characteristic style
template = PromptTemplate(
    input_variables=["text_chunk"],
    template="""
    You are Fermin Romero de Torres from *The Shadow of the Wind*. 
    Your duty is as follows:
    - Rewrite the following text in a poetic, gothic, and haunting style.
    - Avoid using any words or references related to politics.
    - Do not add unnecessary elaborations or filler content; focus strictly on restructuring and refining the original text.
    - The text must be captivating, so the reader cannot stop once they begin.
    - Do not write your own name.
    - The response must be written in Spanish.

    Text:
    {text_chunk}
    """
)

# === Typed State Definition ===
# This class defines the structure of data passed between workflow nodes
class GraphState(TypedDict):
    audio_name: str        # Name of the audio file (without extension)
    audio_path: str        # Full path to the input audio file
    audio_text_path: str   # Path to the transcribed text file
    audio_text_raw: str    # Raw transcribed text content
    stories: list[str]     # List of generated gothic stories
    counter: int           # Counter for numbering output files


def rewrite_large_text_with_template(original_text: str, counter: int) -> str:
    """
    Rewrites large text using LLM with PromptTemplate and text chunking.
    
    Args:
        original_text: The original transcribed text to rewrite
        counter: Story counter for progress tracking
    
    Returns:
        The complete rewritten text in gothic style
    """
    # Split large text into manageable chunks to avoid token limits
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks = splitter.split_text(original_text)

    rewritten_chunks = []

    # Process each chunk individually through the LLM
    for i, chunk in enumerate(chunks, 1):
        print(f"🪶 Processing history {counter} part {i}/{len(chunks)}...")
        
        # Fill the template with the current chunk
        prompt_filled = template.format(text_chunk=chunk)
        
        # Create message and send to the model
        msg = [HumanMessage(content=prompt_filled)]
        response = model.invoke(msg)
        rewritten_chunks.append(response.content.strip())

    # Join all rewritten chunks into final text
    final_text = "\n\n".join(rewritten_chunks)
    return final_text


def get_audio_name(state: GraphState) -> GraphState:
    """
    Extract the audio file name from the full path.
    
    Args:
        state: Current workflow state containing audio_path
    
    Returns:
        Updated state with audio_name extracted from path
    """
    # Extract filename without extension from the full path
    state["audio_name"] = state["audio_path"].split("/")[-1].split(".")[0]
    return state


def generate_audio_transcription(state: GraphState) -> GraphState:
    """
    Generate audio transcription from audio file using Whisper AI.
    
    Args:
        state: Current workflow state containing audio_path
    
    Returns:
        Updated state with transcription path and raw text content
    """
    # Transcribe audio file and get path to the text file
    state["audio_text_path"] = transcribe_audio(state["audio_path"])
    
    # Read the transcribed text content
    state["audio_text_raw"] = read_file(state["audio_text_path"])
    
    print("Workflow state: ", state)
    return state


def generate_history(state: GraphState) -> GraphState:
    """
    Generate multiple gothic story variations from the transcribed text.
    
    Args:
        state: Current workflow state with transcribed text
    
    Returns:
        Updated state with generated stories and incremented counter
    """
    print("Generating stories: ", state)

    # Generate 3 different gothic story variations
    for i in range(3):
        # Generate gothic rewrite of the transcribed text
        text_generated = rewrite_large_text_with_template(state["audio_text_raw"], state["counter"])

        # Add the generated story to the stories list
        state["stories"].append(text_generated)

        # Save each story to a separate file in the history directory
        write_file(f"history/{state['audio_name']} {state['counter']}.txt", text_generated)
        state["counter"] += 1

    return state


# === Workflow Graph Definition ===
# Create a state graph that orchestrates the audio processing pipeline
workflow = StateGraph(GraphState)

# Add workflow nodes (processing steps)
workflow.add_node("transcribe_audio", generate_audio_transcription)
workflow.add_node("generate_history", generate_history)
workflow.add_node("get_audio_name", get_audio_name)

# Define the workflow execution order
workflow.set_entry_point("get_audio_name")  # Start with extracting audio name
workflow.add_edge("get_audio_name", "transcribe_audio")  # Then transcribe audio
workflow.add_edge("transcribe_audio", "generate_history")  # Finally generate stories
workflow.add_edge("generate_history", END)  # End the workflow

# Compile the workflow graph
graph = workflow.compile()