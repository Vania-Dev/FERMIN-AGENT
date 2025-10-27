# main.py - Entry point for the Fermin Agent application
from agent import graph



def main():
    """
    Main entry point for the Fermin Agent.
    Currently serves as a simple greeting function.
    
    The actual workflow execution is handled in agent.py
    """
    print("Hello from fermin-agent!")
    print("To run the audio transcription and story generation workflow,")
    print("execute: python agent.py")
    # Initialize the workflow with input parameters
    input_state = {"audio_path": "audio/audio.m4a", "counter": 1, "stories": []}
    print("Initial state: ", input_state)

    # Execute the complete workflow
    result_state = graph.invoke(input_state)
    print("Final result: ", result_state)


if __name__ == "__main__":
    # Execute main function when script is run directly
    main()
