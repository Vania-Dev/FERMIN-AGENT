# Fermin Agent

An AI-powered audio transcription and story rewriting agent inspired by Fermín Romero de Torres from *The Shadow of the Wind*. This agent transcribes audio files and transforms them into gothic, poetic narratives in Spanish.

## Features

- **Audio Transcription**: Converts audio files to text using Whisper AI
- **Gothic Story Generation**: Rewrites transcribed text in a haunting, poetic style
- **Workflow Automation**: Uses LangGraph for orchestrated processing
- **Local LLM Integration**: Powered by Ollama with LLaMA 3.2 model

## Installation

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai/) installed with `llama3.2:3b` model

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd Fermin-Agent
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure Ollama is running with the required model:
```bash
ollama pull llama3.2:3b
```

## Usage

1. Place your audio file in the `audio/` directory (supports `.m4a` format)

2. Update the audio path in `agent.py`:
```python
input_state = {"audio_path": "audio/your-audio-file.m4a", "counter": 1, "stories": []}
```

3. Run the agent:
```bash
python agent.py
```

The agent will:
- Extract the audio filename
- Transcribe the audio to text
- Generate 3 gothic story variations
- Save results in the `history/` directory

## Project Structure

```
Fermin-Agent/
├── audio/          # Input audio files
├── history/        # Generated stories output
├── agent.py        # Main workflow orchestration
├── tools.py        # Audio transcription and file utilities
├── main.py         # Entry point
└── requirements.txt # Dependencies
```

## Dependencies

- **faster-whisper**: Audio transcription
- **langchain**: LLM framework and text processing
- **langgraph**: Workflow orchestration
- **ollama**: Local LLM integration

## Configuration

The agent uses a gothic writing prompt template that:
- Rewrites text in Fermín's poetic style
- Avoids political references
- Maintains captivating narrative flow
- Outputs in Spanish

## Output

Generated stories are saved as:
- `history/{audio_name} {counter}.txt`

Each run produces 3 variations of the rewritten story.

## License

This project is open source and available under the MIT License.