# tools.py - Utility functions for audio processing and file operations
from faster_whisper import WhisperModel
from pathlib import Path

# --- Audio Transcription (local with faster-whisper) ---
def transcribe_audio(audio_path: str) -> str:
    """
    Transcribe an audio file using Whisper AI and save result to a TXT file.
    
    Args:
        audio_path: Path to the input audio file
    
    Returns:
        Path to the created transcription text file
    """
    audio_path = Path(audio_path)
    print(f"Processing audio file: {audio_path}")
    
    # Check if the audio file exists
    if not audio_path.exists():
        return f"ERROR: file not found: {audio_path}"

    # Initialize Whisper model (change to "medium" or "large" based on system capacity)
    model = WhisperModel("small")
    
    # Transcribe audio - faster-whisper returns segments that need to be joined
    segments, info = model.transcribe(str(audio_path))
    text = " ".join(segment.text.strip() for segment in segments)

    # Save transcription to a text file with the same name as audio file
    txt_path = audio_path.with_suffix(".txt")
    txt_path.write_text(text, encoding="utf-8")
    
    return str(txt_path)

# --- Text File Reading ---
def read_file(path: str) -> str:
    """
    Read and return the full contents of a text file.
    
    Args:
        path: Path to the text file to read
    
    Returns:
        Content of the file as a string, or error message if file not found
    """
    p = Path(path)
    print(f"Reading file: {p}")
    
    # Check if file exists before attempting to read
    if not p.exists():
        return f"ERROR: file not found: {path}"
    
    # Read file content with UTF-8 encoding
    return p.read_text(encoding="utf-8")

# --- File Writing (save generated stories) ---
def write_file(path: str, content: str) -> str:
    """
    Write content to a file, creating parent directories if needed.
    
    Args:
        path: Destination file path
        content: Text content to write to the file
    
    Returns:
        Path to the written file
    """
    p = Path(path)
    print(f"Writing file: {path}")
    print(f"Content preview: {content[:100]}...")  # Show first 100 characters
    
    # Create parent directories if they don't exist
    p.parent.mkdir(parents=True, exist_ok=True)
    
    # Write content to file with UTF-8 encoding
    p.write_text(content, encoding="utf-8")
    
    return str(p)
