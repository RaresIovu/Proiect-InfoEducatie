from faster_whisper import WhisperModel
import os

def analyze_speech(audio_path):
    # 1. Initialize the model
    # "base" is fast and small. Use "large-v3" for maximum accuracy.
    # device="cpu" works for everyone; use "cuda" if you have an NVIDIA GPU.
    model = WhisperModel("base", device="cpu", compute_type="int8")

    print(f"--- Analyzing: {os.path.basename(audio_path)} ---")

    # 2. Transcribe
    # beam_size: Higher means more accurate but slower (5 is a good balance)
    # initial_prompt: This "tricks" the AI into transcribing filler words!
    segments, info = model.transcribe(
        audio_path, 
        beam_size=5, 
        initial_prompt="Umm, uhh, like, you know, so..." 
    )

    print(f"Detected language: {info.language} with probability {info.language_probability:.2f}")

    full_text = ""
    
    # 3. Process the results
    for segment in segments:
        # Each segment has a start and end time
        print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
        full_text += segment.text + " "

    return full_text

# --- Run it ---
if __name__ == "__main__":
    # Replace with your actual file path
    audio_file = "my_speech.mp3" 
    
    if os.path.exists(audio_file):
        final_transcript = analyze_speech(audio_file)
        
        # Simple Feedback Logic: Count a specific filler
        #filler_count = final_transcript.lower().count(" um")
        print(f"\n--- Feedback Report ---")
        #print(final_transcript)
        #print(f"Total 'um' count: {filler_count}")
    else:
        print(f"Please put a file named {audio_file} in this folder.")