# This code is for AI voice interview


import os
import json
import queue
import asyncio
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import ollama
import edge_tts
import pygame

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOSK_MODEL_PATH = os.path.join(BASE_DIR, "model")
OLLAMA_MODEL = "llama3.2:1b"  # Using the lightweight local model for speed

# Queue to hold audio chunks from the microphone
audio_q = queue.Queue()

def audio_callback(indata, frames, time, status):
    """This function is called by sounddevice for every new block of audio."""
    if status:
        print(status)
    audio_q.put(bytes(indata))

async def speak_windows(text):
    """
    1. Converts AI text to speech using Microsoft Edge's high-quality engine.
    2. Saves it as a temporary mp3.
    3. Plays it using Pygame.
    """
    output_file = os.path.join(BASE_DIR, "speech.mp3")
    communicate = edge_tts.Communicate(text, "en-US-GuyNeural")
    await communicate.save(output_file)
    
    pygame.mixer.init()
    try:
        pygame.mixer.music.load(output_file)
        pygame.mixer.music.play()
        # Keep the script alive while the audio is playing
        while pygame.mixer.music.get_busy():
            await asyncio.sleep(0.1)
    finally:
        pygame.mixer.music.stop()
        pygame.mixer.quit()

async def run_conversation():
    # Load the Vosk model from your local folder
    model = Model(VOSK_MODEL_PATH)
    
    # --- STAGE 1: SMART GRAMMAR ---
    # We tell Vosk to ONLY listen for these 5 words. 
    # This prevents the "UI" vs "You" confusion by ignoring all other English words.
    rec = KaldiRecognizer(model, 16000, '["backend", "ui", "front", "exit", "[unk]"]')

    stage = 1        # Tracks where we are in the interview
    user_branch = "" # Remembers if the user chose Backend or Frontened

    print("\n>>> INTERVIEW BOT LIVE (Using Smart Grammar)")
    intro = "Hello Abhishek. What is your choice: Backend or Frontened?"
    print(f"AI: {intro}")
    await speak_windows(intro)

    # Open the microphone stream
    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                           channels=1, callback=audio_callback):
        while True:
            data = audio_q.get() # Get audio from the queue
            
            if rec.AcceptWaveform(data):
                # Convert the speech data into a JSON dictionary
                result = json.loads(rec.Result())
                user_input = result.get("text", "").lower()

                if user_input.strip():
                    print(f"YOU: {user_input}")

                    # --- INTERVIEW STATE MACHINE ---
                    
                    # STAGE 1: Determining the main path (Backend or Frontend)
                    if stage == 1:
                        if "backend" in user_input:
                            user_branch = "backend"
                            next_q = "In Backend, do you prefer Python or Java?"
                            # Update Grammar: Now only listen for tech choices
                            rec = KaldiRecognizer(model, 16000, '["python", "java", "exit", "[unk]"]')
                            stage = 2
                        elif "ui" in user_input or "front" in user_input:
                            user_branch = "ui"
                            next_q = "In Frontened, do you prefer React or Angular?"
                            # Update Grammar: Now only listen for tech choices
                            rec = KaldiRecognizer(model, 16000, '["react", "angular", "exit", "[unk]"]')
                            stage = 2
                        else:
                            next_q = "Please say Backend or Frontened."

                    # STAGE 2: Determining the specific tool/language
                    elif stage == 2:
                        if user_branch == "backend":
                            if "python" in user_input:
                                next_q = "Explain the difference between a List and a Tuple."
                                stage = 3
                            elif "java" in user_input:
                                next_q = "What is a Constructor in Java?"
                                stage = 3
                        else: # User branch is Frontened
                            if "react" in user_input:
                                next_q = "What are Hooks in React?"
                                stage = 3
                            elif "angular" in user_input:
                                next_q = "What is a Component in Angular?"
                                stage = 3
                        
                        # STAGE 3 PREP: 
                        # Now we remove the Grammar list so the user can explain their answer freely.
                        rec = KaldiRecognizer(model, 16000) 

                    # STAGE 3: Final Analysis & Goodbye
                    elif stage == 3:
                        # We send the user's explanation to Ollama to get a natural wrap-up response.
                        prompt = f"The user said: {user_input}. Say 'Interesting. Thank you for the interview. Goodbye!'"
                        response = ollama.chat(model=OLLAMA_MODEL, messages=[{'role': 'user', 'content': prompt}])
                        next_q = response['message']['content']
                        stage = 4

                    # --- SPEAKER OUTPUT ---
                    print(f"AI: {next_q}")
                    await speak_windows(next_q)
                    
                    # Exit the loop if the interview is finished
                    if stage == 4:
                        break

if __name__ == "__main__":
    try:
        asyncio.run(run_conversation())
    except KeyboardInterrupt:
        print("\nManually Closed.")