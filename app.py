# This code is for AI voice chat


import os
import json
import queue
import asyncio
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import ollama
import edge_tts
import pygame

# --- CONFIG ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOSK_MODEL_PATH = os.path.join(BASE_DIR, "model")
OLLAMA_MODEL = "llama3.2:1b"  # Fast and small for voice

# This stores the conversation history so the AI remembers what you said
chat_history = [
    {'role': 'system', 'content': 'You are a friendly AI assistant. Keep responses short (1-2 sentences) and always end with a follow-up question to keep the conversation going.'}
]

audio_q = queue.Queue()

def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_q.put(bytes(indata))

async def speak_windows(text):
    """Turns text to speech and plays it immediately"""
    output_file = os.path.join(BASE_DIR, "speech.mp3")
    
    # 1. Create the voice file
    communicate = edge_tts.Communicate(text, "en-US-GuyNeural")
    await communicate.save(output_file)
    
    # 2. Play the voice file
    pygame.mixer.init()
    try:
        pygame.mixer.music.load(output_file)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            await asyncio.sleep(0.1)
    finally:
        pygame.mixer.music.stop()
        pygame.mixer.quit()

async def run_conversation():
    # Load the ears (Vosk)
    if not os.path.exists(VOSK_MODEL_PATH):
        print(f"ERROR: No model found at {VOSK_MODEL_PATH}")
        return

    model = Model(VOSK_MODEL_PATH)
    rec = KaldiRecognizer(model, 16000)

    print("\n" + "="*40)
    print(">>> UNLIMITED AI IS LIVE!")
    print(">>> Start speaking (Say 'stop' to exit)")
    print("="*40 + "\n")

    # Start the microphone
    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                           channels=1, callback=audio_callback):
        while True:
            data = audio_q.get()
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                user_input = result.get("text", "")

                if user_input.strip():
                    print(f"YOU: {user_input}")

                    if any(cmd in user_input for cmd in ["exit", "stop", "quit"]):
                        print("System shutting down. Goodbye!")
                        break

                    # 1. Send to Local Ollama
                    chat_history.append({'role': 'user', 'content': user_input})
                    
                    try:
                        # Talk to the local brain
                        response = ollama.chat(model=OLLAMA_MODEL, messages=chat_history)
                        ai_reply = response['message']['content']
                        
                        print(f"AI: {ai_reply}")
                        chat_history.append({'role': 'assistant', 'content': ai_reply})
                        
                        # 2. Speak the answer
                        await speak_windows(ai_reply)
                        
                    except Exception as e:
                        print(f"Ollama Error: {e}")
                        print("Check if you ran 'ollama run llama3.2:1b' in another terminal.")

if __name__ == "__main__":
    try:
        asyncio.run(run_conversation())
    except KeyboardInterrupt:
        print("\nClosed.")