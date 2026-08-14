<div align="center">
<h1> Real-Time AI Voice Translator </h1>
</div>

Real-Time Voice Translator is an advanced machine learning project that provides a seamless and natural experience of cross-lingual communication. 

This project runs high-accuracy AI models directly on your local machine for transcription, ensuring maximum privacy, and uses optimized translation APIs for ultra-low latency voice-in, voice-out translation.

### Technology Stack
* **Desktop UI:** PySide6
* **Speech-to-Text (STT):** faster-whisper (local on-device inference)
* **Translation:** Google Translate API via `deep-translator` (fastest latency)
* **Text-to-Speech (TTS):** `pyttsx3` (local native system voice)
* **Audio Capture:** sounddevice

### Features
* **15+ Languages Supported** including English, Spanish, French, Tamil, Telugu, Kannada, Arabic, Japanese, Korean, and more.
* **Modern Premium UI** with dark mode, rounded cards, smooth gradients, and an animated status indicator.
* **Smart Silence Filtering** using Voice Activity Detection (VAD) to ignore background noise and only process actual speech.

### Dependencies
* Python 3.10 / 3.11 / 3.12 (Requires a version supported by PyTorch)
* `pyside6`, `faster-whisper`, `deep-translator`, `pyttsx3`, `sounddevice`, `numpy`, `scipy`

### Getting started

1. Clone this project and create a virtual environment (recommended):
    ```bash
    python -m venv env_ml
    
    # Windows
    .\env_ml\Scripts\activate
    
    # Linux/MacOS
    source env_ml/bin/activate
    ```
    
2. Install the required machine learning dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3. Run the application:
    ```bash
    python app.py
    ```

### First Run
> **Note:** The first time you start a translation, the application will automatically download the Whisper Base model. This will take a few moments depending on your internet connection.

### Usage
Select your input and output languages from the dropdowns, click "Start Translating," and speak into your microphone. You will see real-time transcribed text, the translated text, and the system will automatically speak the translation out loud.
