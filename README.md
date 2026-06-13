# AIVoiceDetector — Deepfake Audio Detection & Acoustic Analysis Pipeline

AIVoiceDetector is a secure, full-stack machine learning application engineered to analyze, process, and differentiate organic human speech from AI-generated (synthetic) deepfake audio clones. By evaluating granular acoustic features, statistical frequency distributions, and spectral structures, the system delivers high-fidelity authentication metrics and visual dashboards.

### 🚀 Key System Features
* **Secure User Authentication:** Features an integrated login portal ensuring protected user access before redirection to the core analytical workstation dashboard.
* **Flexible Batch Processing:** Supports a responsive drag-and-drop file upload interface capable of handling individual audio samples as well as entire nested audio folders.
* **Advanced Acoustic Feature Extraction:** Performs deep digital signal processing (DSP) to extract and display critical audio identifiers including:
  * **Fundamental Pitch Analysis:** Pitch Mean and Pitch Standard Deviation tracking.
  * **Spectral Profiles:** Spectral Flatness and Zero-Crossing Rate evaluation to identify artificial synthetic texture patterns.
* **Visual Verification Dashboard:** Generates dynamic data-mapped visual assets for the user, rendering real-time **Waveforms** and high-resolution **Spectrograms** to isolate generative AI acoustic anomalies.
* **Holistic Analysis Report:** Delivers a comprehensive summary highlighting an overall Authentication Percentage score alongside a detailed structural summary.

### 🧠 Machine Learning & Architecture
* **Classification Pipeline:** Driven by an optimized **Random Forest Classifier** trained on a robust multi-class dataset of pristine human voices and diverse synthetic clones.
* **Backend Framework:** Built with **Flask** to oversee asynchronous audio ingestion pipelines, secure file system temporary storage, and live model inference.
* **Frontend Workflow:** Leverages highly interactive visualization layers to transform mathematical audio arrays into user-facing graphic arrays.

### 📁 Project Infrastructure
* `/Datasets` - Training corpuses containing baseline organic and deepfake vocal prints.
* `/models` - Serialized classification checkpoints containing the trained Random Forest model.
* `/static` - Dashboard UI sheets, drag-and-drop scripts, and visualization canvas files.
* `/templates` - Jinja2 server-rendered secure login screens and primary analysis layouts.
* `application.py` - Core Flask server controller, signal parsing, and inference route dispatcher.

---
**Developed by:** Shreya Singh