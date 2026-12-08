# Resume AI Builder

An AI career assistant that reviews your resume, checks how well you fit a job, writes a cover letter and runs mock interviews. It runs entirely on CPU, with no GPU and no paid API.

![Resume Interface](docs/media/resume_interface.png)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AltRandoms/resume-ai-builder/blob/main/notebooks/colab_quickstart.ipynb)


## Overview
- **Upload & Analyze**: upload a PDF or image resume. Scanned pages are read with OCR. You get an instant ATS score and section check, plus AI reviews of strengths, weaknesses, ATS fixes and best-fit industries.
- **Chat & Improve**: ask questions about your resume and get rewrites of specific bullet points.
- **Job Application Helper**: paste a job description to get a fit score, missing skills and a tailored cover letter.
- **Mock Interview**: generate likely questions, or practice one question at a time and get scored feedback.

![How it works](docs/architecture.svg)

## Built With
Python · Mistral 7B Instruct (GGUF) · llama.cpp · LlamaIndex · BGE-small embeddings · Gradio · PyMuPDF · Tesseract OCR

## Requirements
- Python 3.10–3.12
- About 10 GB of free RAM and 5 GB of disk space for the model
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract), only needed for scanned or image resumes
  - Windows: the [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) (add it to PATH)
  - Linux: `sudo apt install tesseract-ocr` · macOS: `brew install tesseract`

## Installation
```bash
git clone https://github.com/AltRandoms/resume-ai-builder.git
cd resume-ai-builder

# 1. llama.cpp with a prebuilt CPU wheel (avoids compiling)
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# 2. Everything else
pip install -r requirements.txt

# 3. Download the model (about 4.4 GB, one time)
python download_model.py
```

## Usage
```bash
python app.py
```
Open `http://127.0.0.1:7860` in your browser and upload a resume on the first tab.

On CPU, each AI response takes about 30–60 seconds.

### Options
Set these as environment variables before starting:

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `models/mistral-7b-instruct-v0.1.Q4_K_M.gguf` | Use a different GGUF model |
| `N_THREADS` | `4` | CPU threads (set to your core count for faster replies) |
| `SHARE` | `0` | `1` creates a public `gradio.live` link |

## Project Structure
```
app.py                          Gradio app and RAG pipeline
download_model.py               Fetches the model into models/
notebooks/colab_quickstart.ipynb  One-click setup for Google Colab
docs/                           Diagram and screenshots
```

## Notes
- Your resume is processed on your own machine and isn't sent to any API.
  - With `SHARE=1`, anyone who has the link can use your running app, so only share it on purpose.
- AI output can be wrong. In particular, the salary ranges and match scores are the model's estimates, not real data. Always proofread cover letters before sending.
- The ATS score is a simple rule-based check (sections, contact info, metrics), not a real ATS.
- `models/`, `*.gguf` and `*.pdf` files are ignored by git, so your model and resumes stay out of the repo.

## Acknowledgements
- [Mistral 7B Instruct v0.1](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.1) by Mistral AI, using the [GGUF quantization](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.1-GGUF) by TheBloke
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python), [LlamaIndex](https://github.com/run-llama/llama_index), [Gradio](https://github.com/gradio-app/gradio)
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) embeddings

## License
MIT. See [LICENSE](LICENSE). The Mistral model is licensed separately under Apache 2.0.
