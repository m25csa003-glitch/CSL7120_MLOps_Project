# Gen-AI Studio — Product Background Replacement

AI-powered product background replacement using Stable Diffusion Inpainting + LoRA fine-tuning, with full MLOps pipeline.

## Architecture

> [!IMPORTANT]
> **GPU Compatibility**: This project runs on NVIDIA GTX 1080 Ti (compute capability 6.1) using **Float32** for training and inference.

```
┌─────────────────┐     ┌──────────────────────────────────────┐     ┌──────────────┐
│   Streamlit UI  │────▶│          FastAPI Backend              │────▶│  GPU (CUDA)  │
│  (Image Upload  │     │                                      │     │              │
│  + 3-Way Model  │◀────│  1. rembg → extract product mask     │◀────│  SD Inpaint  │
│    Selector)    │     │  2. Invert → background mask         │     │  + PEFT LoRA │
│                 │     │  3. SD Inpainting → new background   │     └──────────────┘
│  Before/After   │     │  4. Return composite image           │
└─────────────────┘     └──────────────────────────────────────┘
                                 ▲
                                 │ MLflow (port 5000)
                                 │ Tracks training experiments
```

## How It Works

1. **Upload** a product photo (e.g., sneaker on white background)
2. **Describe** the new background: *"A sunny beach with palm trees and blue sky"*
3. **Select Model Version**:
   - **Baseline**: Perfect scene generation.
   - **Light LoRA (Balanced)**: Improved product lighting & texture adherence.
   - **Overfit LoRA (Catastrophic Forgetting)**: A demonstration of a model trained for too many steps (44,000) on a narrow domain, losing its ability to generate natural scenes.
4. **AI processes**:
   - `rembg` auto-detects the product and creates a foreground mask
   - The mask is inverted to identify the background region
   - Stable Diffusion Inpainting replaces ONLY the background using dynamically loaded PEFT adapters
5. **Result**: Product preserved perfectly on a new AI-generated background

### Prerequisites
- `conda` environment named `genai` with Python 3.10
- NVIDIA GPU (tested on GTX 1080 Ti)

### Setup
```bash
cd zenith/dlops_project
conda activate genai
export $(cat .env | xargs)
pip install -r requirements.txt
```

### Start Services
```bash
# 1. MLflow (experiment tracking)
nohup mlflow server --host 0.0.0.0 --port 5000 > /tmp/mlflow.log 2>&1 &

# 2. FastAPI Backend (inference)
nohup python -m uvicorn src.main:app --host 0.0.0.0 --port 8000 > /tmp/backend.log 2>&1 &

# 3. Streamlit Frontend (UI)
nohup streamlit run src/app.py --server.port 8501 --server.address 0.0.0.0 > /tmp/streamlit.log 2>&1 &

# 4. Ngrok Tunnel (Public URL)
nohup ./ngrok http 8501 > /tmp/ngrok.log 2>&1 &
```

### Access (Public Tunnel)
Using the `commands.sh` shortcuts:

```bash
# Get your global ngrok UI link directly from the terminal
source commands.sh
start_ngrok
```
Alternatively, track experiments and access the API internally:
- **Streamlit UI**: http://localhost:8501
- **MLflow**: http://localhost:5000
- **FastAPI**: http://localhost:8000

### Train LoRA Models
The project ships with customized scripts to reproduce the models:
```bash
# Run a quick 350-step fine-tune (Light LoRA)
source commands.sh
train_light
```

## Project Structure
dlops_project/
├── src/
│   ├── train_lora.py    # LoRA fine-tuning script with memory optimizations
│   ├── main.py          # FastAPI backend (rembg + Multi-Adapter switching)
│   └── app.py           # Streamlit frontend with 3-Way Model UI
├── models/
│   ├── fashion-lora-light   # Balanced style-transfer weights
│   └── fashion-lora         # Overfit weights (Catastrophic Forgetting demo)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── commands.sh          # Centralized start/stop/train utilities
└── deployment_guide.md  # Guide for running on free-tier cloud GPUs
```

## API Endpoints

### `GET /health`
Returns model status.

### `POST /generate`
| Parameter | Type | Default | Description |
|---|---|---|---|
| `image` | File | required | Product image (PNG/JPG) |
| `prompt` | string | required | Background description |
| `num_inference_steps` | int | 30 | Denoising steps |
| `guidance_scale` | float | 7.5 | CFG guidance |

## Tech Stack
- **Model**: Stable Diffusion Inpainting v1.5
- **Adapter Topology**: PEFT LoRA (Low-Rank Adaptation)
- **Background Removal**: rembg (U2Net)
- **Training**: PyTorch 2.1.2 + xFormers Memory Efficient Attention
- **Tracking**: MLflow
- **Backend API**: FastAPI + Uvicorn
- **Frontend App**: Streamlit
- **Public Tunnel**: Ngrok

## Notes
- Designed to run seamlessly on a single 11GB GPU (GTX 1080 Ti).
- The `commands.sh` script handles process isolation, killing background workers so VRAM limits are strictly respected during training.

### Service URLs (via SSH Tunnel)
- Streamlit Frontend: http://localhost:8501
- MLflow Tracking: http://localhost:5000
- FastAPI Backend: http://localhost:8000