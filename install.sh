#!/bin/bash
source /DATA/anikde/miniconda3/etc/profile.d/conda.sh
conda activate genai
/DATA/anikde/miniconda3/envs/genai/bin/pip install torch torchvision diffusers transformers accelerate peft fastapi uvicorn streamlit python-multipart mlflow datasets xformers python-dotenv
