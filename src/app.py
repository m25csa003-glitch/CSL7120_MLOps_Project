import streamlit as st
import requests
from PIL import Image
import io
import os

# Backend URL
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Gen-AI Studio — Product Background Replacement",
    layout="wide",
)

st.title("🎨 Gen-AI Studio")
st.caption("AI-Powered Product Background Replacement | Stable Diffusion + LoRA + MLOps")

# Sidebar - parameters & status
with st.sidebar:
    st.header("⚙️ Parameters")
    num_steps = st.slider("Inference Steps", 10, 100, 50)
    guidance = st.slider("Guidance Scale", 1.0, 20.0, 9.0, step=0.5)
    strength = st.slider("Strength", 0.5, 1.0, 1.0, step=0.05,
                         help="Use 1.0 for complete replacement. Lower values retain some of the original background.")
    
    st.divider()
    st.header("🧠 Model Version")
    model_choice = st.radio(
        "Select Domain Adaptation Level:",
        ["Baseline (No LoRA)", "Light LoRA (Balanced 500-Step)", "Overfit LoRA (Catastrophic Forgetting)"],
        index=0,
        help="Demonstrate how fine-tuning length affects generalization."
    )
    
    mode_map = {
        "Baseline (No LoRA)": "baseline",
        "Overfit LoRA (Catastrophic Forgetting)": "overfit",
        "Light LoRA (Balanced 500-Step)": "light"
    }
    model_mode = mode_map[model_choice]

    st.divider()
    st.header("🔗 Backend Status")
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if r.status_code == 200:
            info = r.json()
            st.success("Backend: **Online**")
            st.caption(f"Model: `{info.get('model', 'N/A')}`")
            st.caption(f"LoRA: `{info.get('lora', 'N/A')}`")
        else:
            st.error("Backend returned non-200")
    except requests.exceptions.ConnectionError:
        st.error("Backend is offline")

    st.divider()
    st.header("🚀 MLOps: Cloud Deployment")
    repo_id = st.text_input("Hugging Face Repo ID", "Zenith754/genai-bg-replacement-lora")
    if st.button("📤 Push to Hugging Face Hub", help="Upload your LoRA adapter to the cloud"):
        with st.spinner("Pushing to Hugging Face Hub..."):
            try:
                up_resp = requests.post(
                    f"{BACKEND_URL}/upload",
                    data={"repo_id": repo_id},
                    timeout=120
                )
                if up_resp.status_code == 200:
                    url = up_resp.json().get("url")
                    st.success("✅ Upload successful!")
                    st.link_button("🌐 View on Hugging Face", url)
                else:
                    st.error(f"Upload failed: {up_resp.text}")
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()
    st.header("📖 How It Works")
    st.markdown("""
    1. **Upload** a product photo (e.g., sneaker on white background)
    2. **Describe** the new background you want
    3. **Generate** — AI replaces the background while keeping the product intact
    """)

# Main layout — two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("📥 Input")
    uploaded_file = st.file_uploader(
        "Upload a product image",
        type=["png", "jpg", "jpeg", "webp"],
        help="Upload a product photo (ideally on a plain/white background)"
    )
    
    if uploaded_file is not None:
        input_image = Image.open(uploaded_file)
        st.image(input_image, caption="Original Product Image", use_container_width=True)

with col2:
    st.subheader("📤 Output")
    output_placeholder = st.empty()

# Prompt and generate
prompt = st.text_input(
    "🖊️ Describe the new background:",
    placeholder="e.g., A professional photo sitting on a mossy rock in a forest, cinematic lighting, 4k"
)

if st.button("🚀 Generate Background", type="primary", use_container_width=True):
    if uploaded_file is None:
        st.warning("⚠️ Please upload a product image first.")
    elif not prompt.strip():
        st.warning("⚠️ Please enter a background description.")
    else:
        with st.spinner("🎨 Generating new background... (this may take ~30s)"):
            try:
                # Reset file pointer
                uploaded_file.seek(0)
                
                response = requests.post(
                    f"{BACKEND_URL}/generate",
                    files={"image": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                    data={
                        "prompt": prompt,
                        "num_inference_steps": num_steps,
                        "guidance_scale": guidance,
                        "strength": strength,
                        "model_mode": model_mode,
                    },
                    timeout=180,
                )
                
                if response.status_code == 200:
                    output_image = Image.open(io.BytesIO(response.content))
                    with col2:
                        output_placeholder.image(
                            output_image,
                            caption=f"Generated: {prompt}",
                            use_container_width=True
                        )
                    st.success("✅ Background replaced successfully!")
                else:
                    st.error(f"Error {response.status_code}: {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Could not connect to the backend. Make sure the API is running.")
            except Exception as e:
                st.error(f"❌ An error occurred: {e}")
