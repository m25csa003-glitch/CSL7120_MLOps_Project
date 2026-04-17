# import os
# import io
# import torch
# import numpy as np
# from fastapi import FastAPI, UploadFile, File, Form, HTTPException
# from fastapi.responses import StreamingResponse
# from diffusers import StableDiffusionInpaintPipeline
# from peft import PeftModel
# from PIL import Image, ImageFilter
# from rembg import remove
# from huggingface_hub import HfApi

# app = FastAPI(title="DLOps Gen-AI Studio — Background Replacement API")

# # Global model references
# pipe = None

# MODEL_ID = os.environ.get("MODEL_ID", "runwayml/stable-diffusion-inpainting")
# LORA_DIR = os.environ.get("LORA_DIR", "models/fashion-lora")
# HF_TOKEN = os.environ.get("HF_TOKEN", None)


# @app.on_event("startup")
# def load_model():
#     global pipe
#     print(f"Loading inpainting model: {MODEL_ID}")
#     pipe = StableDiffusionInpaintPipeline.from_pretrained(
#         MODEL_ID,
#         torch_dtype=torch.float32,
#         safety_checker=None,
#         use_auth_token=HF_TOKEN,
#     ).to("cuda")

#     # Load LoRA adapter if available using PEFT
#     if os.path.exists(LORA_DIR) and os.path.exists(os.path.join(LORA_DIR, "adapter_model.safetensors")):
#         print(f"Loading LoRA adapter from: {LORA_DIR}")
#         try:
#             pipe.unet = PeftModel.from_pretrained(pipe.unet, LORA_DIR, adapter_name="overfit")
#             print("LoRA adapter 'overfit' loaded successfully using PEFT!")
            
#             # Attempt to load light adapter
#             light_lora_dir = "models/fashion-lora-light"
#             if os.path.exists(light_lora_dir) and os.path.exists(os.path.join(light_lora_dir, "adapter_model.safetensors")):
#                 pipe.unet.load_adapter(light_lora_dir, adapter_name="light")
#                 print("LoRA adapter 'light' loaded successfully using PEFT!")
                
#             # Default to baseline initially so we don't accidentally poison the weights globally
#             if hasattr(pipe.unet, "set_adapter"):
#                 pipe.unet.set_adapter("overfit")
                
#         except Exception as e:
#             import traceback
#             traceback.print_exc()
#             print(f"LoRA loading failed: {e}. Using base inpainting model.")
#     else:
#         print(f"No LoRA adapter found. Using base inpainting model.")

#     print("Model loaded and ready for inference!")


# def resize_to_512(image: Image.Image) -> tuple:
#     """
#     Resize image strictly to 512x512.
#     Returns (resized_image, original_size).
#     """
#     original_size = image.size
#     resized = image.resize((512, 512), Image.LANCZOS)
#     return resized, original_size


# def resize_to_original(image: Image.Image, original_size: tuple) -> Image.Image:
#     """
#     Resize the 512x512 output back to the original dimensions.
#     """
#     return image.resize(original_size, Image.LANCZOS)


# def create_background_mask(product_image: Image.Image) -> Image.Image:
#     """
#     Use rembg to extract the foreground (product), then invert to get a background mask.
#     White = area to inpaint (background), Black = area to keep (product).
#     Uses light erosion + Gaussian blur for clean, smooth transitions.
#     """
#     # rembg returns the image with transparent background (RGBA)
#     fg_rgba = remove(product_image)
    
#     # Extract alpha channel — this is the foreground mask
#     alpha = fg_rgba.split()[-1]  # Alpha channel: 255 = foreground, 0 = background
    
#     # Light erosion to tighten the product boundary (3px instead of 5)
#     alpha_eroded = alpha.filter(ImageFilter.MinFilter(size=3))
    
#     # Threshold to make mask binary (avoid semi-transparent edges causing ghosting)
#     mask_array = np.array(alpha_eroded)
#     mask_array = np.where(mask_array > 128, 255, 0).astype(np.uint8)
    
#     # Invert: WHITE = background (repaint), BLACK = product (keep)
#     inverted_mask = 255 - mask_array
    
#     mask = Image.fromarray(inverted_mask).convert("L")
    
#     # Apply slight Gaussian blur to the mask edges for smooth blending
#     mask = mask.filter(ImageFilter.GaussianBlur(radius=2))
    
#     return mask


# @app.get("/health")
# def health():
#     return {"status": "ok", "model": MODEL_ID, "lora": LORA_DIR}


# # Quality keywords automatically appended to every prompt
# QUALITY_SUFFIX = ", high quality, sharp focus, professional photography, well-lit, detailed background, 4k"
# NEGATIVE_PROMPT = "blurry, low quality, distorted, deformed, disfigured, bad anatomy, watermark, text, duplicate, ghosting, out of focus, pixelated, overexposed, underexposed, cropped"


# @app.post("/generate")
# async def generate(
#     image: UploadFile = File(..., description="Product image to keep"),
#     prompt: str = Form(..., description="Text prompt for the new background"),
#     num_inference_steps: int = Form(50, description="Number of denoising steps"),
#     guidance_scale: float = Form(9.0, description="Guidance scale for CFG"),
#     strength: float = Form(1.0, description="How much to transform the masked area (0-1)"),
#     model_mode: str = Form("baseline", description="Which model version to use: 'baseline', 'overfit', 'light'"),
# ):
#     """
#     Generate a new background for a product image.
#     Uses simple 512x512 resizing as requested.
#     """
#     if pipe is None:
#         raise HTTPException(status_code=503, detail="Model not loaded yet.")

#     try:
#         # Read uploaded image
#         image_bytes = await image.read()
#         product_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
#         # Resize directly to 512x512
#         resized_image, original_size = resize_to_512(product_image)
        
#         # Create background mask using rembg
#         print("Creating background mask with rembg...")
#         mask = create_background_mask(resized_image)
        
#         # Enhance prompt with quality keywords
#         enhanced_prompt = prompt + QUALITY_SUFFIX
#         print(f"Running inpainting in mode '{model_mode}' with prompt: {enhanced_prompt}")
        
#         if model_mode == "baseline" and hasattr(pipe.unet, "disable_adapter"):
#             with pipe.unet.disable_adapter():
#                 result = pipe(
#                     prompt=enhanced_prompt,
#                     negative_prompt=NEGATIVE_PROMPT,
#                     image=resized_image,
#                     mask_image=mask,
#                     num_inference_steps=num_inference_steps,
#                     guidance_scale=guidance_scale,
#                     strength=strength,
#                 )
#         else:
#             # Switch to the requested LoRA adapter
#             if hasattr(pipe.unet, "set_adapter") and model_mode in ["overfit", "light"]:
#                 try:
#                     pipe.unet.set_adapter(model_mode)
#                 except ValueError:
#                     print(f"Adapter '{model_mode}' not found. Using default adapter.")
                    
#             result = pipe(
#                 prompt=enhanced_prompt,
#                 negative_prompt=NEGATIVE_PROMPT,
#                 image=resized_image,
#                 mask_image=mask,
#                 num_inference_steps=num_inference_steps,
#                 guidance_scale=guidance_scale,
#                 strength=strength,
#             )
            
#         output_image = result.images[0]
        
#         # Crop back to original aspect ratio
#         output_image = resize_to_original(output_image, original_size)
        
#         # Log stats for debugging
#         img_data = np.array(output_image)
#         print(f"Output Image Stats - Min: {img_data.min()}, Max: {img_data.max()}, Mean: {img_data.mean():.2f}")

#         # Return image as PNG stream
#         buf = io.BytesIO()
#         output_image.save(buf, format="PNG")
#         buf.seek(0)
#         return StreamingResponse(buf, media_type="image/png")

#     except Exception as e:
#         import traceback
#         traceback.print_exc()
#         raise HTTPException(status_code=500, detail=str(e))


# @app.post("/upload")
# async def upload_to_hub(repo_id: str = Form("Zenith754/genai-bg-replacement-lora")):
#     """Push the trained LoRA adapter to the Hugging Face Hub."""
#     if not HF_TOKEN:
#         raise HTTPException(status_code=400, detail="HF_TOKEN not found in environment.")
#     if not os.path.exists(LORA_DIR):
#         raise HTTPException(status_code=404, detail="LoRA weights not found locally.")
#     try:
#         api = HfApi()
#         api.create_repo(repo_id=repo_id, token=HF_TOKEN, exist_ok=True, repo_type="model")
#         api.upload_folder(folder_path=LORA_DIR, repo_id=repo_id, repo_type="model", token=HF_TOKEN)
#         url = f"https://huggingface.co/{repo_id}"
#         return {"status": "success", "url": url}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8000)

# //////////////MacBook_Compatabile////////////////////


import os
import io
import torch
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from diffusers import StableDiffusionInpaintPipeline
from peft import PeftModel
from PIL import Image, ImageFilter
from rembg import remove
from huggingface_hub import HfApi

app = FastAPI(title="DLOps Gen-AI Studio — Background Replacement API")

pipe = None

MODEL_ID = os.environ.get("MODEL_ID", "runwayml/stable-diffusion-inpainting")
LORA_DIR = os.environ.get("LORA_DIR", "models/fashion-lora")
HF_TOKEN = os.environ.get("HF_TOKEN", None)

# Cloud Run uses PORT env variable
PORT = int(os.environ.get("PORT", 8080))


def get_device():
    if torch.cuda.is_available():
        print("Using CUDA GPU")
        return "cuda"
    elif torch.backends.mps.is_available():
        print("Using Apple MPS")
        return "mps"
    else:
        print("Using CPU")
        return "cpu"

DEVICE = get_device()


def load_model():
    """Lazy loader — called on first /generate request, NOT at startup.
    This lets Cloud Run start instantly and pass the health check."""
    global pipe
    if pipe is not None:
        return

    print(f"[LAZY LOAD] Loading model: {MODEL_ID} on {DEVICE}")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        safety_checker=None,
        use_auth_token=HF_TOKEN,
    ).to(DEVICE)

    if os.path.exists(LORA_DIR) and os.path.exists(os.path.join(LORA_DIR, "adapter_model.safetensors")):
        try:
            pipe.unet = PeftModel.from_pretrained(pipe.unet, LORA_DIR, adapter_name="overfit")
            print("LoRA adapter 'overfit' loaded!")
            light_lora_dir = "models/fashion-lora-light"
            if os.path.exists(light_lora_dir) and os.path.exists(os.path.join(light_lora_dir, "adapter_model.safetensors")):
                pipe.unet.load_adapter(light_lora_dir, adapter_name="light")
                print("LoRA adapter 'light' loaded!")
            if hasattr(pipe.unet, "set_adapter"):
                pipe.unet.set_adapter("overfit")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"LoRA loading failed: {e}. Using base model.")
    else:
        print("No LoRA adapter found. Using base inpainting model.")

    print("Model ready!")


def resize_to_512(image: Image.Image) -> tuple:
    original_size = image.size
    return image.resize((512, 512), Image.LANCZOS), original_size


def resize_to_original(image: Image.Image, original_size: tuple) -> Image.Image:
    return image.resize(original_size, Image.LANCZOS)


def create_background_mask(product_image: Image.Image) -> Image.Image:
    fg_rgba = remove(product_image)
    alpha = fg_rgba.split()[-1]
    alpha_eroded = alpha.filter(ImageFilter.MinFilter(size=3))
    mask_array = np.array(alpha_eroded)
    mask_array = np.where(mask_array > 128, 255, 0).astype(np.uint8)
    inverted_mask = 255 - mask_array
    mask = Image.fromarray(inverted_mask).convert("L")
    return mask.filter(ImageFilter.GaussianBlur(radius=2))


# ── /health responds instantly — no model needed ─────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_ID,
        "lora": LORA_DIR,
        "device": DEVICE,
        "model_loaded": pipe is not None,
    }

@app.get("/")
def root():
    return {"status": "ok", "message": "GenAI Studio API running"}


QUALITY_SUFFIX = ", high quality, sharp focus, professional photography, well-lit, detailed background, 4k"
NEGATIVE_PROMPT = "blurry, low quality, distorted, deformed, disfigured, bad anatomy, watermark, text, duplicate, ghosting, out of focus, pixelated, overexposed, underexposed, cropped"


@app.post("/generate")
async def generate(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    num_inference_steps: int = Form(30),
    guidance_scale: float = Form(9.0),
    strength: float = Form(1.0),
    model_mode: str = Form("baseline"),
):
    load_model()  # lazy load here — first call will be slow, subsequent calls fast

    if pipe is None:
        raise HTTPException(status_code=503, detail="Model failed to load.")

    try:
        image_bytes = await image.read()
        product_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        resized_image, original_size = resize_to_512(product_image)

        print("Creating mask with rembg...")
        mask = create_background_mask(resized_image)

        enhanced_prompt = prompt + QUALITY_SUFFIX
        print(f"Inpainting mode='{model_mode}' on {DEVICE}")

        if model_mode == "baseline" and hasattr(pipe.unet, "disable_adapter"):
            with pipe.unet.disable_adapter():
                result = pipe(
                    prompt=enhanced_prompt, negative_prompt=NEGATIVE_PROMPT,
                    image=resized_image, mask_image=mask,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale, strength=strength,
                )
        else:
            if hasattr(pipe.unet, "set_adapter") and model_mode in ["overfit", "light"]:
                try:
                    pipe.unet.set_adapter(model_mode)
                except ValueError:
                    print(f"Adapter '{model_mode}' not found, using default.")
            result = pipe(
                prompt=enhanced_prompt, negative_prompt=NEGATIVE_PROMPT,
                image=resized_image, mask_image=mask,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale, strength=strength,
            )

        output_image = resize_to_original(result.images[0], original_size)
        buf = io.BytesIO()
        output_image.save(buf, format="PNG")
        buf.seek(0)
        return StreamingResponse(buf, media_type="image/png")

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_to_hub(repo_id: str = Form("Zenith754/genai-bg-replacement-lora")):
    if not HF_TOKEN:
        raise HTTPException(status_code=400, detail="HF_TOKEN not set.")
    if not os.path.exists(LORA_DIR):
        raise HTTPException(status_code=404, detail="LoRA weights not found.")
    try:
        api = HfApi()
        api.create_repo(repo_id=repo_id, token=HF_TOKEN, exist_ok=True, repo_type="model")
        api.upload_folder(folder_path=LORA_DIR, repo_id=repo_id, repo_type="model", token=HF_TOKEN)
        return {"status": "success", "url": f"https://huggingface.co/{repo_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)