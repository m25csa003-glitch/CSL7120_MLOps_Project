import os
from datasets import load_dataset
from PIL import Image

def download_and_prepare_dataset(dataset_name="lambdalabs/pokemon-blip-captions", output_dir="data/pokemon"):
    """
    Downloads a HuggingFace dataset and saves images with their captions locally.
    """
    print(f"Downloading dataset {dataset_name}...")
    dataset = load_dataset(dataset_name, split="train")
    
    # We will just take a subset for demonstration/speed if needed, but pokemon-blip is small enough
    # dataset = dataset.select(range(50)) # uncomment to use a tiny subset
    
    os.makedirs(output_dir, exist_ok=True)
    
    metadata = []
    
    print(f"Saving {len(dataset)} images to {output_dir}...")
    for i, item in enumerate(dataset):
        image = item["image"]
        text = item["text"]
        
        # Save image
        image_path = os.path.join(output_dir, f"image_{i}.png")
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(image_path)
        
        # Save caption pair for metadata
        metadata.append(f'{{"file_name": "image_{i}.png", "text": "{text}"}}')
        
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1} images")
            
    # Write metadata.jsonl which diffusers train scripts typically look for
    with open(os.path.join(output_dir, "metadata.jsonl"), "w") as f:
        f.write("\n".join(metadata))
        
    print(f"Dataset preparation complete. Saved to {output_dir}")

if __name__ == "__main__":
    download_and_prepare_dataset()
