# ModelsLab Integration for ComfyUI-Cloud-APIs
# ModelsLab API Docs: https://docs.modelslab.com/

import requests
import json
import os
import io
import torch
import numpy as np
from PIL import Image

# ModelsLab text2img endpoint
MODELSLAB_API_URL = "https://modelslab.com/api/v6/images/text2img"

class ModelsLabText2Img:
    """Generate images using ModelsLab API (Flux, Stable Diffusion, etc.)"""
    
    @classmethod
    def INPUT_TYPES(cls):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        api_keys = [f for f in os.listdir(os.path.join(current_dir, "keys")) if f.endswith('.txt')]
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "A beautiful landscape"}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (["flux", "stable-diffusion", "any-dark"],),
                "width": ("INT", {"default": 1024, "min": 256, "max": 1024, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 1024, "step": 8}),
                "num_inference_steps": ("INT", {"default": 28, "min": 1, "max": 50}),
                "guidance_scale": ("FLOAT", {"default": 7.5, "min": 1, "max": 20}),
                "seed": ("INT", {"default": -1, "min": -1}),
                "samples": ("INT", {"default": 1, "min": 1, "max": 4}),
                "api_key": (api_keys,),
            },
        }
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate_image"
    CATEGORY = "ComfyCloudAPIs"

    def generate_image(self, prompt, negative_prompt, model, width, height, 
                       num_inference_steps, guidance_scale, seed, samples, api_key):
        # Read API key
        current_dir = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(os.path.join(current_dir, "keys"), api_key), 'r', encoding='utf-8') as file:
            key = file.read().strip()
        
        # Prepare request
        payload = {
            "key": key,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "model_id": model,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "samples": samples,
            "safety_checker": "no",
        }
        
        if seed > 0:
            payload["seed"] = seed
        
        # Make request
        response = requests.post(MODELSLAB_API_URL, json=payload)
        result = response.json()
        
        if result.get("status") == "error":
            raise Exception(f"ModelsLab API error: {result.get('message', 'Unknown error')}")
        
        # Get image URL (handle async if needed)
        if result.get("status") == "processing":
            # Would need to poll fetch endpoint - simplified for now
            raise Exception("Async generation not yet implemented")
        
        image_url = result.get("output", [None])[0]
        if not image_url:
            raise Exception("No image URL in response")
        
        # Download and convert image
        img_response = requests.get(image_url)
        img = Image.open(io.BytesIO(img_response.content)).convert("RGB")
        img_np = np.array(img).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np)[None,]
        
        return (img_tensor,)


class ModelsLabImg2Img:
    """Image-to-image generation using ModelsLab API"""
    
    @classmethod
    def INPUT_TYPES(cls):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        api_keys = [f for f in os.listdir(os.path.join(current_dir, "keys")) if f.endswith('.txt')]
        return {
            "required": {
                "image": ("IMAGE", {"forceInput": True}),
                "prompt": ("STRING", {"multiline": True, "default": "Modify this image"}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (["flux", "stable-diffusion"],),
                "strength": ("FLOAT", {"default": 0.8, "min": 0.1, "max": 1.0}),
                "api_key": (api_keys,),
            },
        }
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate_image"
    CATEGORY = "ComfyCloudAPIs"

    def generate_image(self, image, prompt, negative_prompt, model, strength, api_key):
        # Similar implementation to Text2Img but with image input
        # Would convert input IMAGE to base64 and send to img2img endpoint
        pass

# NODE MAPPING
NODE_CLASS_MAPPINGS = {
    "ModelsLabText2Img": ModelsLabText2Img,
    "ModelsLabImg2Img": ModelsLabImg2Img,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ModelsLabText2Img": "ModelsLab Text2Img",
    "ModelsLabImg2Img": "ModelsLab Img2Img",
}
