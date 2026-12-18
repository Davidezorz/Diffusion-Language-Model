import os
import json
import time
import asyncio
import queue
import threading
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from omegaconf import OmegaConf
from transformers import AutoTokenizer

# Import your custom modules
import utils.utils
from models.AR import AR
from models.BERT import BERT
from models.DiT import DiT
from GPT_Lightning import GPT
from diffusion_lightning import Diffusion
import noise.noise_schedule as noise_schedule
import noise.masking_schedule as masking_schedule
from utils.transfer_weights import *

# =======================================================================
# 1. Global State
# =======================================================================
GLOBAL_MODEL = None
GLOBAL_TOKENIZER = None
GLOBAL_MODE = None
GLOBAL_DEVICE = None

# A lock to prevent two rapid requests from loading the model twice simultaneously
MODEL_SWAP_LOCK = threading.Lock()

# =======================================================================
# 2. Hot-Swapping Logic
# =======================================================================
def load_model(target_mode: str):
    """
    Clears the current model from memory and loads the requested one.
    target_mode should be "AR" or "DiT".
    """
    global GLOBAL_MODEL, GLOBAL_MODE, GLOBAL_DEVICE, GLOBAL_TOKENIZER

    with MODEL_SWAP_LOCK:
        if GLOBAL_MODE == target_mode and GLOBAL_MODEL is not None:
            return # Already loaded

        print(f"\n[{'SWITCHING' if GLOBAL_MODEL else 'INITIALIZING'} MODELS]")
        
        # 1. Free memory of the old model
        if GLOBAL_MODEL is not None:
            print(f"Unloading {GLOBAL_MODE} from memory...")
            del GLOBAL_MODEL
            # Clear CUDA (Nvidia) or MPS (Apple Silicon) memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        
        # 2. Load Config & Device
        config = OmegaConf.load("configs/config.yaml")
        GLOBAL_DEVICE = utils.utils.getDevice()

        print(f"Loading {target_mode} model on {GLOBAL_DEVICE}...")

        if GLOBAL_TOKENIZER is None:
            GLOBAL_TOKENIZER = AutoTokenizer.from_pretrained("jhu-clsp/ettin-decoder-150m")

        BACKBONES = {"AR": AR, "BERT": BERT, "DiT": DiT}
        MODELS = {"AR": GPT, "BERT": Diffusion, "DiT": Diffusion}

        backbone = BACKBONES[target_mode](
            V=len(GLOBAL_TOKENIZER),
            C=config.backbone.C,
            H=config.backbone.H,
            N=config.backbone.N,
        )

        model_kwargs = {
            'backbone': backbone,
            'tokenizer': GLOBAL_TOKENIZER,
            'learning_rate': config.training.learning_rate,
            'warmup_steps': config.training.warmup_steps,
        }

        # Diffusion specific configs
        if target_mode in ["BERT", "DiT"]:
            noise_name = config.diffusion.get("noise_schedule", "loglinear")
            noise = noise_schedule.get_noise(noise_name)
            corruption_type = config.diffusion.get("corruption_type", "independent")
            pos_weighting = config.diffusion.get("position_loss_weighting", False)
            
            masking = masking_schedule.Masking(
                T_ans=config.backbone.T_ans,
                noise=noise,
                corruption_type=corruption_type,
                position_loss_weighting=pos_weighting,
                gamma=config.diffusion.get("position_gamma", None),
                k=config.diffusion.get("sigmoid_k", None)
            )
            model_kwargs.update({'masking_schedule': masking, 'T_ans': config.backbone.T_ans})

        # 3. Select the correct checkpoint file
        checkpoint_path = config.get("checkpoint_ar") if target_mode == "AR" else config.get("checkpoint_dit")
        
        if not checkpoint_path:
            raise ValueError(f"Missing checkpoint path in configs/config.yaml for {target_mode}!")

        # 4. Load the weights
        GLOBAL_MODEL = MODELS[target_mode].load_from_checkpoint(
            checkpoint_path, strict=False, **model_kwargs
        ).to(GLOBAL_DEVICE)

        GLOBAL_MODEL.eval()
        GLOBAL_MODE = target_mode
        print(f"Success! Server is now running {GLOBAL_MODE}.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_float32_matmul_precision("high")
    
    # Load the default model based on whatever is set as "mode: " in configs/config.yaml
    config = OmegaConf.load("configs/config.yaml")
    initial_mode = config.mode if config.mode in ["AR", "DiT"] else "AR"
    
    # Run the model loader in a background thread to not block FastAPI startup
    await asyncio.to_thread(load_model, initial_mode)
    
    yield
    
    print("Shutting down server and releasing resources...")
    global GLOBAL_MODEL
    GLOBAL_MODEL = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =======================================================================
# 3. Background Workers
# =======================================================================
def format_history(messages: list):
    bos = torch.tensor([[GLOBAL_TOKENIZER.bos_token_id]], device=GLOBAL_DEVICE)
    eos = torch.tensor([[GLOBAL_TOKENIZER.eos_token_id]], device=GLOBAL_DEVICE)
    
    tensors = [bos]
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        text = f"User: {content}" if role == "user" else f"Assistant: {content}"
        ids = torch.tensor([GLOBAL_TOKENIZER(text, add_special_tokens=False)["input_ids"]], device=GLOBAL_DEVICE)
        tensors.append(ids)
        tensors.append(eos)
    
    text = "Assistant: "
    ids = torch.tensor([GLOBAL_TOKENIZER(text, add_special_tokens=False)["input_ids"]], device=GLOBAL_DEVICE)
    tensors.append(ids)
    return torch.cat(tensors, dim=-1)

def ar_worker(messages: list, max_tokens: int, q: queue.Queue):
    print("AR running")
    try:
        inputs = format_history(messages)
        for token_id in GLOBAL_MODEL.generate_stream(inputs, max_tokens):
            word = GLOBAL_TOKENIZER.decode([token_id], skip_special_tokens=True)
            q.put({"action": "append", "text": word})
    except Exception as e:
        q.put({"action": "append", "text": f"\n[Error: {str(e)}]"})
    finally:
        q.put(None)


def diffusion_worker(messages: list, steps: int, q: queue.Queue):
    print(f"Diffusion running with {steps} steps")
    try:
        inputs = format_history(messages)
        T_prompt = inputs.shape[1]
        
        # Pass the steps argument to your PyTorch generator!
        generator = GLOBAL_MODEL.generate(
            ids=inputs, num_steps=steps, temperature=0.8, yield_step=True
        )
        
        for step, full_tensor in enumerate(generator):
            generated_ids = full_tensor[0, T_prompt:]
            eos_idx = (generated_ids == GLOBAL_TOKENIZER.eos_token_id).nonzero(as_tuple=True)[0]
            clean_ids = generated_ids[:eos_idx[0]] if len(eos_idx) > 0 else generated_ids
                
            text = GLOBAL_TOKENIZER.decode(clean_ids, skip_special_tokens=False)
            text = text.replace(GLOBAL_TOKENIZER.pad_token, "").replace(GLOBAL_TOKENIZER.eos_token, "")
            
            q.put({"action": "replace", "text": text})
            time.sleep(0.05) 
            
    except Exception as e:
        q.put({"action": "replace", "text": f"\n[Error: {str(e)}]"})
    finally:
        q.put(None)

# =======================================================================
# 4. API Endpoints
# =======================================================================
@app.post("/chat", response_model=None, response_class=StreamingResponse)
async def chat_endpoint(request: Request):
    data = await request.json()
    req_messages = data.get("messages", [])
    req_mode = data.get("mode", "ar") 
    req_max_tokens = 256
    req_steps = data.get("diffusion_steps", 20) # Default to 20 if missing

    target_mode = "AR" if req_mode.lower() == "ar" else "DiT"

    if GLOBAL_MODE != target_mode:
        q = queue.Queue()
        q.put({"action": "replace", "text": f"*(Swapping weights from {GLOBAL_MODE} to {target_mode}, please wait...)*\n\n"})
        
        def load_and_start_worker():
            try:
                load_model(target_mode)
                q.put({"action": "replace", "text": ""}) 
                if target_mode == "AR":
                    ar_worker(req_messages, req_max_tokens, q)
                else:
                    diffusion_worker(req_messages, req_steps, q) # Pass steps here!
            except Exception as e:
                q.put({"action": "append", "text": f"\n[Swap Error: {str(e)}]"})
                q.put(None)

        threading.Thread(target=load_and_start_worker).start()

    else:
        q = queue.Queue()
        if GLOBAL_MODE == "AR":
            threading.Thread(target=ar_worker, args=(req_messages, req_max_tokens, q)).start()
        else:
            threading.Thread(target=diffusion_worker, args=(req_messages, req_steps, q)).start() # And pass steps here!

    async def event_generator():
        while True:
            item = await asyncio.to_thread(q.get)
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"
            q.task_done()
            await asyncio.sleep(0)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/", response_class=HTMLResponse)
async def get_index():
    if os.path.exists("index.html"):
        with open("index.html", "r") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Error: index.html not found</h1>", status_code=404)
from fastapi.responses import FileResponse, HTMLResponse


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)