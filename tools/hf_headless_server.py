import os
from pathlib import Path
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PRIMARY_MODEL_ID = os.environ.get("HF_MODEL_ID", "Qwen/Qwen2.5-Coder-7B-Instruct")

app = FastAPI()
tokenizer = None
model = None
loaded_model_id = None


class ChatRequest(BaseModel):
    model: str = "deepseek"
    messages: list[dict]
    temperature: float = 0.0
    max_tokens: int = 512


def find_cached_fallback_models() -> list[str]:
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if not cache_dir.exists():
        return []
    candidates = []
    for p in cache_dir.iterdir():
        if not (p.is_dir() and p.name.startswith("models--")):
            continue
        mid = p.name[len("models--"):].replace("--", "/")
        if mid == PRIMARY_MODEL_ID:
            continue
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        if size > 100_000_000:
            candidates.append((size, mid))
    candidates.sort(reverse=True)
    return [mid for _, mid in candidates]


def try_load(model_id: str, bnb_config: BitsAndBytesConfig):
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        local_files_only=True,
    )
    return tok, mdl


@app.on_event("startup")
def load_model():
    global tokenizer, model, loaded_model_id
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    for mid in [PRIMARY_MODEL_ID, *find_cached_fallback_models()]:
        try:
            tokenizer, model = try_load(mid, bnb_config)
            loaded_model_id = mid
            return
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        except Exception:
            torch.cuda.empty_cache()
            continue
    raise RuntimeError("No cached Hugging Face model could be loaded onto cuda:0.")


@app.get("/health")
def health():
    return {"status": "ok", "model": loaded_model_id}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": loaded_model_id or "deepseek", "object": "model"}]}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    try:
        prompt = tokenizer.apply_chat_template(
            req.messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        max_new = min(req.max_tokens, 384)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=req.temperature > 0.0,
                temperature=req.temperature if req.temperature > 0.0 else None,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        del inputs, outputs
        torch.cuda.empty_cache()
        return {
            "id": "chatcmpl-hf",
            "object": "chat.completion",
            "model": loaded_model_id or req.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text, "tool_calls": []},
                "finish_reason": "stop",
            }],
        }
    except Exception as exc:
        torch.cuda.empty_cache()
        return {
            "id": "chatcmpl-hf-err",
            "object": "chat.completion",
            "model": loaded_model_id or req.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"ERROR: {exc}", "tool_calls": []},
                "finish_reason": "stop",
            }],
        }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8082, log_level="warning")
