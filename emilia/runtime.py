"""Runtime diagnostics and lazy, revision-pinned inference."""
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
import platform
import re
import shutil
import sys


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    revision: str | None
    adapter: str | None = None
    gemma: bool = False
    max_new_tokens: int = 224
    no_repeat_ngram_size: int = 0
    quantize: bool = True
    cpu_nf4: bool = False
    cuda_fp32_compute: bool = False
    thinking: bool = False


def decode_completion(tokenizer, tokens, gemma=False):
    if gemma:
        raw = tokenizer.decode(tokens, skip_special_tokens=False)
        if "<|channel>thought" in raw:
            _, boundary, final = raw.rpartition("<channel|>")
            if not boundary:
                return ""
            return tokenizer.decode(tokenizer.encode(final, add_special_tokens=False),
                                    skip_special_tokens=True).strip()
    raw = tokenizer.decode(tokens, skip_special_tokens=True).split("</think>")[-1]
    return re.sub(r"<think>.*", "", raw, flags=re.S).strip()


def environment(path):
    versions = {}
    for package in ("torch", "transformers", "peft", "trl", "accelerate", "bitsandbytes"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    report = {"python": sys.version.split()[0], "platform": platform.platform(),
              "packages": versions, "free_bytes": shutil.disk_usage(path).free, "gpus": []}
    if versions["torch"]:
        import torch
        report["cuda"] = torch.version.cuda
        for index in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(index)
            report["gpus"].append({"name": prop.name, "vram_bytes": prop.total_memory})
    return report


class Generator:
    def __init__(self, spec):
        self.spec = spec
        self.model = None
        self.tokenizer = None

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

        s = self.spec
        local = Path(s.model_id).is_dir()
        if not local and not (s.revision and re.fullmatch(r"[a-f0-9]{40}", s.revision)):
            raise ValueError("Hugging Face model must specify a commit SHA")
        kwargs = {"trust_remote_code": False}
        if not local:
            kwargs["revision"] = s.revision
        tokenizer_path = s.adapter if s.adapter and not s.gemma else s.model_id
        tokenizer_options = {"trust_remote_code": False} if tokenizer_path != s.model_id else kwargs
        if s.gemma:
            from transformers import AutoModelForMultimodalLM
            self.tokenizer = AutoProcessor.from_pretrained(tokenizer_path, **tokenizer_options)
            model_class = AutoModelForMultimodalLM
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, **tokenizer_options)
            model_class = AutoModelForCausalLM
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" and not s.cuda_fp32_compute else torch.float32
        kwargs.update(dtype=dtype)
        if s.cpu_nf4:
            if device != "cpu":
                raise RuntimeError("CPU benchmark requires a CPU-only runtime")
            kwargs.update(device_map={"": "cpu"}, dtype=torch.bfloat16,
                          quantization_config=BitsAndBytesConfig(
                              load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.bfloat16,
                              bnb_4bit_use_double_quant=True))
        if device == "cuda":
            kwargs["device_map"] = "auto"
            if s.gemma:
                kwargs["max_memory"] = {
                    i: int(torch.cuda.get_device_properties(i).total_memory * 0.87)
                    for i in range(torch.cuda.device_count())
                }
            if s.quantize:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
                )
        model = model_class.from_pretrained(s.model_id, **kwargs)
        if s.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, s.adapter, is_trainable=False)
        self.model = model.eval()

    def __call__(self, messages):
        import torch

        if self.model is None:
            self.load()
        options = {"add_generation_prompt": True, "enable_thinking": self.spec.thinking}
        if self.spec.gemma:
            tokenizer = self.tokenizer.tokenizer
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, **options)
            add_bos = not (tokenizer.bos_token and prompt.startswith(tokenizer.bos_token))
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=add_bos,
                               return_token_type_ids=False)
            eos = sorted({i for i in (tokenizer.eos_token_id,
                                      *tokenizer.encode("<turn|>", add_special_tokens=False))
                          if isinstance(i, int)})
        else:
            tokenizer = self.tokenizer
            inputs = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True,
                                                   return_tensors="pt", **options)
            inputs.pop("token_type_ids", None)
            eos = tokenizer.eos_token_id
        length = inputs["input_ids"].shape[-1]
        if length > 4096:
            raise ValueError("Savol va kontekst 4096 tokendan oshdi")
        device = self.model.get_input_embeddings().weight.device
        with torch.inference_mode():
            output = self.model.generate(
                **inputs.to(device), do_sample=False, max_new_tokens=self.spec.max_new_tokens,
                no_repeat_ngram_size=self.spec.no_repeat_ngram_size, eos_token_id=eos,
                pad_token_id=(tokenizer.eos_token_id if tokenizer.pad_token_id is None
                              else tokenizer.pad_token_id),
            )
        tokens = output[0, length:].tolist()
        eos_set = set(eos if isinstance(eos, list) else [eos])
        stop = next((i for i, token in enumerate(tokens) if token in eos_set), len(tokens))
        return decode_completion(tokenizer, tokens[:stop], gemma=self.spec.gemma)
