"""
The ASR models, each with the same interface: Model(device).transcribe(list of 16 kHz float arrays)
-> list of {"text": ..., "score": ...}. Used by transcribe.py; the dataset uses Whisper, Hima and BODHAN,
and the others only take part in the early comparison (compare_models.py).
"""

import io
import os
import sys

import numpy as np
import soundfile as sf

MAX_NEW_TOKENS = 448


def half_precision(device):
    """bfloat16 where the GPU supports it, else float16 (float32 on CPU)."""
    import torch
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return torch.float32
    try:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


# ---------------------------------------------------------------- the three dataset models

class Whisper:
    """openai/whisper-large-v3, greedy decoding, English, 8 spans per decoding call."""
    name, model_id = "whisper", "openai/whisper-large-v3"

    def __init__(self, device):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id, dtype=self.dtype, low_cpu_mem_usage=True).to(device).eval()
        self.device = device
        cap = int(getattr(self.model.config, "max_target_positions", 448))
        self.max_new_tokens = max(32, min(MAX_NEW_TOKENS, cap - 8))

    def transcribe(self, arrays):
        import torch
        out = []
        for start in range(0, len(arrays), 8):
            inputs = self.processor(arrays[start:start + 8], sampling_rate=16000, return_tensors="pt",
                                    return_attention_mask=True)
            mask = inputs.get("attention_mask")
            with torch.no_grad():
                ids = self.model.generate(
                    inputs.input_features.to(self.device, dtype=self.dtype),
                    attention_mask=mask.to(self.device) if mask is not None else None,
                    language="en", task="transcribe", do_sample=False, num_beams=1,
                    condition_on_prev_tokens=False, return_timestamps=False,
                    max_new_tokens=self.max_new_tokens)
            out += [{"text": (t or "").strip(), "score": None}
                    for t in self.processor.batch_decode(ids, skip_special_tokens=True)]
        return out


class Hima:
    """Prahaladha/hima-asr (Qwen3-ASR encoder + Gemma decoder), English in Latin script."""
    name, model_id = "hima", "Prahaladha/hima-asr"

    def __init__(self, device):
        import torch
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(
            self.model_id, trust_remote_code=True, dtype=torch.float32).to(device).eval()

    def transcribe(self, arrays):
        texts = self.model.transcribe(list(arrays), language="en", style="native",
                                      batch_size=16, sampling_rate=16000)
        if isinstance(texts, str):
            texts = [texts]
        return [{"text": (t or "").strip(), "score": None} for t in texts]


class Bodhan:
    """bodhan-ai/indic-transcribe-core (Canary-1b-v2 fine-tune), English, numbers as words.
    A gated model: needs a Hugging Face token (HF_TOKEN). Its score is the mean log-probability."""
    name, model_id = "bodhan", "bodhan-ai/indic-transcribe-core"

    def __init__(self, device):
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(self.model_id, token=os.environ.get("HF_TOKEN")
                                     or os.environ.get("HUGGINGFACE_HUB_TOKEN"))
        sys.path.insert(0, snapshot)                 # indic_transcribe.py ships inside the model repo
        from indic_transcribe import IndicTranscribe
        from .bodhan_longform import engine
        self.engine = engine
        self.asr = IndicTranscribe.from_pretrained(snapshot, device=device)

    def transcribe(self, arrays):
        rows = self.engine.transcribe_arrays(self.asr, arrays, ["en"] * len(arrays),
                                             MAX_NEW_TOKENS, output_scores=True)
        return [{"text": (r.get("text") or "").strip(), "score": r.get("mean_log_probability")}
                for r in rows]


# ---------------------------------------------------------------- comparison only

class Maya:
    """maya-research/maya-transcribe (Qwen3-ASR fine-tune)."""
    name, model_id = "maya", "maya-research/maya-transcribe"

    def __init__(self, device):
        from huggingface_hub import snapshot_download
        from .maya_engine import MayaEngine
        self.engine = MayaEngine(model_path=snapshot_download(self.model_id), device=device)

    def transcribe(self, arrays):
        rows = self.engine.transcribe(arrays, language="Hindi", style="mixed")
        return [{"text": (r.get("text") or "").strip(), "score": None} for r in rows]


class Granite:
    """ibm-granite/granite-speech-4.1-2b, one span at a time."""
    name, model_id = "granite", "ibm-granite/granite-speech-4.1-2b"
    PROMPT = "<|audio|>transcribe the speech with proper punctuation and capitalization."

    def __init__(self, device):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id, dtype=half_precision(device), low_cpu_mem_usage=True).to(device).eval()
        self.device = device
        self.prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": self.PROMPT}], tokenize=False, add_generation_prompt=True)

    def transcribe(self, arrays):
        import torch
        out = []
        for arr in arrays:
            wav = torch.from_numpy(np.asarray(arr, dtype="float32")).unsqueeze(0)
            inputs = self.processor(self.prompt, wav, return_tensors="pt")
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            with torch.no_grad():
                ids = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)
            text = self.tokenizer.decode(ids[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            out.append({"text": (text or "").strip(), "score": None})
        return out


class Parakeet:
    """nvidia/parakeet-tdt-0.6b-v3, 8 spans per decoding call."""
    name, model_id = "parakeet", "nvidia/parakeet-tdt-0.6b-v3"

    def __init__(self, device):
        from transformers import AutoModelForTDT, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForTDT.from_pretrained(self.model_id, dtype=half_precision(device)).to(device).eval()
        self.sr = self.processor.feature_extractor.sampling_rate

    def transcribe(self, arrays):
        import torch
        out = []
        for start in range(0, len(arrays), 8):
            chunk = [np.asarray(a, dtype="float32") for a in arrays[start:start + 8]]
            inputs = self.processor(chunk, sampling_rate=self.sr).to(self.model.device, dtype=self.model.dtype)
            with torch.no_grad():
                res = self.model.generate(**inputs, return_dict_in_generate=True)
            texts = self.processor.decode(res.sequences, skip_special_tokens=True)
            out += [{"text": (t or "").strip(), "score": None} for t in ([texts] if isinstance(texts, str) else texts)]
        return out


class Gnani:
    """Gnani Vachana speech-to-text API (prisma-v3.0, en-IN). Needs GNANI_API_KEY."""
    name, URL = "gnani", "https://api.vachana.ai/stt/v3"

    def __init__(self, device=None):
        import requests
        self.key = os.environ.get("GNANI_API_KEY")
        if not self.key:
            raise RuntimeError("set GNANI_API_KEY to use the gnani model")
        self.session = requests.Session()

    def transcribe(self, arrays):
        out = []
        for arr in arrays:
            buf = io.BytesIO()
            sf.write(buf, np.clip(np.asarray(arr, dtype="float32"), -1, 1), 16000, format="WAV", subtype="PCM_16")
            try:
                r = self.session.post(
                    self.URL, headers={"X-API-Key-ID": self.key},
                    files={"audio_file": ("span.wav", buf.getvalue(), "audio/wav")},
                    data={"model": "prisma-v3.0", "language_code": "en-IN", "format": "verbatim"}, timeout=60)
                text = r.json().get("transcript", "") if r.status_code == 200 else ""
            except Exception:
                text = ""
            out.append({"text": text.strip(), "score": None})
        return out


MODELS = {m.name: m for m in (Whisper, Hima, Bodhan, Maya, Granite, Parakeet, Gnani)}
