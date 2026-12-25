"""
The two frozen models. WhisperEncoder turns a clip into frames. SpeechLLM is a text LLM whose hidden states, at the
audio positions, are overwritten with the bridge's vectors just before decoder layer L (L = 0 is the usual place,
the input embeddings).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

SR = 16000
PROMPT = "Repeat verbatim what the user said."
ENCODER = "openai/whisper-large-v3-turbo"
LLM = "Qwen/Qwen3.5-4B"


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def trim_and_normalize(wav, pad_s=0.08, rel=0.06, floor=0.006, target_rms=0.08):
    """Cut leading and trailing silence and set the loudness, exactly as L3Voice does."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(x) < 320:
        return x
    n = len(x) // 320
    rms = np.sqrt(np.mean(x[:n * 320].reshape(n, 320) ** 2, axis=1) + 1e-12)
    loud = np.where(rms > max(float(rms.max()) * rel, floor))[0]
    if len(loud):
        pad = round(pad_s * SR / 320)
        x = x[max(0, loud[0] - pad) * 320:min(n, loud[-1] + 1 + pad) * 320]
    level = float(np.sqrt(np.mean(x * x) + 1e-12))
    return np.clip(x * (target_rms / level), -0.99, 0.99) if level > 1e-5 else x


class WhisperEncoder:
    """Clip -> [frames, 2 * d]: the hidden states three quarters up the encoder and at its top, side by side."""

    def __init__(self, name=ENCODER):
        from transformers import WhisperFeatureExtractor, WhisperModel
        self.fe = WhisperFeatureExtractor.from_pretrained(name)
        self.dtype = torch.float16 if device() == "cuda" else torch.bfloat16
        self.enc = WhisperModel.from_pretrained(name, dtype=self.dtype).encoder.to(device()).eval()
        self.mid = self.enc.config.encoder_layers * 3 // 4

    @torch.no_grad()
    def __call__(self, wavs):
        """Up to 30 s per clip. Returns one float16 array per clip."""
        wavs = [trim_and_normalize(w)[:30 * SR] for w in wavs]
        mel = self.fe(wavs, sampling_rate=SR, return_tensors="pt").input_features.to(device(), self.dtype)
        out = self.enc(mel, output_hidden_states=True)
        both = torch.cat([out.hidden_states[self.mid], out.last_hidden_state], -1).float().cpu()
        return [both[i, :max(4, min(1500, math.ceil(len(w) / 320)))].numpy().astype(np.float16)
                for i, w in enumerate(wavs)]


class SpeechLLM:
    def __init__(self, name=LLM, checkpointing=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device())
        self.lm.requires_grad_(False).eval()
        if checkpointing:                    # needs train mode; these LLMs have no dropout, so nothing else changes
            self.lm.gradient_checkpointing_enable()
            self.lm.train()
        self.layers = self.lm.model.layers
        self.d = self.lm.config.hidden_size
        text = self.tok.apply_chat_template([{"role": "system", "content": PROMPT}, {"role": "user", "content": "@@"}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        self.pre, self.suf = (self.encode(p) for p in text.split("@@"))
        self.slot = self.encode(" hello")[0]          # placeholder at the audio positions, below layer L
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.stop = sorted({self.end, self.tok.eos_token_id})

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def _batch(self, middles, targets=None, left=False):
        """Pad pre + middle + suf (+ target) rows. Returns ids, attention mask, and where the middle and targets are."""
        rows = []
        for i, m in enumerate(middles):
            t = targets[i] if targets else []
            rows.append((self.pre + m + self.suf + t, len(self.pre), len(m), len(t)))
        n = max(len(r[0]) for r in rows)
        ids = torch.full((len(rows), n), self.end)
        att, mid, tgt = (torch.zeros(len(rows), n, dtype=torch.bool) for _ in range(3))
        for i, (row, p, m, t) in enumerate(rows):
            o = n - len(row) if left else 0
            ids[i, o:o + len(row)] = torch.tensor(row)
            att[i, o:o + len(row)] = True
            mid[i, o + p:o + p + m] = True
            tgt[i, o + len(row) - t:o + len(row)] = True
        return [x.to(device()) for x in (ids, att, mid, tgt)]

    def _inject(self, layer, where, vectors):
        """Hook: before `layer`, hidden states at `where` become `vectors` (skipped for later, one-token steps)."""
        def hook(_module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            if h.shape[1] != where.shape[1]:
                return None
            h = h.detach().clone()
            h[where] = vectors.to(h.dtype)
            return ((h,) + args[1:], kwargs) if args else (args, {**kwargs, "hidden_states": h})
        return self.layers[layer].register_forward_pre_hook(hook, with_kwargs=True)

    @torch.no_grad()
    def text_states(self, text, layers):
        """{layer: [tokens, d]}: the LLM's hidden states before each layer while it reads `text`."""
        ids, _, mid, _ = self._batch([self.encode(text)])
        got, hooks = {}, []
        for l in layers:
            def hook(_m, args, kwargs, l=l):
                got[l] = (args[0] if args else kwargs["hidden_states"])[mid].float().cpu()
            hooks.append(self.layers[l].register_forward_pre_hook(hook, with_kwargs=True))
        try:
            self.lm.model(input_ids=ids, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        return got

    def _run(self, middles, targets, hook=None):
        ids, att, mid, tgt = self._batch(middles, targets)
        h = hook(mid) if hook else None
        try:
            out = self.lm.model(input_ids=ids, attention_mask=att.long(), use_cache=False).last_hidden_state
        finally:
            if h:
                h.remove()
        before = tgt.roll(-1, 1)                      # each target token is predicted one position earlier
        first = tgt.float().argmax(1) - 1             # end of the prompt: where the answer starts
        return self.lm.lm_head(out[before]).float(), ids[tgt], out[torch.arange(len(out)), first].float()

    def loss(self, vectors, k_len, texts, layer, kl=False, temp=2.0):
        """Loss of writing `texts` from the audio vectors. kl=True adds the paper's distillation terms: match the
        same LLM's output distribution and end-of-prompt state when it reads the text instead."""
        targets = [self.encode(t) + [self.end] for t in texts]
        flat = torch.cat([v[:k] for v, k in zip(vectors, k_len)])
        logits, gold, state = self._run([[self.slot] * int(k) for k in k_len], targets,
                                        lambda mid: self._inject(layer, mid, flat))
        ce = F.cross_entropy(logits, gold)
        if not kl:
            return ce
        with torch.no_grad():
            t_logits, _, t_state = self._run([self.encode(t) for t in texts], targets)
        div = F.kl_div(F.log_softmax(logits / temp, -1), F.softmax(t_logits / temp, -1),
                       reduction="batchmean") * temp ** 2
        return 0.7 * div + 0.3 * ce + 0.5 * (1 - F.cosine_similarity(state, t_state).mean())

    @torch.no_grad()
    def transcribe(self, vectors, k_len, layer, max_new):
        """Greedy transcripts of a batch."""
        ids, att, mid, _ = self._batch([[self.slot] * int(k) for k in k_len], left=True)
        flat = torch.cat([v[:k] for v, k in zip(vectors, k_len)])
        hook = self._inject(layer, mid, flat)
        try:
            out = self.lm.generate(input_ids=ids, attention_mask=att.long(), max_new_tokens=max_new, do_sample=False,
                                   eos_token_id=self.stop, pad_token_id=self.end)
        finally:
            hook.remove()
        return [self.tok.decode(o, skip_special_tokens=True).strip() for o in out[:, ids.shape[1]:]]
