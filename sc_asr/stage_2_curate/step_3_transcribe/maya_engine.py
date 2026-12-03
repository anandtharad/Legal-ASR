"""
Maya Transcribe engine: load once, transcribe a batch of waveforms.

The service keeps exactly one of these. Everything that follows exists
so that the GPU sees batches instead of one clip at a time, because a
batch of one spends most of its wall clock in autoregressive decode with
the device mostly idle.

Batched generation is only correct if the prompt side is padded on the
left; otherwise rows that pad shorter prompts on the right decode from
the wrong position. `selftest` checks batch output against sequential
output on real audio, and the service refuses to batch if they disagree.
"""

import os
import time

import numpy as np
import torch

DEFAULT_MODEL_PATH = "/home/user1/ASR/anand/maya-transcribe"
DEFAULT_LANGUAGE = "Hindi"
DEFAULT_STYLE = "native"


class MayaEngine:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, device=None,
                 max_new_tokens=512, do_sample=False):
        from transformers import AutoProcessor, AutoModelForMultimodalLM

        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample

        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=False
        )

        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            device_map=device or "auto",
            trust_remote_code=False
        )
        self.model.eval()

        self.device = self.model.device
        self.dtype = self.model.dtype

        # Left padding is what makes a mixed-length batch decode
        # correctly. Set it on whichever tokenizer the processor exposes.
        self.padding_side_set = self._force_left_padding()

        # Flipped to False by the service if selftest fails.
        self.batch_safe = True

    def _force_left_padding(self):
        touched = []

        for name in ("tokenizer", "text_tokenizer"):
            tok = getattr(self.processor, name, None)
            if tok is not None and hasattr(tok, "padding_side"):
                tok.padding_side = "left"
                touched.append(name)

        if hasattr(self.processor, "padding_side"):
            try:
                self.processor.padding_side = "left"
                touched.append("processor")
            except Exception:
                pass

        return touched

    # ----------------------------------------------------------

    def _prepare(self, arrays, language, style):
        """One processor call for the whole batch."""
        audio = [np.ascontiguousarray(a, dtype=np.float32) for a in arrays]

        return self.processor.apply_transcription_request(
            audio=audio if len(audio) > 1 else audio[0],
            prompt=f"style: {style}",
            language=language,
        ).to(self.device, self.dtype)

    def transcribe(self, arrays, language=DEFAULT_LANGUAGE,
                   style=DEFAULT_STYLE):
        """
        arrays: list of 16 kHz float32 mono waveforms.
        Returns a list of dicts, one per input, in input order.
        """
        if not arrays:
            return []

        if len(arrays) > 1 and not self.batch_safe:
            out = []
            for one in arrays:
                out.extend(self.transcribe([one], language, style))
            return out

        started = time.time()

        inputs = self._prepare(arrays, language, style)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
            )

        generated = output_ids[:, prompt_len:]

        decoded = self.processor.decode(
            generated, return_format="transcription_only"
        )

        if not isinstance(decoded, (list, tuple)):
            decoded = [decoded]

        elapsed = time.time() - started
        new_tokens = int(generated.shape[0] * generated.shape[1])

        results = []
        for i in range(len(arrays)):
            text = str(decoded[i]).strip() if i < len(decoded) else ""
            results.append({
                "text": text,
                "language": language,
                "style": style,
                "batch_size": len(arrays),
                "batch_seconds": round(elapsed, 3),
                "generated_tokens": new_tokens,
            })

        return results

    # ----------------------------------------------------------

    def selftest(self, arrays, language=DEFAULT_LANGUAGE,
                 style=DEFAULT_STYLE, verbose=True):
        """
        Transcribe the same clips batched and one at a time, and compare.

        Equality is the only acceptable result: if a batch changes the
        transcript, batching is silently corrupting output and must be
        turned off rather than traded for throughput.
        """
        if len(arrays) < 2:
            raise ValueError("selftest needs at least two clips")

        sequential = []
        t0 = time.time()
        for one in arrays:
            sequential.append(self.transcribe([one], language, style)[0]["text"])
        seq_seconds = time.time() - t0

        t0 = time.time()
        batched = [
            r["text"] for r in self.transcribe(arrays, language, style)
        ]
        batch_seconds = time.time() - t0

        matches = [a == b for a, b in zip(sequential, batched)]

        if verbose:
            print(f"padding_side set on: {self.padding_side_set or 'nothing'}")
            print(f"sequential: {seq_seconds:.2f}s for {len(arrays)} clips "
                  f"({seq_seconds / len(arrays):.2f}s each)")
            print(f"batched:    {batch_seconds:.2f}s for {len(arrays)} clips "
                  f"({batch_seconds / len(arrays):.2f}s each)")
            if batch_seconds > 0:
                print(f"speedup:    {seq_seconds / batch_seconds:.2f}x")
            print(f"identical:  {sum(matches)}/{len(matches)}")

            for i, (a, b) in enumerate(zip(sequential, batched)):
                if a != b:
                    print(f"\n  MISMATCH row {i}")
                    print(f"    sequential: {a[:160]}")
                    print(f"    batched:    {b[:160]}")

        return {
            "ok": all(matches),
            "rows": len(arrays),
            "identical": sum(matches),
            "sequential_seconds": seq_seconds,
            "batch_seconds": batch_seconds,
            "speedup": (seq_seconds / batch_seconds) if batch_seconds else 0.0,
            "sequential": sequential,
            "batched": batched,
        }
