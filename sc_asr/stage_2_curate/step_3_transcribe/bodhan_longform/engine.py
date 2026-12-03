"""
Audio handling and batched inference.

Batching works here because of the architecture. Indic-Transcribe is
a Canary-family AED: a FastConformer encoder with a Transformer
decoder, prompt-token conditioned. FastConformer takes
variable-length input with an attention mask -- which is why
asr._features() returns a mask at all -- so chunks of different
lengths batch by padding the mel features and zero-padding the mask.
There is no need to pad the WAVEFORM to 30s, which would feed the
encoder real silence.

Where the speedup comes from: at batch 1 the decoder is
memory-bandwidth-bound. Every step streams 1.2B parameters from HBM
to do what is essentially a matrix-vector product. At batch 8 the
same weight load serves 8 sequences and becomes a matrix-matrix
product, so those steps are close to free. The encoder is already
compute-bound and gains much less.
"""

import torch

from .diagnostics import detect_hallucination, percentile, safe_mean
from .diagnostics import token_repetition_metrics


# ============================================================
# Audio
# ============================================================

def load_audio(path, target_sr=16000):
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)

    if sr != target_sr:
        import torchaudio

        wav = torchaudio.functional.resample(
            torch.from_numpy(wav), sr, target_sr
        ).numpy()
        sr = target_sr

    return wav, sr


def plan_spans(n_samples, chunk_samples, step_samples):
    spans, start = [], 0

    while start < n_samples:
        spans.append((start, min(start + chunk_samples, n_samples)))
        start += step_samples

    return spans


def batched(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


# ============================================================
# Feature batching
# ============================================================

def build_feature_batch(asr, chunks):
    """
    Call asr._features() per chunk rather than assuming it batches,
    then pad and stack. One extra pass over mel features is
    negligible next to 1.2B parameters of encoder.
    """
    feats_list, mask_list = [], []

    for chunk in chunks:
        f, m = asr._features(chunk)

        if f.dim() == 3:
            f = f[0]
        if m.dim() == 2:
            m = m[0]

        feats_list.append(f)
        mask_list.append(m)

    # Feature layout may be (n_mel, T) or (T, n_mel); identify the
    # time axis by matching the mask length.
    time_last = feats_list[0].shape[-1] == mask_list[0].shape[0]
    max_t = max(m.shape[0] for m in mask_list)

    padded_feats, padded_masks = [], []

    for f, m in zip(feats_list, mask_list):
        pad = max_t - m.shape[0]

        if pad > 0:
            f = torch.nn.functional.pad(
                f, (0, pad) if time_last else (0, 0, 0, pad)
            )
            m = torch.nn.functional.pad(m, (0, pad), value=0)

        padded_feats.append(f)
        padded_masks.append(m)

    return torch.stack(padded_feats), torch.stack(padded_masks)


# ============================================================
# Sequence extraction
# ============================================================

def _stop_ids(asr):
    config = asr.model.generation_config
    ids = set()

    for token in (config.eos_token_id, config.pad_token_id):
        if token is None:
            continue
        if isinstance(token, (list, tuple)):
            ids.update(token)
        else:
            ids.add(token)

    return ids


def extract_row(asr, sequence, prompt, stop_ids):
    """
    Batched generate() pads finished rows out to the length of the
    longest row. Cut at the first stop token after the prompt so a
    row that finished early does not carry a tail of pad tokens into
    the diagnostics.
    """
    cut = len(sequence)

    for i in range(len(prompt), len(sequence)):
        if sequence[i] in stop_ids:
            cut = i + 1
            break

    return asr.tokenizer.strip_prompt_and_trim(sequence[:cut], prompt)


# ============================================================
# Per-row generation diagnostics
# ============================================================

def generation_diagnostics_row(out, generated_ids, row):
    """
    Confidence and entropy are DIAGNOSTIC ONLY -- they never gate
    acceptance. Degenerate repetition is a HIGH-confidence failure:
    once the decoder is in a loop each next token is nearly fully
    predicted, so probabilities approach 1.0 and entropy collapses.
    A confidence threshold would pass the hallucination and reject
    the genuinely hard accented or noisy segment where the output is
    most needed. Structure is the right signal; confidence is not.
    """
    metrics = {
        "num_tokens": len(generated_ids),
        "mean_probability": None,
        "median_probability": None,
        "p10_probability": None,
        "min_probability": None,
        "fraction_p_lt_01": None,
        "mean_log_probability": None,
        "median_log_probability": None,
        "p10_log_probability": None,
        "mean_entropy": None,
        "median_entropy": None,
        "p90_entropy": None,
        "max_entropy": None,
    }

    scores = getattr(out, "scores", None)
    if not scores:
        return metrics

    probabilities, log_probabilities, entropies = [], [], []

    for step, score in enumerate(scores):
        if step >= len(generated_ids):
            break

        log_probs = torch.log_softmax(score[row].float(), dim=-1)
        probs = torch.exp(log_probs)

        token_id = generated_ids[step]

        probabilities.append(probs[token_id].item())
        log_probabilities.append(log_probs[token_id].item())
        entropies.append(-(probs * log_probs).sum().item())

    if not probabilities:
        return metrics

    metrics.update(
        mean_probability=safe_mean(probabilities),
        median_probability=percentile(probabilities, 50),
        p10_probability=percentile(probabilities, 10),
        min_probability=min(probabilities),
        fraction_p_lt_01=sum(p < 0.1 for p in probabilities) / len(probabilities),
        mean_log_probability=safe_mean(log_probabilities),
        median_log_probability=percentile(log_probabilities, 50),
        p10_log_probability=percentile(log_probabilities, 10),
        mean_entropy=safe_mean(entropies),
        median_entropy=percentile(entropies, 50),
        p90_entropy=percentile(entropies, 90),
        max_entropy=max(entropies),
    )

    return metrics


# ============================================================
# Batched transcription
# ============================================================

def transcribe_arrays(
    asr,
    arrays,
    langs,
    max_new_tokens,
    output_scores=False,
    metrics=None,
):
    """
    Transcribe a batch of arbitrary waveform arrays.

    This is the primitive the scheduler needs: the arrays in one call
    may come from DIFFERENT audio files belonging to different
    requests. Nothing about the model cares -- each chunk is an
    independent encoder pass plus an independent decode, with no
    shared state across rows. Batching across requests is therefore
    exactly as safe as batching within one.

    `langs` is per-row. Prompts must all be the same token length to
    stack into decoder_input_ids; Canary-style prompts are fixed
    format, so mixed languages batch fine, but we check rather than
    assume.
    """
    chunks = [torch.from_numpy(a) for a in arrays]

    stage = metrics.stage if metrics is not None else _null_stage

    with stage("features"):
        feats, mask = build_feature_batch(asr, chunks)

    prompts = [
        asr.tokenizer.encode_prompt(lang, itn=False, romanized=False)
        for lang in langs
    ]

    if len({len(p) for p in prompts}) != 1:
        raise ValueError(
            "prompt lengths differ across languages in one batch; "
            "the scheduler must group these separately"
        )

    decoder_input_ids = torch.tensor(prompts, device=asr.device)

    with stage("generate"):
        with torch.inference_mode():
            out = asr.model.generate(
                input_features=feats,
                attention_mask=mask,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                output_scores=output_scores,
            )

    stop_ids = _stop_ids(asr)
    results = []

    with stage("decode_and_diagnose"):
        for row in range(len(arrays)):
            generated_ids = extract_row(
                asr, out.sequences[row].tolist(), prompts[row], stop_ids
            )

            text = asr.tokenizer.decode(generated_ids)

            generation = (
                generation_diagnostics_row(out, generated_ids, row)
                if output_scores
                else {"num_tokens": len(generated_ids)}
            )

            repetition = token_repetition_metrics(generated_ids)
            suspicious, reasons = detect_hallucination(text, repetition)

            results.append({
                "text": text,
                "token_ids": generated_ids,
                "hit_max_tokens": len(generated_ids) >= max_new_tokens,
                "suspicious": suspicious,
                "fallback_required": suspicious,
                "reasons": reasons,
                "resolved_by": "primary",
                **generation,
                **repetition,
            })

    return results


def transcribe_batch(
    asr,
    wav,
    sr,
    spans,
    lang,
    max_new_tokens,
    output_scores=True,
    metrics=None,
):
    """
    Single-file wrapper over transcribe_arrays, used by the CLI.

    output_scores costs batch * vocab * 4 bytes * steps of GPU
    memory -- at batch 8, a 64k vocab and 256 steps that is ~0.5 GB.
    """
    arrays = [wav[start:end] for start, end in spans]

    results = transcribe_arrays(
        asr, arrays, [lang] * len(spans), max_new_tokens,
        output_scores=output_scores, metrics=metrics,
    )

    for result, (start, end) in zip(results, spans):
        result["index"] = None
        result["start"] = start / sr
        result["end"] = end / sr
        result["duration"] = (end - start) / sr

    return results


class _NullStage:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _null_stage(name, sync=True):
    return _NullStage()


# ============================================================
# Driver
# ============================================================

def transcribe_file(
    asr,
    wav,
    sr,
    spans,
    lang,
    max_new_tokens,
    batch_size=1,
    output_scores=True,
    metrics=None,
    verbose=True,
):
    """batch_size=1 is the sequential path -- same code, B=1."""
    import time

    from .metrics import cuda_sync

    results = []

    for group in batched(spans, batch_size):
        cuda_sync()
        t0 = time.perf_counter()

        group_results = transcribe_batch(
            asr, wav, sr, group, lang, max_new_tokens,
            output_scores=output_scores, metrics=metrics,
        )

        cuda_sync()
        latency = time.perf_counter() - t0

        if metrics is not None:
            metrics.record_batch(
                latency, len(group), [r["num_tokens"] for r in group_results]
            )

        if verbose:
            print(
                f"[ASR] {group[0][0] / sr:7.2f}s .. {group[-1][1] / sr:7.2f}s  "
                f"B={len(group)}  {latency:6.2f}s  "
                f"tokens={[r['num_tokens'] for r in group_results]}"
            )

        results.extend(group_results)

    for i, result in enumerate(results):
        result["index"] = i

    return results


# ============================================================
# Batch/sequential equivalence check
# ============================================================

def check_batch_equivalence(
    asr, wav, sr, spans, lang, max_new_tokens, batch_size=4, n_check=8
):
    """
    Run the first n_check spans at B=1 and at B=batch_size, compare
    decoded text.

    This is not optional. FastConformer's convolutional subsampling
    and depthwise conv modules must exclude padded frames from their
    receptive field. NeMo does this correctly; a custom HF port may
    not. If padding leaks, batched output drifts from sequential
    output silently, and only on the rows that got padded.

    Include the final short span in the check -- it is the only one
    that actually exercises padding, since every other chunk is
    exactly 30s.
    """
    subset = spans[:n_check]

    if spans and spans[-1] not in subset:
        subset = subset + [spans[-1]]

    sequential = []
    for span in subset:
        sequential.extend(
            transcribe_batch(asr, wav, sr, [span], lang, max_new_tokens,
                             output_scores=False)
        )

    batch_results = []
    for group in batched(subset, batch_size):
        batch_results.extend(
            transcribe_batch(asr, wav, sr, group, lang, max_new_tokens,
                             output_scores=False)
        )

    mismatches = 0

    for i, (a, b) in enumerate(zip(sequential, batch_results)):
        if a["text"] == b["text"]:
            print(f"[CHECK {i}] OK")
        else:
            mismatches += 1
            print(f"[CHECK {i}] MISMATCH")
            print("    B=1:", a["text"])
            print("    B=N:", b["text"])

    print(f"\n{len(subset) - mismatches}/{len(subset)} identical")
    return mismatches == 0


# ============================================================
# Batch size sweep
# ============================================================

def benchmark_batch_sizes(
    asr, wav, sr, spans, lang, max_new_tokens,
    batch_sizes=(1, 2, 4, 8, 16), output_scores=False,
):
    import time

    from .metrics import cuda_sync, peak_memory_gb, reset_peak_memory

    audio_seconds = len(wav) / sr

    # Warm up: the first call pays for cuDNN autotuning and lazy init.
    transcribe_batch(asr, wav, sr, spans[:1], lang, max_new_tokens,
                     output_scores=False)
    cuda_sync()

    print(f"\n{'batch':>6} {'wall s':>9} {'RTF':>8} {'RTFx':>8} "
          f"{'chunk lat':>10} {'waste':>7} {'peak GB':>9} {'speedup':>8}")

    baseline = None
    rows = []

    for bs in batch_sizes:
        reset_peak_memory()
        cuda_sync()
        t0 = time.perf_counter()

        token_counts_per_batch = []

        for group in batched(spans, bs):
            group_results = transcribe_batch(
                asr, wav, sr, group, lang, max_new_tokens,
                output_scores=output_scores,
            )
            token_counts_per_batch.append([r["num_tokens"] for r in group_results])

        cuda_sync()
        elapsed = time.perf_counter() - t0
        baseline = baseline or elapsed

        wastes = []
        for counts in token_counts_per_batch:
            budget = max(counts) * len(counts)
            if budget:
                wastes.append((budget - sum(counts)) / budget)

        waste = sum(wastes) / len(wastes) if wastes else 0.0
        n_chunks = len(spans)

        rows.append({
            "batch_size": bs,
            "wall": elapsed,
            "rtf": elapsed / audio_seconds,
            "rtfx": audio_seconds / elapsed,
            "chunk_latency": elapsed / n_chunks,
            "step_waste": waste,
            "peak_gb": peak_memory_gb(),
            "speedup": baseline / elapsed,
        })

        print(f"{bs:>6} {elapsed:>9.2f} {elapsed / audio_seconds:>8.4f} "
              f"{audio_seconds / elapsed:>8.1f} {elapsed / n_chunks:>10.3f} "
              f"{waste * 100:>6.1f}% {peak_memory_gb():>9.2f} "
              f"{baseline / elapsed:>7.2f}x")

    return rows
