"""
Timing instrumentation.

Definitions, since the terms get used loosely:

  RTF   processing_time / audio_duration.
        Lower is better. RTF < 1 means faster than real time.

  RTFx  audio_duration / processing_time. The inverse. "38x
        real time." Both are reported because papers use RTF and
        vendors use RTFx.

  latency   wall time for one unit of work. Reported per batch and
            normalised per chunk. This is what matters if you ever
            put the pipeline behind a request; RTF is what matters
            for offline throughput. They are NOT interchangeable:
            batching improves RTF and worsens per-request latency.

  RTT   round-trip time of a fallback call, measured around the
        request itself.

  step waste   batched generate() runs until EVERY row hits EOS, so
               a row that finished at 60 tokens still costs the
               batch its full max. waste = (max_steps * B - sum of
               actual lengths) / (max_steps * B). High waste means
               one hallucinating chunk is dragging the batch, and
               is the main argument for a smaller batch size.
"""

import time
from collections import defaultdict

try:
    import torch
except ImportError:  # keeps this module importable without torch
    torch = None


def cuda_sync():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_memory_gb():
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    return 0.0


def reset_peak_memory():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


class Stage:
    """Context manager accumulating wall time under a named stage."""

    def __init__(self, collector, name, sync=True):
        self.collector = collector
        self.name = name
        self.sync = sync

    def __enter__(self):
        if self.sync:
            cuda_sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.sync:
            cuda_sync()
        self.collector.stages[self.name] += time.perf_counter() - self.t0
        return False


class RunMetrics:
    def __init__(self, audio_seconds):
        self.audio_seconds = audio_seconds
        self.stages = defaultdict(float)
        self.batch_latencies = []
        self.batch_sizes = []
        self.step_waste = []
        self.token_counts = []
        self.fallback_rtts = []
        self.total_seconds = 0.0
        self.peak_gb = 0.0

    def stage(self, name, sync=True):
        return Stage(self, name, sync)

    def record_batch(self, latency, batch_size, token_counts):
        self.batch_latencies.append(latency)
        self.batch_sizes.append(batch_size)
        self.token_counts.extend(token_counts)

        if token_counts:
            max_steps = max(token_counts)
            budget = max_steps * batch_size
            if budget:
                self.step_waste.append((budget - sum(token_counts)) / budget)

    def record_fallback(self, rtt):
        self.fallback_rtts.append(rtt)

    # ------------------------------------------------------------

    @staticmethod
    def _quantile(values, q):
        if not values:
            return 0.0
        values = sorted(values)
        idx = min(len(values) - 1, int(q * (len(values) - 1)))
        return values[idx]

    def summary(self):
        total = self.total_seconds or sum(self.batch_latencies) or 1e-9
        chunks = len(self.token_counts) or 1

        return {
            "audio_seconds": self.audio_seconds,
            "wall_seconds": self.total_seconds,
            "rtf": total / max(self.audio_seconds, 1e-9),
            "rtfx": self.audio_seconds / total,
            "chunks": len(self.token_counts),
            "batches": len(self.batch_latencies),
            "batch_latency_mean": (
                sum(self.batch_latencies) / len(self.batch_latencies)
                if self.batch_latencies else 0.0
            ),
            "batch_latency_p50": self._quantile(self.batch_latencies, 0.50),
            "batch_latency_p90": self._quantile(self.batch_latencies, 0.90),
            "batch_latency_max": max(self.batch_latencies, default=0.0),
            "per_chunk_latency": (
                sum(self.batch_latencies) / chunks if self.batch_latencies else 0.0
            ),
            "tokens_total": sum(self.token_counts),
            "tokens_per_second": sum(self.token_counts) / total,
            "tokens_mean": sum(self.token_counts) / chunks,
            "tokens_max": max(self.token_counts, default=0),
            "step_waste_mean": (
                sum(self.step_waste) / len(self.step_waste)
                if self.step_waste else 0.0
            ),
            "fallback_calls": len(self.fallback_rtts),
            "fallback_rtt_total": sum(self.fallback_rtts),
            "fallback_rtt_mean": (
                sum(self.fallback_rtts) / len(self.fallback_rtts)
                if self.fallback_rtts else 0.0
            ),
            "peak_gb": self.peak_gb,
            "stages": dict(self.stages),
        }

    def render(self):
        s = self.summary()

        lines = [
            "=" * 74,
            "TIMING",
            "=" * 74,
            f"  audio                {s['audio_seconds']:.2f} s",
            f"  wall                 {s['wall_seconds']:.2f} s",
            f"  RTF                  {s['rtf']:.4f}   (lower is better, <1 = faster than real time)",
            f"  RTFx                 {s['rtfx']:.1f}x",
            f"  peak GPU             {s['peak_gb']:.2f} GB",
            "",
            f"  chunks / batches     {s['chunks']} / {s['batches']}",
            f"  batch latency        mean {s['batch_latency_mean']:.3f}s   "
            f"p50 {s['batch_latency_p50']:.3f}s   "
            f"p90 {s['batch_latency_p90']:.3f}s   "
            f"max {s['batch_latency_max']:.3f}s",
            f"  per-chunk latency    {s['per_chunk_latency']:.3f} s",
            "",
            f"  decoder tokens       {s['tokens_total']} total, "
            f"mean {s['tokens_mean']:.1f}, max {s['tokens_max']}",
            f"  tokens/sec           {s['tokens_per_second']:.1f}",
            f"  batch step waste     {s['step_waste_mean'] * 100:.1f}%"
            "   (padded decoder steps; high = one slow row dragging the batch)",
        ]

        if s["fallback_calls"]:
            lines += [
                "",
                f"  fallback calls       {s['fallback_calls']}",
                f"  fallback RTT         total {s['fallback_rtt_total']:.2f}s, "
                f"mean {s['fallback_rtt_mean']:.3f}s",
            ]

        if s["stages"]:
            lines += ["", "  stage breakdown"]
            for name, seconds in sorted(
                s["stages"].items(), key=lambda kv: -kv[1]
            ):
                share = seconds / max(s["wall_seconds"], 1e-9) * 100
                lines.append(f"    {name:<18} {seconds:>8.2f} s  {share:>5.1f}%")

        return "\n".join(lines)
