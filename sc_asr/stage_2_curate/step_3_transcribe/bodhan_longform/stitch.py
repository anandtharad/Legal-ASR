"""
Assemble chunk transcripts into one long-form transcript.

The whole exercise rests on one invariant: with a fixed chunk size
and a fixed hop, the tail of chunk k is the head of chunk k+1. Every
alignment call anchors the previous side at the end of the previous
transcript for that reason.

The invariant DIES whenever a chunk is dropped or replaced. Chunk 3
ends at 108s and chunk 5 begins at 130s -- 22 seconds apart, sharing
no audio at all. The old code hit that case by `continue`-ing
without updating previous_text, so chunk 5 got aligned against chunk
3 and any coincidental 3-word match deleted real words. Kannada
supplies coincidences readily: high-frequency function words plus
agglutinative morphology mean two unrelated stretches share suffixes
constantly, and a 0.78 similarity threshold accepts near-misses.

So: `anchor_valid` is cleared whenever continuity breaks, and the
next accepted chunk is appended whole.
"""

from .align import find_best_overlap, format_alignment, normalize_for_matching

GAP_MARKER = "[[gap]]"


def _fallback_markers(result):
    return (
        f"[[fallback:{result['start']:.2f}-{result['end']:.2f}]]",
        "[[/fallback]]",
    )


def stitch_transcripts(
    results,
    min_words=3,
    max_words=30,
    min_similarity=0.78,
    min_coverage=0.60,
    search_radius=12,
    stitch_fallback_text=False,
    mark_gaps=True,
    verbose=True,
):
    """
    Returns (transcript, report).

    Each result may carry `fallback` (a FallbackResult). If present,
    its text is spliced in place of the primary text.

    Fallback text is inserted as a BLOCK by default rather than
    aligned. A different model has different lexical conventions --
    spacing, ITN, sandhi resolution, sometimes script -- so
    word-similarity across that seam is unreliable, and a false
    alignment deletes real words. The cost of a block insert is up
    to 4 seconds of duplicated wording at each edge, which is
    visible and fixable. Set stitch_fallback_text=True to attempt
    alignment anyway.
    """
    final_words = []
    previous_text = None
    anchor_valid = False

    report = {
        "chunks": len(results),
        "accepted": 0,
        "fallback_spliced": 0,
        "unresolved": 0,
        "appended_whole": 0,
        "aligned": 0,
        "methods": {},
        "gaps": [],
    }

    log = (lambda *a: print(*a)) if verbose else (lambda *a: None)

    for index, result in enumerate(results):
        fallback = result.get("fallback")
        is_fallback = fallback is not None and getattr(fallback, "ok", False)

        # ----------------------------------------------------
        # Unresolved: flagged and no fallback text available
        # ----------------------------------------------------
        if result["fallback_required"] and not is_fallback:
            log(f"[STITCH] chunk {index}: UNRESOLVED "
                f"({result['start']:.2f}-{result['end']:.2f}s) "
                f"reasons={','.join(result['reasons'])}")

            report["unresolved"] += 1
            report["gaps"].append((result["start"], result["end"]))

            if mark_gaps:
                final_words.append(GAP_MARKER)

            anchor_valid = False
            continue

        text = normalize_for_matching(
            fallback.text if is_fallback else result["text"]
        )

        if not text:
            anchor_valid = False
            continue

        current_words = text.split()

        # ----------------------------------------------------
        # Fallback block insert
        # ----------------------------------------------------
        if is_fallback and not stitch_fallback_text:
            log(f"[STITCH] chunk {index}: FALLBACK BLOCK "
                f"({result['start']:.2f}-{result['end']:.2f}s, "
                f"model={fallback.model})")

            open_tag, close_tag = _fallback_markers(result)

            #final_words.append(open_tag)
            final_words.extend(current_words)
            #final_words.append(close_tag)

            report["fallback_spliced"] += 1

            # Continuity is broken on BOTH sides: the block was not
            # aligned in, so the next chunk must not align against
            # it either.
            previous_text = None
            anchor_valid = False
            continue

        report["accepted"] += 1

        # ----------------------------------------------------
        # First chunk, or continuity broken behind us
        # ----------------------------------------------------
        if not anchor_valid or previous_text is None:
            reason = "FIRST" if not final_words else "NO ANCHOR"
            log(f"[STITCH] chunk {index}: APPEND WHOLE ({reason})")

            final_words.extend(current_words)
            previous_text = text
            anchor_valid = True
            report["appended_whole"] += 1
            continue

        # ----------------------------------------------------
        # Normal seam
        # ----------------------------------------------------
        alignment = find_best_overlap(
            previous_text,
            text,
            min_words=min_words,
            max_words=max_words,
            min_similarity=min_similarity,
            min_coverage=min_coverage,
            search_radius=search_radius,
        )

        if alignment is None:
            log(f"[STITCH] chunk {index}: APPEND WHOLE (no overlap found)")
            final_words.extend(current_words)
            report["appended_whole"] += 1
        else:
            log(f"[STITCH] chunk {index}: ALIGNED")
            log(format_alignment(alignment, previous_text, text, max_words))

            final_words.extend(current_words[alignment["cut"]:])

            report["aligned"] += 1
            method = alignment["method"]
            report["methods"][method] = report["methods"].get(method, 0) + 1

        previous_text = text
        anchor_valid = True

    return " ".join(final_words), report
