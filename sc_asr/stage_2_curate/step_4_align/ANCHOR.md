# How `anchor.py` works

## The problem

The hearing's audio is cut into short pieces (spans), each with a start and end time.
The court's transcript is one long text with **no times in it**. To build training data
we need to know which transcript words belong to which span: we have to cut the
transcript into the same pieces as the audio.

Think of an audiobook: you have the book's text and the recording chopped into clips,
in order, with no page numbers. To find where each clip is in the book you listen to a
clip, search the book for a phrase you heard, and find its place. Clips too muffled to
recognise must be whatever text sits between the clips you did find. That is all
`anchor.py` does. The model (Whisper) does the listening.

## A worked example (made up, to show the steps clearly)

The transcript, with each word numbered:

```
 0 my       1 lords    2 the      3 petitioner  4 seeks   5 a        6 stay
 7 pending  8 the      9 appeal  10 which      11 was    12 filed   13 last
14 week    15 of      16 the     17 order      18 passed 19 by      20 the
21 high    22 court   23 we      24 submit     25 that   26 the     27 order
28 is      29 without 30 jurisdiction  31 and  32 the    33 matter  34 may
35 be      36 listed  37 next    38 week
```

Five spans, in time order, as the model heard them (S2 and S3 badly misheard):

| span | audio | model text | limit (5 words per second) |
|---|---|---|---|
| S1 | 3 s | my lords the petitioner seeks a stay | 15 words |
| S2 | 1 s | spending a peel | 5 words |
| S3 | 2 s | wit was fried lust weak | 10 words |
| S4 | 4 s | of the order passed by the high court | 20 words |
| S5 | 2 s | we submit that the order is without | 10 words |

### Step 1: match (`match_words`)

All the model's words are lined up against the transcript. Only **runs of 3 or more
words in a row** that appear in both count; a single word like "the" appears everywhere
and proves nothing.

| span | matched transcript words |
|---|---|
| S1 | 0-6 |
| S2 | none ("spending a peel" is not in the transcript) |
| S3 | none |
| S4 | 15-22 |
| S5 | 23-29 |

### Step 2: pin (`find_pins`)

A span with matched words is **pinned** from its first matched word to its last.
Pins must run forward: a span whose pin would start before the previous pin ends is
unpinned again, because that match must be a coincidence.

| span | pin |
|---|---|
| S1 | 0-6 |
| S2 | not pinned |
| S3 | not pinned |
| S4 | 15-22 |
| S5 | 23-29 |

### Step 3: fill the gaps (`place_windows`)

The audio and the transcript are in the same order. S1 ends at word 6 and S4 starts at
word 15, so whatever was said between them is words 7-14, "pending the appeal which was
filed last week" (8 words). The spans between them in the audio are S2 and S3, so those
8 words belong to S2 and S3.

- **Order is fixed by time.** S2 was spoken before S3, so S2 gets the first words and
  S3 the rest. It is like cutting a ribbon: the order of the pieces never changes, only
  where the cut goes.
- **Where to cut: by how many words the model heard.** The model gets words wrong but
  usually gets *how many* about right ("pending the appeal" came out as "spending a peel":
  still 3 words). S2 heard 3 words and S3 heard 5, so the 8 words are split 3 : 5.

```
words 7-14:  pending the appeal | which was filed last week
             └──── S2 (3) ────┘ └─────── S3 (5) ───────┘
```

If S2 had heard 5 words and S3 3, S2 would still get the first words, just more of them.

If a pinned span has words before its pin that did not match, it also takes a share of
the gap before it (its window then starts before its pin).

### Step 4: extend the tails (`place_windows`)

Each pinned span extends forward to the start of the next window, within its limit.
S5 is pinned to 23-29 (7 words) and may own 10, so it takes 3 more: "jurisdiction and
the". The rest, "matter may be listed next week", is **left unassigned**: it is in the
transcript but was not said in this audio (for example, the recording ended).

### The result

| span | transcript window |
|---|---|
| S1 | my lords the petitioner seeks a stay |
| S2 | pending the appeal |
| S3 | which was filed last week |
| S4 | of the order passed by the high court |
| S5 | we submit that the order is without jurisdiction and the |

S2 and S3, which the model got completely wrong, still get the right transcript words,
only from where they sit and how long they are.

## A real example: hearing 118052024_2024-03-15

The same steps on real data: the first 3 minutes of this hearing (24 spans), Whisper's
text as the pivot, and the court's transcript. 22 spans were pinned by their own words,
2 were placed in gaps, 1 hit its limit. The last column is what happened to each span
afterwards: step 2.5 built its target from BODHAN's text, and stage 3 kept it only if
target and window agree (NED under 0.15).

**Pinned spans get the right window.** Span 3 (12.9 s):

| | text |
|---|---|
| Whisper heard | "This is an application which has been moved by the election commission of India. This is for a minor modification. ..." |
| pinned to transcript words | 37-75 |
| window | "this is an application which has been moved by the election commission of india my lord this for a minor modification ..." |
| outcome | NED 0.13, kept |

**A span in a gap gets a guess.** Spans 16, 17 and 18, with transcript words 386-405:

```
386 the  387 bond  388 number  389 we  390 have  391 no  392 problems  393 at  394 all
395 lordships  396 may  397 issue  398 notice  399 to  400 sbi  401 my  402 lords
403 my  404 lord  405 may ...
```

| span | audio | Whisper heard | step | window | outcome |
|---|---|---|---|---|---|
| 16 | 10.0 s | "... if they disclose the bond number we have no problem" | pinned, ends at word 391 | words 358-391 | NED 0.15, kept |
| 17 | 3.5 s | "Yes." | not pinned: the only span in the gap 392-402 | words 392-402: "problems at all lordships may issue notice to sbi my lords" | NED 0.52, dropped |
| 18 | 5.3 s | "My Lord, may I mention, my Lord? ... may I issue notice to SBI, my ..." | pinned, starts at word 403 | words 403-420 | NED 0.30, dropped |

Span 17 is the only span between two pins, so it is given the whole gap (11 words, within
its limit of 17). Whisper heard just "Yes."; BODHAN heard "not just me to that sort of to
SBI ...", so the speech probably was partly "lordships may issue notice to SBI", but the
start of the gap ("problems at all") was most likely the end of span 16. The guess is
partly wrong, target and window disagree, and the span is dropped from training.

**The limit.** Span 23 (2.2 s, limit 11 words) was pinned to "this court had directed
that" and its tail took 6 more words up to the limit ("election commission of india that
eci"), but the audio stopped at "that" (the 3-minute cut). Its NED is 0.58 and it is
dropped. The remaining 915 transcript words are left unassigned: they are after the cut.

So on real data the matching (steps 1-2) is reliable; the gap and tail steps (3-4) are a
best guess about which unmatched words a span said. When the guess is wrong, the span's
target and window disagree, and stage 3's NED filter keeps it out of training.

After anchoring, `align.py` trims words at either end of a window that no model heard, exactly or
as a sound-alike (`erode_edges`): span 17 loses "problems" (span 16's last word) and span 23 loses
"eci" (after the audio stopped). It stops at the first word any model heard and never trims more
than 40% of a window.

## The rules that keep it safe

- **The limit:** a span never gets more than 5 transcript words per second of its audio
  (`MAX_WORDS_PER_SECOND`), so one short span cannot swallow a long passage.
- **Rounding:** if rounding the shares gives out more words than the gap holds, the
  extra is taken back from the last spans (`share`).
- **Nothing matched at all:** the whole transcript is shared out in time order by the
  same word-count rule, within the limits.
- **It is an estimate.** A window can be off by a word or two. Step 2.5 corrects BODHAN's
  text toward these windows, and stage 3 drops any span whose text and window still
  disagree too much (NED filter).
- `align.py` rejects the whole transcript if fewer than 35% of Whisper's words are found
  in it: then the transcript is not of this audio.
