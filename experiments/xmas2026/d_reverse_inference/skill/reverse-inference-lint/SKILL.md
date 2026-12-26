---
name: reverse-inference-lint
description: Check the reverse inferences in an fMRI manuscript ("we saw insula, therefore interoception") against the Neurosynth coordinate record. Use when asked to lint, audit or sanity-check the interpretation, discussion or region-to-process claims of a task-fMRI paper or draft.
---

# Reverse-inference lint

You find the claims; a script scores them. Never estimate a Bayes factor yourself and never edit one.

Paths below are relative to `experiments/xmas2026/d_reverse_inference/`. Python needs numpy, scipy, pandas, nibabel, nimare and
lxml. Before anything else, set `NEUROSYNTH_DATA` to a clone of https://github.com/neurosynth/neurosynth-data (the script stops if it
finds no copy), and run `scripts/00_get_atlases.sh` once to fetch the region masks.

## 1. Prepare a reading file

Save the results and discussion as plain text, paragraphs separated by blank lines. If the paper has coordinate tables, save them
as a CSV with columns `label,x,y,z,context`, where `context` is the contrast the row comes from. Fill in `context` whenever the table
gives it: you need it to match a claim to the right peak. Copy coordinates exactly; do not infer any.

If the paper reports no coordinates, omit `--coords`. Claims are then scored on an atlas mask of the region, which is less precise, and
the report says so for each claim.

    python scripts/lint.py prepare --text discussion.txt --coords peaks.csv --title "..." --abstract abstract.txt --out reading.txt

## 2. Find the claims (your job)

Read `skill/reverse-inference-lint/codebook.md`, then read all of `reading.txt` yourself. Write `claims.json` in the codebook's
format: a list with one object, `"pid": "DOC"`. The points people get wrong:

- the claim must interpret this study's own activation, not state what a region is known for
- the process the task was built to manipulate is not a reverse inference
- one claim per (region, process) pair; quotes are verbatim, 4 to 25 words, from one paragraph
- pick the concept closest to the process the authors name, not the one you associate with the region
- set `finding` to `absent` when the claim rests on activity that was *not* found, and to `decrease` for reduced activity; the wording and
  the verdict depend on it
- leave `concepts` empty if nothing fits; the script reports it as unscorable, which is the honest answer

Check it: `python scripts/validate_claims.py reading.txt claims.json` must print `OK`.

## 3. Score

    python scripts/lint.py score --reading reading.txt --claims claims.json --space MNI --out report.md --json report.json

Use `--space TAL` for Talairach coordinates. Add `--pmid` if the paper is already published, so it is not scored against itself; the
script prints whether the paper was found and removed.

## 4. Report

Give the user the report, not-supported claims first. Say plainly that:

- NOT SUPPORTED means this record gives no reason to prefer the claim. It does not mean the claim is false.
- NOT SPECIFIC means another kind of process explains the location at least as well; name the rivals the report lists
- SUPPORTED still leaves the probability low when the process is rarely studied; quote the base-rate posterior, not just the verdict
- the corpus stops in 2018, tags studies by abstract words, and shares authors' habits of interpretation, which favours claims
- claim finding is the least reliable step; `README.md` gives its measured error rate
- the suggested wording is a template for the authors to adapt, not text to paste
