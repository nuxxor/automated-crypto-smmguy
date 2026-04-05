# automated-crypto-smmguy

Sanitized public copy of a crypto social content and reply automation system.

This repository is built around AI-assisted crypto content operations:
- draft reply generation for crypto-native accounts and narratives
- trend-to-content idea generation
- docs scraping plus RAG-backed research support
- optional infographic and vision-assisted content workflows

Local models, raw scrape outputs, review artifacts, caches, and private environment files were intentionally excluded from this public copy.

This repo contains a set of pipelines for:
- Data-grounded tweet generation (`src/generation/TweetPipeline`)
- Daily trend → content idea generation (`src/ideas/generator.py`)
- Project docs scraping + RAG indexing/search (`src/rag`)
- Optional: meme vision analysis (`src/vision`) and infographic generation (`src/infographic`)

This project **does not post to Twitter/X**. It generates draft content, context, and sources for a customer UI where users review and copy/paste.

## Setup

- Python: `>=3.11`
- Copy env template: `cp .env.example .env` and fill required keys.

Install from the repo root:
- Base: `pip install -e .`
- RAG extras (Qdrant + embeddings + scraper tooling): `pip install -e .[rag]`
- Vision extras: `pip install -e .[vision]`
- Infographic extras: `pip install -e .[infographic]`
- Dev tools: `pip install -e .[dev]`

## Included in this public copy

- core application code under `src/`
- CLI entrypoints under `cli/`
- helper scripts under `scripts/`
- example finetune/editorial datasets under `data/`
- workflow docs under `docs/`

## Not included

- local model weights and compiled caches
- raw tweet dumps and scraped document caches
- local review/eval artifacts
- private `.env` files and secrets

## CLI

Run:
- `smm --help` (after `pip install -e .`)
- `python -m cli.main generate aave --topic tvl_update --tone analytical`
- `python -m cli.main batch eigenlayer --count 5 --output tweets.json`
- `python -m cli.main generate aave --topic tvl_update --tone analytical --trace-output trace.json --review-output review.json`
- `python -m cli.main batch eigenlayer --count 5 --review-output queue.jsonl --review-markdown queue.md`

## Pre-launch workflow

1. Run the release gate:
   - `python scripts/preflight_release.py`
2. Build a manual review queue from curated contexts:
   - `python scripts/build_review_queue.py --cases data/review_queue_cases.example.json --output-jsonl data/review_queue.jsonl --output-markdown data/review_queue.md --editorial-rewrite`
3. Review the queue and mark each row as `approved`, `edited`, or `rejected`.
4. Convert reviewed rows back into finetune data:
   - `python scripts/feedback_to_finetune.py --input data/review_queue.jsonl --output-dir data/review_feedback`

Artifacts:
- Release report: `data/evals/preflight_release.json`
- Review queue example: `data/review_queue_cases.example.json`
- Feedback dataset: `data/review_feedback/`

## Daily ideas pipeline

- `python scripts/daily_content_pipeline.py --skip-llm`

## RAG quick start

See `src/rag/README.md`.
