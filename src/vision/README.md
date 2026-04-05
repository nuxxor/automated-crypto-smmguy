# Vision Module - Crypto Meme Analysis

Qwen3-VL ile görsel analizi - Twitter meme'lerinden content fikri çıkarma.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                      VISION ANALYSIS PIPELINE                        │
└─────────────────────────────────────────────────────────────────────┘

┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Twitter    │     │   Local      │     │    URL       │
│   Media      │     │   Files      │     │   Input      │
└──────┬───────┘     └──────┬───────┘     └──────┬───────┘
       │                    │                    │
       └────────────────────┼────────────────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │   VisionAnalyzer    │
                 ├─────────────────────┤
                 │ • Image encoding    │
                 │ • URL download      │
                 │ • Prompt building   │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │   OllamaManager     │
                 ├─────────────────────┤
                 │ • Lock acquisition  │
                 │ • Model unloading   │
                 │ • OOM retry         │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │   qwen3-vl:30b-a3b  │
                 ├─────────────────────┤
                 │ • Image understanding│
                 │ • OCR               │
                 │ • Meme detection    │
                 │ • Sentiment analysis│
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │   VisionResult      │
                 ├─────────────────────┤
                 │ • description       │
                 │ • text_in_image     │
                 │ • meme_context      │
                 │ • sentiment         │
                 │ • crypto_relevance  │
                 └─────────────────────┘
```

## Meme Analysis Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                    MEME → CONTENT IDEA PIPELINE                      │
└─────────────────────────────────────────────────────────────────────┘

     Twitter API                         VisionAnalyzer
          │                                    │
          ▼                                    │
┌─────────────────┐                            │
│ Fetch Tweets    │                            │
│ with Media      │                            │
└────────┬────────┘                            │
         │                                     │
         ▼                                     │
┌─────────────────┐                            │
│ Extract Media   │                            │
│ URLs            │                            │
│ (extendedEntities)                           │
└────────┬────────┘                            │
         │                                     │
         │    ┌────────────────────────────────┘
         │    │
         ▼    ▼
┌─────────────────────────────────────┐
│         analyze_meme()              │
├─────────────────────────────────────┤
│                                     │
│  Input: https://pbs.twimg.com/...   │
│                                     │
│  ┌─────────────────────────────┐    │
│  │ 1. Download image           │    │
│  │ 2. Base64 encode            │    │
│  │ 3. Build analysis prompt    │    │
│  │ 4. Acquire OllamaManager    │    │
│  │ 5. Run qwen3-vl inference   │    │
│  │ 6. Parse structured output  │    │
│  └─────────────────────────────┘    │
│                                     │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│           VisionResult              │
├─────────────────────────────────────┤
│                                     │
│  description:                       │
│    "3x3 grid of Solana icons        │
│     with neon retro background"     │
│                                     │
│  text_in_image:                     │
│    "GRIND"                          │
│                                     │
│  meme_context:                      │
│    "Crypto grind culture,           │
│     hustle mentality meme"          │
│                                     │
│  sentiment:                         │
│    "funny"                          │
│                                     │
│  crypto_relevance:                  │
│    "Community engagement,           │
│     trading culture reference"      │
│                                     │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│        Content Generation           │
├─────────────────────────────────────┤
│                                     │
│  Tweet Ideas:                       │
│  • "The grind never stops 💪"       │
│  • Reference the meme style         │
│  • Match the sentiment              │
│                                     │
└─────────────────────────────────────┘
```

## Quick Start

```python
from src.vision import VisionAnalyzer, analyze_meme

analyzer = VisionAnalyzer()

# 1. Local file analysis
result = analyzer.analyze_meme("/path/to/meme.jpg")
print(result.description)
print(result.meme_context)

# 2. Twitter media URL
result = analyzer.analyze_meme("https://pbs.twimg.com/media/xxx.jpg")

# 3. Custom prompt
text = analyzer.analyze(image, "What crypto project is this about?")

# 4. OCR only
text = analyzer.extract_text(image)

# 5. Style analysis
style = analyzer.describe_style(image)
```

## VisionResult Structure

```python
@dataclass
class VisionResult:
    description: str          # Görsel açıklaması
    meme_context: str         # Meme ise açıklaması
    text_in_image: str        # OCR sonucu
    sentiment: str            # positive/negative/funny/educational
    crypto_relevance: str     # Crypto bağlamı
    raw_response: str         # Ham model çıktısı
```

## Twitter Integration

```python
import json
from src.vision import VisionAnalyzer

# Load tweets with media
with open("data/raw_tweets/solana.json") as f:
    tweets = json.load(f)

analyzer = VisionAnalyzer()

for tweet in tweets:
    media = tweet.get("extendedEntities", {}).get("media", [])
    if media:
        url = media[0].get("media_url_https")
        if url:
            result = analyzer.analyze_meme(url)

            print(f"Tweet: {tweet['text'][:50]}...")
            print(f"Image: {result.description[:100]}...")
            print(f"Meme?: {result.meme_context}")
            print(f"Vibe: {result.sentiment}")
            print()
```

## Analysis Types

### 1. Meme Analysis (`analyze_meme`)

```
Input:  Görsel (file veya URL)
Output: Structured VisionResult

Prompt:
- Description (ne var?)
- Text/OCR (yazı var mı?)
- Meme Context (şaka ne?)
- Sentiment (mood)
- Crypto Relevance (bağlam)
```

### 2. OCR (`extract_text`)

```
Input:  Görsel
Output: Tüm text (title, label, watermark, etc.)

Use case:
- Chart'lardan veri çekme
- Infografik analizi
- Watermark tespiti
```

### 3. Style Analysis (`describe_style`)

```
Input:  Görsel
Output: Style description

Analiz:
- Color palette
- Art style (cartoon, minimalist, etc.)
- Composition
- Mood
- Crypto social media uygunluğu
```

### 4. Custom Prompt (`analyze`)

```python
# Herhangi bir soru sor
result = analyzer.analyze(
    image="/path/to/chart.png",
    prompt="What is the price trend shown in this chart?",
    think=True  # Enable reasoning
)
```

## Model Specs

```
┌─────────────────────────────────────────────────────────────┐
│                    qwen3-vl:30b-a3b                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Type:        Vision-Language Model (VLM)                   │
│  Size:        30B parameters (MoE, ~2.4B active)            │
│  VRAM:        ~19GB                                         │
│  Context:     256K tokens (expandable to 1M)                │
│                                                             │
│  Capabilities:                                              │
│  ├── Image understanding                                    │
│  ├── OCR (text extraction)                                  │
│  ├── Chart/graph analysis                                   │
│  ├── Meme detection & explanation                           │
│  ├── Multi-image comparison                                 │
│  ├── Video understanding (frames)                           │
│  └── GUI element recognition                                │
│                                                             │
│  Strengths:                                                 │
│  ├── Excellent OCR accuracy                                 │
│  ├── Good meme/humor understanding                          │
│  ├── Fast inference (~5-10s per image)                      │
│  └── Multilingual (Turkish support)                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## OOM Protection

VisionAnalyzer otomatik olarak OllamaManager kullanır:

```
┌─────────────────────────────────────────────────────────────┐
│                    OOM PROTECTION FLOW                       │
└─────────────────────────────────────────────────────────────┘

analyze_meme() called
        │
        ▼
┌───────────────────┐
│ Encode image      │ ◄── Lock almadan önce (hızlı)
│ (base64)          │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│ OllamaManager     │
│ .run_with_retry() │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│ Acquire file lock │ ◄── /tmp/ollama_model.lock
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│ Check loaded      │
│ models            │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│ Unload large      │ ◄── Qwen2.5:32b varsa kaldır
│ models if needed  │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│ Run qwen3-vl      │
│ inference         │
└─────────┬─────────┘
          │
     ┌────┴────┐
     │         │
     ▼         ▼
 Success     OOM?
     │         │
     │         ▼
     │    ┌──────────┐
     │    │ Unload   │
     │    │ ALL      │
     │    │ Wait 3s  │
     │    │ Retry    │
     │    └────┬─────┘
     │         │
     │    (max 3 retry)
     │         │
     └────┬────┘
          │
          ▼
┌───────────────────┐
│ Release lock      │
└───────────────────┘
```

## File Structure

```
src/vision/
├── __init__.py          # Exports
├── analyzer.py          # VisionAnalyzer class
└── README.md            # Bu dosya
```

## Dependencies

```bash
# Required
pip install ollama httpx

# Model
ollama pull qwen3-vl:30b-a3b
```

## Examples

### Batch Analysis

```python
from src.vision import VisionAnalyzer
from pathlib import Path

analyzer = VisionAnalyzer()
results = []

for img in Path("data/memes").glob("*.jpg"):
    result = analyzer.analyze_meme(img)
    results.append({
        "file": img.name,
        "description": result.description,
        "is_meme": result.meme_context != "Not a meme",
        "sentiment": result.sentiment,
    })
```

### Content Idea Generation

```python
from src.vision import VisionAnalyzer

analyzer = VisionAnalyzer()

# Analyze competitor meme
result = analyzer.analyze_meme("https://pbs.twimg.com/media/xxx.jpg")

# Generate content idea based on analysis
idea_prompt = f"""
Based on this meme analysis:
- Style: {result.description}
- Context: {result.meme_context}
- Sentiment: {result.sentiment}

Suggest 3 tweet ideas that match this vibe for our crypto project.
"""

# Use text model for ideation
# (OllamaManager will swap models automatically)
```
