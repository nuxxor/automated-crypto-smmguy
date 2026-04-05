# Local LLM Pipeline - SMM

Crypto content üretimi için local vision + text model pipeline'ı.

## Ne İşe Yarıyor?

```
┌─────────────────────────────────────────────────────────────────────┐
│                         AMAÇ                                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Competitor'ların Twitter'da paylaştığı görselleri (meme, chart,    │
│  infografik) analiz edip, bunlardan content fikirleri çıkarmak.     │
│                                                                      │
│  Örnek:                                                              │
│  • Solana gradient kedi meme'i → "Hodl vibes" tweet fikri           │
│  • Uniswap $1T volume chart → Milestone kutlama tweet'i             │
│  • Arbitrum subway animasyonu → Community engagement fikri          │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## Pipeline Akışı

```
┌─────────────────────────────────────────────────────────────────────┐
│                    COMPLETE PIPELINE FLOW                            │
└─────────────────────────────────────────────────────────────────────┘

                         twitterapi.io
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│  1. TWEET COLLECTION                                          │
│                                                               │
│  Competitor hesaplarından tweet çekme:                        │
│  • aave, arbitrum, solana, uniswap, zksync...                │
│  • Her hesaptan ~400 tweet                                    │
│  • Media URL'leri: extendedEntities.media[].media_url_https  │
│                                                               │
│  Kayıt: data/raw_tweets/{account}.json                       │
└──────────────────────────────────────────────────────────────┘
                              │
                              │ media_url_https
                              ▼
┌──────────────────────────────────────────────────────────────┐
│  2. IMAGE ANALYSIS (Qwen3-VL)                                 │
│                                                               │
│  VisionAnalyzer görsel analizi:                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │                                                        │  │
│  │  Input: https://pbs.twimg.com/media/xxx.jpg           │  │
│  │                                                        │  │
│  │  Qwen3-VL:30b analiz eder:                            │  │
│  │  • Ne var? (kedi, chart, logo, karakter)              │  │
│  │  • Text var mı? (OCR)                                 │  │
│  │  • Meme mi? (şaka ne?)                                │  │
│  │  • Sentiment? (funny, educational, hype)              │  │
│  │  • Crypto context? (hodl, grind, milestone)           │  │
│  │                                                        │  │
│  │  Output: VisionResult                                 │  │
│  │  {                                                    │  │
│  │    description: "3 gradient cats napping",            │  │
│  │    meme_context: "Hodl/休息 during volatility",       │  │
│  │    sentiment: "funny",                                │  │
│  │    text_in_image: "GRIND",                           │  │
│  │    crypto_relevance: "Community engagement"           │  │
│  │  }                                                    │  │
│  │                                                        │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
                              │
                              │ VisionResult
                              ▼
┌──────────────────────────────────────────────────────────────┐
│  3. CONTENT GENERATION (Qwen2.5:32b)                          │
│                                                               │
│  Vision analizinden tweet fikirleri:                         │
│                                                               │
│  Input:                                                       │
│  • Meme context: "Hodl during volatility"                    │
│  • Sentiment: "funny"                                        │
│  • Style: "gradient neon cats"                               │
│                                                               │
│  Output:                                                      │
│  • "The grind never stops. Neither do we. 🐱"                │
│  • "Market dipping? Time for a cat nap. Wake me at ATH."    │
│  • "Vibing through volatility like..."                       │
│                                                               │
└──────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────┐
│  4. TWEET OUTPUT                                              │
│                                                               │
│  Final tweet ready for posting                               │
│                                                               │
└──────────────────────────────────────────────────────────────┘
```

## Model Kullanımı

```
┌─────────────────────────────────────────────────────────────────────┐
│                         MODEL ROLES                                  │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────┐    ┌─────────────────────────────────┐
│        Qwen3-VL:30b             │    │       Qwen2.5:32b               │
│        (Vision Model)           │    │       (Text Model)              │
├─────────────────────────────────┤    ├─────────────────────────────────┤
│                                 │    │                                 │
│  Görev:                         │    │  Görev:                         │
│  • Görsel anlama                │    │  • Tweet yazma                  │
│  • Meme tespiti                 │    │  • Content generation           │
│  • OCR (text extraction)        │    │  • Prompt completion            │
│  • Chart/infografik analizi     │    │  • Idea elaboration             │
│  • Style/mood tespiti           │    │                                 │
│                                 │    │                                 │
│  VRAM: ~19GB                    │    │  VRAM: ~19GB                    │
│                                 │    │                                 │
│  Çağrı:                         │    │  Çağrı:                         │
│  VisionAnalyzer.analyze()       │    │  ollama.chat() with manager     │
│                                 │    │                                 │
└─────────────────────────────────┘    └─────────────────────────────────┘
                │                                    │
                │                                    │
                └──────────────┬─────────────────────┘
                               │
                               ▼
                ┌─────────────────────────────────┐
                │        OllamaManager            │
                ├─────────────────────────────────┤
                │                                 │
                │  Problem:                       │
                │  19GB + 19GB = 38GB             │
                │  GPU = 32GB                     │
                │  💥 OOM!                        │
                │                                 │
                │  Çözüm:                         │
                │  • File lock (tek model)        │
                │  • Auto unload (swap)           │
                │  • Retry on OOM                 │
                │                                 │
                │  Sonuç:                         │
                │  Sırayla çalışır, OOM yok ✓    │
                │                                 │
                └─────────────────────────────────┘
```

## Veri Kaynağı: twitterapi.io

```
┌─────────────────────────────────────────────────────────────────────┐
│                      twitterapi.io ENTEGRASYONU                      │
└─────────────────────────────────────────────────────────────────────┘

Kaynak: https://twitterapi.io (3rd party Twitter data API)
Config: .env → TWITTER_API_KEY, TWITTER_API_BASE_URL

┌─────────────────────────────────────────────────────────────────────┐
│                                                                      │
│  Endpoint: GET /twitter/user/last_tweets                            │
│                                                                      │
│  Response içinde:                                                    │
│  {                                                                   │
│    "text": "Tweet content...",                                      │
│    "extendedEntities": {                                            │
│      "media": [                                                     │
│        {                                                            │
│          "type": "photo",                                           │
│          "media_url_https": "https://pbs.twimg.com/media/xxx.jpg"  │
│        }                                                            │
│      ]                                                              │
│    }                                                                │
│  }                                                                   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘

Tracked Accounts (data/raw_tweets/):
├── aave.json           (~400 tweets)
├── arbitrum.json       (~400 tweets)
├── binance.json        (~400 tweets)
├── circle.json         (~400 tweets)
├── coinbase.json       (~400 tweets)
├── Dune.json           (~400 tweets)
├── ethena_labs.json    (~400 tweets)
├── graphprotocol.json  (~400 tweets)
├── HyperliquidX.json   (~400 tweets)
├── krakenfx.json       (~400 tweets)
├── Optimism.json       (~400 tweets)
├── solana.json         (~400 tweets)
├── Uniswap.json        (~400 tweets)
└── zksync.json         (~400 tweets)

Toplam: ~5,600 tweet, ~2,200 görsel
```

## Kullanım Örnekleri

### 1. Tek Görsel Analizi

```python
from src.vision import VisionAnalyzer

analyzer = VisionAnalyzer()

# Twitter'dan görsel analizi
result = analyzer.analyze_meme("https://pbs.twimg.com/media/xxx.jpg")

print(f"Ne var: {result.description}")
print(f"Meme mi: {result.meme_context}")
print(f"Mood: {result.sentiment}")
print(f"Text: {result.text_in_image}")
```

### 2. Tweet'lerden Görsel Çıkarma

```python
import json
from src.vision import VisionAnalyzer

# Competitor tweet'leri yükle
with open("data/raw_tweets/solana.json") as f:
    tweets = json.load(f)

analyzer = VisionAnalyzer()

# Görselli tweet'leri bul ve analiz et
for tweet in tweets:
    media = tweet.get("extendedEntities", {}).get("media", [])
    if media:
        url = media[0]["media_url_https"]
        result = analyzer.analyze_meme(url)

        print(f"Tweet: {tweet['text'][:50]}...")
        print(f"Görsel: {result.description[:100]}")
        print(f"Fikir: {result.meme_context}")
        print()
```

### 3. Content Fikri Üretme

```python
from src.vision import VisionAnalyzer
from src.llm import OllamaManager
import ollama

analyzer = VisionAnalyzer()

# 1. Görsel analizi (Qwen3-VL)
result = analyzer.analyze_meme("path/to/meme.jpg")

# 2. Tweet fikri üret (Qwen2.5:32b)
# OllamaManager otomatik model swap yapar
with OllamaManager.acquire("Qwen2.5:32b-instruct"):
    prompt = f"""
    Bu meme analizine göre tweet yaz:
    - Görsel: {result.description}
    - Context: {result.meme_context}
    - Mood: {result.sentiment}

    Kısa, viral, crypto Twitter'a uygun bir tweet yaz.
    """

    response = ollama.chat(
        model="Qwen2.5:32b-instruct",
        messages=[{"role": "user", "content": prompt}]
    )

    print(response["message"]["content"])
```

## Dosya Yapısı

```
src/
├── llm/
│   ├── __init__.py
│   ├── ollama_manager.py     # OOM protection, model switching
│   └── README.md             # Teknik detaylar
│
├── vision/
│   ├── __init__.py
│   ├── analyzer.py           # VisionAnalyzer, VisionResult
│   └── README.md             # Kullanım detayları
│
├── api/
│   └── twitter_client.py     # twitterapi.io client
│
├── trending/
│   └── collector.py          # Viral tweet collection
│
└── ideas/
    └── generator.py          # Content idea generation

data/
├── raw_tweets/               # twitterapi.io'dan çekilen tweet'ler
│   ├── aave.json
│   ├── solana.json
│   └── ...
│
└── images/                   # İndirilen görseller (optional)
```

## Özet

| Bileşen | Teknoloji | Görev |
|---------|-----------|-------|
| Tweet Data | twitterapi.io | Competitor tweet + media çekme |
| Vision | Qwen3-VL:30b | Görsel analiz, meme tespiti, OCR |
| Text Gen | Qwen2.5:32b | Tweet yazma, content üretme |
| OOM Protection | OllamaManager | Model switching, VRAM yönetimi |

```
twitterapi.io → VisionAnalyzer (Qwen3-VL) → Content Gen (Qwen2.5) → Tweet
     ↓                  ↓                          ↓
  Raw tweets      VisionResult              Final content
  + media URLs    (meme analysis)           (tweet ideas)
```
