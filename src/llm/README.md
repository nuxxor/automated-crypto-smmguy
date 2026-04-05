# Ollama Resource Manager

Local LLM kaynak yönetimi - OOM koruması ile güvenli model switching.

## Problem

```
┌─────────────────────────────────────────────────────────────┐
│                    RTX 5090 (32GB VRAM)                     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   Qwen2.5:32b-instruct    Qwen3-VL:30b-a3b                │
│   ┌─────────────────┐     ┌─────────────────┐             │
│   │                 │     │                 │             │
│   │     19 GB       │  +  │     19 GB       │  = 38 GB    │
│   │                 │     │                 │             │
│   └─────────────────┘     └─────────────────┘             │
│                                                             │
│                    💥 OOM CRASH! 💥                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Sorun:** İki büyük model (text + vision) aynı anda VRAM'e sığmıyor.

## Çözüm: Sequential Model Loading

```
┌─────────────────────────────────────────────────────────────┐
│                    RTX 5090 (32GB VRAM)                     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   T=0: Vision Request                                       │
│   ┌─────────────────┐                                      │
│   │  qwen3-vl:30b   │ ← Load VL (19GB)                     │
│   │     LOADED      │                                      │
│   └─────────────────┘                                      │
│                                                             │
│   T=1: Text Request                                         │
│   ┌─────────────────┐     ┌─────────────────┐             │
│   │  qwen3-vl:30b   │ →   │ Qwen2.5:32b     │             │
│   │    UNLOAD ❌    │     │   LOAD ✓        │             │
│   └─────────────────┘     └─────────────────┘             │
│                                                             │
│                    ✅ NO OOM!                               │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         APPLICATION LAYER                             │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│   ┌─────────────────┐         ┌─────────────────┐                   │
│   │  TweetPipeline  │         │  ContentIdeas   │                   │
│   │  (Text Gen)     │         │  (Analysis)     │                   │
│   └────────┬────────┘         └────────┬────────┘                   │
│            │                           │                             │
│            ▼                           ▼                             │
│   ┌─────────────────┐         ┌─────────────────┐                   │
│   │  Text Generator │         │ VisionAnalyzer  │                   │
│   │  Qwen2.5:32b    │         │ qwen3-vl:30b    │                   │
│   └────────┬────────┘         └────────┬────────┘                   │
│            │                           │                             │
│            └───────────┬───────────────┘                             │
│                        ▼                                             │
├──────────────────────────────────────────────────────────────────────┤
│                      RESOURCE MANAGER                                 │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│                  ┌─────────────────────┐                             │
│                  │   OllamaManager     │                             │
│                  │   (Singleton)       │                             │
│                  ├─────────────────────┤                             │
│                  │ • File Lock         │◄── Cross-process safe       │
│                  │ • Model Registry    │◄── Track large models       │
│                  │ • Auto Unload       │◄── Free VRAM before load    │
│                  │ • Retry Logic       │◄── Handle OOM gracefully    │
│                  └──────────┬──────────┘                             │
│                             │                                        │
├──────────────────────────────────────────────────────────────────────┤
│                       OLLAMA SERVER                                   │
├──────────────────────────────────────────────────────────────────────┤
│                             │                                        │
│                             ▼                                        │
│                  ┌─────────────────────┐                             │
│                  │   Ollama API        │                             │
│                  │   localhost:11434   │                             │
│                  ├─────────────────────┤                             │
│                  │ POST /api/generate  │                             │
│                  │ POST /api/chat      │                             │
│                  │ GET  /api/ps        │◄── List loaded models       │
│                  │ POST keep_alive=0   │◄── Unload model             │
│                  └──────────┬──────────┘                             │
│                             │                                        │
├──────────────────────────────────────────────────────────────────────┤
│                         GPU LAYER                                     │
├──────────────────────────────────────────────────────────────────────┤
│                             │                                        │
│                             ▼                                        │
│                  ┌─────────────────────┐                             │
│                  │   RTX 5090          │                             │
│                  │   32GB VRAM         │                             │
│                  │                     │                             │
│                  │  ┌───────────────┐  │                             │
│                  │  │ Active Model  │  │                             │
│                  │  │   ~19 GB      │  │                             │
│                  │  └───────────────┘  │                             │
│                  │                     │                             │
│                  │  [13GB Free]        │                             │
│                  └─────────────────────┘                             │
│                                                                       │
└──────────────────────────────────────────────────────────────────────┘
```

## Request Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                    MODEL SWITCHING FLOW                              │
└─────────────────────────────────────────────────────────────────────┘

Process A: Vision Request          Process B: Text Request
         │                                  │
         ▼                                  │
┌─────────────────┐                         │
│ 1. Acquire Lock │◄── File lock (/tmp/ollama_model.lock)
└────────┬────────┘                         │
         │                                  │
         ▼                                  ▼
┌─────────────────┐                ┌─────────────────┐
│ 2. Check Loaded │                │ 1. Try Lock     │
│    Models       │                │    BLOCKED ⏳   │
└────────┬────────┘                └─────────────────┘
         │                                  │
         ▼                                  │ (waiting...)
┌─────────────────┐                         │
│ 3. Unload Large │                         │
│    Models       │                         │
│    (if any)     │                         │
└────────┬────────┘                         │
         │                                  │
         ▼                                  │
┌─────────────────┐                         │
│ 4. Run Vision   │                         │
│    Inference    │                         │
└────────┬────────┘                         │
         │                                  │
         ▼                                  │
┌─────────────────┐                         │
│ 5. Release Lock │                         │
└────────┬────────┘                         │
         │                                  │
         X (done)                           ▼
                                   ┌─────────────────┐
                                   │ 2. Lock Acquired│
                                   └────────┬────────┘
                                            │
                                            ▼
                                   ┌─────────────────┐
                                   │ 3. Unload VL    │
                                   │    Model        │
                                   └────────┬────────┘
                                            │
                                            ▼
                                   ┌─────────────────┐
                                   │ 4. Run Text     │
                                   │    Inference    │
                                   └────────┬────────┘
                                            │
                                            ▼
                                   ┌─────────────────┐
                                   │ 5. Release Lock │
                                   └─────────────────┘
```

## OOM Retry Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                      OOM RETRY MECHANISM                             │
└─────────────────────────────────────────────────────────────────────┘

                    ┌─────────────────┐
                    │  Start Request  │
                    └────────┬────────┘
                             │
                             ▼
              ┌──────────────────────────┐
              │   Attempt 1              │
              │   Run Inference          │
              └──────────────┬───────────┘
                             │
                    ┌────────┴────────┐
                    │                 │
                    ▼                 ▼
              ┌──────────┐      ┌──────────┐
              │ Success  │      │   OOM    │
              │    ✓     │      │  Error   │
              └────┬─────┘      └────┬─────┘
                   │                 │
                   ▼                 ▼
              ┌──────────┐      ┌──────────────────┐
              │  Return  │      │ Unload ALL       │
              │  Result  │      │ Models           │
              └──────────┘      └────────┬─────────┘
                                         │
                                         ▼
                                ┌──────────────────┐
                                │ Wait 3s          │
                                │ (exponential)    │
                                └────────┬─────────┘
                                         │
                                         ▼
                                ┌──────────────────┐
                                │ Attempt 2        │
                                │ (wait 6s if OOM) │
                                └────────┬─────────┘
                                         │
                                         ▼
                                ┌──────────────────┐
                                │ Attempt 3        │
                                │ (wait 12s if OOM)│
                                └────────┬─────────┘
                                         │
                                ┌────────┴────────┐
                                │                 │
                                ▼                 ▼
                          ┌──────────┐      ┌──────────┐
                          │ Success  │      │  Fail    │
                          │    ✓     │      │  Raise   │
                          └──────────┘      │ OOMError │
                                            └──────────┘
```

## Usage

### 1. VisionAnalyzer (Otomatik Koruma)

```python
from src.vision import VisionAnalyzer

# OllamaManager otomatik kullanılır
analyzer = VisionAnalyzer()
result = analyzer.analyze_meme("/path/to/meme.jpg")

print(result.description)
print(result.meme_context)
print(result.sentiment)
```

### 2. Context Manager

```python
from src.llm.ollama_manager import OllamaManager
import ollama

# Manuel kontrol
with OllamaManager.acquire("Qwen2.5:32b-instruct"):
    response = ollama.chat(
        model="Qwen2.5:32b-instruct",
        messages=[{"role": "user", "content": "Hello!"}]
    )
```

### 3. Decorator

```python
from src.llm.ollama_manager import ollama_exclusive
import ollama

@ollama_exclusive("Qwen2.5:32b-instruct")
def generate_tweet(prompt: str) -> str:
    response = ollama.generate(
        model="Qwen2.5:32b-instruct",
        prompt=prompt
    )
    return response["response"]

# Her çağrıda otomatik lock + unload + retry
tweet = generate_tweet("Write a crypto tweet about DeFi")
```

### 4. Retry Config

```python
from src.llm.ollama_manager import OllamaManager, RetryConfig

config = RetryConfig(
    max_retries=5,      # 5 deneme
    base_delay=2.0,     # İlk bekleme 2s
    max_delay=60.0,     # Max bekleme 60s
    exponential_base=2  # 2s → 4s → 8s → 16s → 32s
)

with OllamaManager.acquire("qwen3-vl:30b-a3b", retry_config=config):
    # ...
```

## Model Registry

```python
# Büyük modeller (exclusive access gerektirir)
LARGE_MODELS = {
    "Qwen2.5:32b-instruct": 19_000,  # ~19GB
    "Qwen2.5:32b": 19_000,
    "qwen3-vl:30b-a3b": 19_000,
    "llama3:70b": 40_000,
}

# Küçük modeller (birlikte çalışabilir)
SMALL_MODELS = {
    "Qwen2.5:7b-instruct": 4_700,
    "qwen3-vl:8b": 5_000,
    "qwen3-vl:2b": 1_500,
}
```

## API Reference

### OllamaManager

| Method | Description |
|--------|-------------|
| `acquire(model, timeout)` | Context manager - lock al, model hazırla |
| `run_with_retry(func, model, config)` | OOM retry ile fonksiyon çalıştır |
| `get_loaded_models()` | Yüklü modelleri listele |
| `unload_model(name)` | Modeli VRAM'den kaldır |
| `unload_all_models()` | Tüm modelleri kaldır |
| `ensure_model_ready(name)` | Diğerlerini kaldır, modeli hazırla |

### RetryConfig

| Field | Default | Description |
|-------|---------|-------------|
| `max_retries` | 3 | Maximum retry sayısı |
| `base_delay` | 2.0 | İlk bekleme süresi (saniye) |
| `max_delay` | 30.0 | Maximum bekleme süresi |
| `exponential_base` | 2.0 | Exponential backoff çarpanı |

## File Structure

```
src/llm/
├── __init__.py
├── ollama_manager.py    # Resource manager
└── README.md            # Bu dosya

src/vision/
├── __init__.py
├── analyzer.py          # VisionAnalyzer (OllamaManager entegreli)
└── README.md
```

## Troubleshooting

### Lock Stuck

```bash
# Lock dosyasını sil
rm /tmp/ollama_model.lock
```

### Model Unload Çalışmıyor

```bash
# Ollama'yı yeniden başlat
sudo systemctl restart ollama
# veya
pkill ollama && ollama serve
```

### OOM Hala Oluyor

1. `nvidia-smi` ile VRAM kullanımını kontrol et
2. Başka process GPU kullanıyor olabilir
3. `RetryConfig.max_retries` artır
4. Daha küçük model dene (qwen3-vl:8b)
