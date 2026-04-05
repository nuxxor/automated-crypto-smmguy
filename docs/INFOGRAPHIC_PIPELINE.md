# Infographic Pipeline - SMM

Müşteriler için isteğe bağlı infographic üretim sistemi.
Gemini 3 Pro Image Preview (Nano Banana Pro) kullanarak profesyonel infografikler üretir.

## Ne İşe Yarıyor?

```
┌─────────────────────────────────────────────────────────────────────┐
│                           AMAÇ                                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Müşterinin seçtiği proje hakkında RAG'dan bilgi çekerek            │
│  profesyonel infografikler üretmek.                                 │
│                                                                      │
│  • Müşteri proje seçer → "eigenlayer"                               │
│  • Müşteri topic seçer → "restaking"                                │
│  • Müşteri template seçer → "horizontal_flow"                       │
│  • Müşteri style seçer → "crypto_dark"                              │
│  → Sistem RAG'dan bilgi çeker                                       │
│  → LLM içeriği yapılandırır                                         │
│  → Gemini 3 Pro görsel üretir                                       │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## Pipeline Akışı

```
┌─────────────────────────────────────────────────────────────────────┐
│                    INFOGRAPHIC PIPELINE                              │
└─────────────────────────────────────────────────────────────────────┘

Müşteri Request
     │
     │  project: "eigenlayer"
     │  topic: "restaking"
     │  template: "horizontal_flow"
     │  style: "crypto_dark"
     │
     ▼
┌─────────────────────────────────────────────────────────────────────┐
│  1. RAG RETRIEVAL                                                    │
│                                                                      │
│  RAGBridge.get_mechanism_context()                                  │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │                                                                 │ │
│  │  Query: "How does restaking work in EigenLayer?"               │ │
│  │                                                                 │ │
│  │  → Qdrant (dense) + BM25 (keyword) hybrid search               │ │
│  │  → Cohere reranking                                            │ │
│  │  → Top-10 relevant chunks                                      │ │
│  │                                                                 │ │
│  │  Output: 3000 token context about restaking mechanism          │ │
│  │                                                                 │ │
│  └────────────────────────────────────────────────────────────────┘ │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                │ RAG Context
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│  2. CONTENT BUILDER (Gemini Flash)                                   │
│                                                                      │
│  ContentBuilder.build_content()                                     │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │                                                                 │ │
│  │  Input: RAG context + template type                            │ │
│  │                                                                 │ │
│  │  Task: Extract structured content for "horizontal_flow"        │ │
│  │                                                                 │ │
│  │  Output:                                                        │ │
│  │  HorizontalFlowContent(                                        │ │
│  │    main_title="EIGENLAYER RESTAKING ARCHITECTURE",             │ │
│  │    stages=[                                                     │ │
│  │      Stage("STAKE ETH", "Deposit ETH to beacon chain"),        │ │
│  │      Stage("RESTAKE", "Opt-in to EigenLayer contracts"),       │ │
│  │      Stage("DELEGATE", "Choose operators for AVS"),            │ │
│  │      Stage("EARN", "Receive rewards from multiple AVS")        │ │
│  │    ]                                                            │ │
│  │  )                                                              │ │
│  │                                                                 │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                                                                      │
│  Cost: ~$0.0001                                                      │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                │ Structured Content
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│  3. PROMPT BUILDER                                                   │
│                                                                      │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │                                                                 │ │
│  │  [BRAND STYLE - Crypto Dark Mode]                              │ │
│  │  Style: Blueprint aesthetic, dark mode, tech-forward...        │ │
│  │  Colors: Background #0B1F3B, Accent #2D6BFF, ...               │ │
│  │  Typography: Modern sans-serif, high legibility                │ │
│  │                                                                 │ │
│  │  Create a minimal technical diagram showing...                 │ │
│  │  STAGES (left to right):                                       │ │
│  │  1. STAKE ETH - Deposit ETH to beacon chain                    │ │
│  │  2. RESTAKE - Opt-in to EigenLayer contracts                   │ │
│  │  ...                                                            │ │
│  │                                                                 │ │
│  │  IMPORTANT OUTPUT RULES:                                       │ │
│  │  1. Only render the content specified above                    │ │
│  │  2. Do NOT add watermarks, footer text, style descriptions     │ │
│  │  ...                                                            │ │
│  │                                                                 │ │
│  └────────────────────────────────────────────────────────────────┘ │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                │ Full Prompt
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│  4. IMAGE GENERATION (Gemini 3 Pro Image Preview)                    │
│                                                                      │
│  model.generate_content(                                            │
│    prompt,                                                          │
│    generation_config={                                              │
│      "response_modalities": ["TEXT", "IMAGE"],  ← ZORUNLU           │
│      "image_config": {                                              │
│        "aspect_ratio": "16:9",                                      │
│        "image_size": "2K"  ← 1K ile aynı fiyat!                    │
│      }                                                              │
│    }                                                                │
│  )                                                                  │
│                                                                      │
│  Cost: $0.134/görsel                                                │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                │ Base64 Image
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│  5. QA CHECK (Optional - Gemini Flash)                               │
│                                                                      │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │                                                                 │ │
│  │  Analyze image:                                                 │ │
│  │  - Extract ALL visible text                                    │ │
│  │  - Check spelling errors                                       │ │
│  │  - Check unwanted text (watermarks, style words)               │ │
│  │  - Rate legibility 1-10                                        │ │
│  │                                                                 │ │
│  │  If fails → Enhance prompt → Retry (max 3)                     │ │
│  │                                                                 │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                                                                      │
│  Cost: ~$0.001                                                       │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
                    ┌───────────────────┐
                    │   Infographic     │
                    │   PNG/JPEG        │
                    │   2048x1152px     │
                    └───────────────────┘
```

## Müşteri Akışı

```
┌─────────────────────────────────────────────────────────────────────┐
│                    MÜŞTERİ EXPERIENCE                                │
└─────────────────────────────────────────────────────────────────────┘

1. Proje Seçimi
   ┌──────────────────────────────────────┐
   │  Hangi proje hakkında infographic?   │
   │                                       │
   │  ○ EigenLayer                        │
   │  ○ Uniswap                           │
   │  ○ Arbitrum                          │
   │  ○ Aave                              │
   │  ○ ...                               │
   └──────────────────────────────────────┘

2. Topic Seçimi (RAG'dan suggested)
   ┌──────────────────────────────────────┐
   │  EigenLayer hakkında ne?             │
   │                                       │
   │  ○ Restaking                         │
   │  ○ AVS (Actively Validated Services) │
   │  ○ Operator Registration             │
   │  ○ Slashing Mechanism                │
   │  ○ Custom topic: _____________       │
   └──────────────────────────────────────┘

3. Template Seçimi
   ┌──────────────────────────────────────┐
   │  Nasıl bir görsel?                   │
   │                                       │
   │  ○ Horizontal Flow (Architecture)    │ ← Recommended
   │  ○ Cycle (Lifecycle)                 │
   │  ○ Comparison (vs)                   │
   │  ○ Stats (Dashboard)                 │
   │  ○ Steps (How-to Guide)              │
   │  ○ ...                               │
   └──────────────────────────────────────┘

4. Style Seçimi (İlk seçimle tutarlı kalın!)
   ┌──────────────────────────────────────┐
   │  Görsel stili?                       │
   │                                       │
   │  ○ Crypto Dark (Blueprint)           │ ← Default
   │  ○ Crypto Neon (Vibrant)             │
   │  ○ SaaS Light (Corporate)            │
   │  ○ Fintech Premium (Gold accents)    │
   │  ○ DeFi Gradient (Modern)            │
   └──────────────────────────────────────┘

5. Generate!
   → RAG retrieval
   → Content structuring
   → Image generation
   → QA validation
   → Done! ✓
```

## Kullanılabilir Templates (10 Adet)

| Template | Use Case | Aspect Ratio |
|----------|----------|--------------|
| `horizontal_flow` | Architecture, pipelines, workflows | 16:9 |
| `funnel` | Conversion funnels, filtering | 16:9 |
| `comparison` | A vs B, protocol comparisons | 16:9 |
| `cycle` | Tokenomics, lifecycle, feedback loops | 16:9 |
| `timeline` | Roadmaps, history, milestones | 16:9 |
| `pyramid` | Hierarchies, tech stacks | 16:9 |
| `hub_spoke` | Ecosystem maps, features | 16:9 |
| `steps` | How-to guides, tutorials | 16:9 |
| `stats` | Metrics dashboard, data | 16:9 |
| `pros_cons` | Trade-off analysis | 16:9 |

## Kullanılabilir Styles (6 Adet)

| Style | Description | Best For |
|-------|-------------|----------|
| `crypto_dark` | Blueprint aesthetic, dark mode | Blockchain, DeFi |
| `crypto_neon` | Vibrant neon, cyberpunk | GameFi, Meme coins |
| `saas_light` | Clean corporate, light | B2B, Enterprise |
| `fintech_premium` | Premium dark, gold accents | Trading, Finance |
| `defi_gradient` | Modern gradients | DeFi protocols |
| `web3_minimal` | Ultra-clean, docs style | Technical content |

## Fiyatlandırma

| Component | Cost |
|-----------|------|
| RAG search | ~$0 (local) |
| Content structuring (Flash) | ~$0.0001 |
| Image generation (2K) | $0.134 |
| QA check (Flash) | ~$0.001 |
| **Total per infographic** | **~$0.135** |

**Tips:**
- 1K ve 2K aynı fiyat → Her zaman 2K kullan
- Batch API ile %50 indirim (24 saat bekleme)
- 3rd party alternatifler: $0.02-0.05/görsel

## Kod Kullanımı

### Basit Kullanım

```python
from src.infographic import generate_infographic_sync

# Tek satırda infographic üret
result = generate_infographic_sync(
    project="eigenlayer",
    topic="restaking",
    template_name="horizontal_flow",
    style_name="crypto_dark",
    output_path="./output/restaking.png"
)

if result.success:
    print(f"Saved to: {result.output_path}")
    print(f"Cost: ${result.cost_estimate}")
```

### Detaylı Kullanım

```python
from src.infographic import (
    InfographicGenerator,
    GenerationConfig,
    TemplateName,
    StyleName
)

# Generator oluştur
generator = InfographicGenerator()

# Config ayarla
config = GenerationConfig(
    style_name=StyleName.CRYPTO_DARK,
    image_size="2K",
    enable_qa=True,
    max_retries=3,
    output_dir="./output"
)

# RAG'dan üret
result = await generator.generate_from_rag(
    project="uniswap",
    topic="v4 hooks",
    template_name=TemplateName.HORIZONTAL_FLOW,
    config=config
)

print(f"Success: {result.success}")
print(f"Attempts: {result.attempts}")
print(f"QA: {result.qa_result}")
```

### Manuel Content ile

```python
from src.infographic import (
    InfographicGenerator,
    HorizontalFlowContent,
    Stage
)

# İçeriği manuel hazırla
content = HorizontalFlowContent(
    topic="DeFi Lending",
    main_title="AAVE LENDING FLOW",
    stages=[
        Stage("DEPOSIT", "Supply assets to lending pool"),
        Stage("EARN", "Receive aTokens and interest"),
        Stage("BORROW", "Use collateral to borrow"),
        Stage("REPAY", "Return borrowed assets + interest")
    ]
)

# Üret
generator = InfographicGenerator()
result = await generator.generate(
    template_name="horizontal_flow",
    content=content
)
```

## Dosya Yapısı

```
src/infographic/
├── __init__.py           # Module exports
├── generator.py          # InfographicGenerator class
├── templates.py          # 10 template definitions
├── styles.py             # 6 style presets
├── content_builder.py    # RAG → structured content (LLM)
└── rag_bridge.py         # RAG integration

docs/
└── INFOGRAPHIC_PIPELINE.md   # Bu dosya
```

## Environment Variables

```bash
# Zorunlu (en az 1 tane)
GOOGLE_API_KEY=your_google_ai_api_key

# Opsiyonel - Rate limit fallback için ek key'ler
# Bir key kota limitine ulaşırsa otomatik olarak sonrakine geçer
GOOGLE_API_KEY_2=your_second_key
GOOGLE_API_KEY_3=your_third_key
GOOGLE_API_KEY_4=your_fourth_key

# Opsiyonel (RAG için)
QDRANT_URL=http://localhost:6333
```

### API Key Rotation

Sistem otomatik olarak rate limit hatalarını algılar ve sonraki key'e geçer:

```
Key 1 → Rate limit hit → Key 2 → Rate limit hit → Key 3 → ...
```

Her key free tier'da günde ~50 görsel üretebilir (RPM limitlerine bağlı).
4 key ile günde ~200 görsel üretilebilir.

## Önemli Notlar

### Consistency

Müşteri için tutarlılık önemli:
- **İlk seçilen style ile devam et** - Her post farklı style olmasın
- **Aynı template ailesi** - Architecture için hep horizontal_flow, stats için hep stats

### QA Kontrolü

Gemini bazen istenmeyen text ekleyebilir:
- "Minimalist", "Blueprint" gibi style kelimeleri
- Footer/watermark
- Spelling hataları

QA loop bunları yakalar ve prompt'u düzelterek tekrar dener.

### SynthID Watermark

Tüm Gemini görsellerinde görünmez SynthID watermark var:
- Görsel kalitesini etkilemez
- Çıplak gözle görünmez
- AI-generated içerik tespiti için
- Kaldırılamaz

## Sonraki Adımlar

1. [ ] Frontend'e template/style seçici ekle
2. [ ] Müşteri bazlı style preset kaydetme
3. [ ] Batch generation endpoint
4. [ ] A/B test varyasyonları
5. [ ] Template customization UI
