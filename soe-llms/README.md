# soe-llms

Crate for working with large language models (LLMs) in Rust.

These opinionated implementations are intended for agent use and provide a
common interface for different providers. Currently the following models are
supported:

```rust
pub enum Model {
    Gpt6_3Astra,
    Gpt6_2Sol,
    Gpt6Luna,

    ClaudeFable5_2,
    ClaudeOpus5_6,
    ClaudeSonnet5_6,
    ClaudeHaiku5_5,

    Gemini4Carbon,
    Gemini4Neon,
    GeminiHelium,
    GeminiFlash3_5Lite,

    Grok4_7,

    MistralLarge4,
    Mistral5Flash,
    MistralSmall,
    Ministral14b,

    // At the moment tool calls are not supported
    Apertus1_5_70b,

    OpenRouter(Option<String>),
}
```
