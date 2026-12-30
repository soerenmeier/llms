# LLMS

Crates for working with large language models (LLMs) in Rust.

These are opiniated implementations and are intended for agent use.

## soe-llms

Provides a common interface for working with different providers.
Currently the following models are supported:

```rust
#[derive(Debug, Clone)]
#[non_exhaustive]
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
