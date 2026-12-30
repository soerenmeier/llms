pub mod error;

pub use error::LlmsError;

use serde_json::Value;

use crate::{anthropic, google, mistral, openai, openrouter, publicai, xai};

#[derive(Debug, Clone)]
pub struct Request {
	pub input: Vec<Input>,
	pub instructions: String,
	pub model: Model,
	pub user_id: String,
	pub tools: Vec<Tool>,
	pub reasoning_effort: Option<ReasoningEffort>,
}

/// Reasoning effort level.
///
/// Mapping:
/// - OpenAI: `reasoning.effort`
/// - Anthropic: `output_config.effort` via adaptive thinking.
/// - Google: `thinkingConfig.thinkingLevel`
/// - OpenRouter: `reasoning.effort` (normalized across models; models
///   that don't reason ignore it)
/// - xAI / Mistral / PublicAi: ignored
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
	Low,
	Medium,
	High,
}

#[derive(Debug, Clone)]
pub enum Input {
	Text {
		role: Role,
		content: String,
	},
	/// A message with ordered text and image parts. Images are supported in
	/// user messages; text-only messages can continue using [`Input::Text`].
	Message {
		role: Role,
		parts: Vec<ContentPart>,
	},
	ToolCall {
		id: String,
		name: String,
		input: Value,
		/// Opaque, provider-specific context that must be passed back with this
		/// tool call until the corresponding [`Input::ToolCallOutput`] has been
		/// added to the conversation history. After that point it can safely be
		/// discarded — the provider only validates it within the current turn.
		context: Option<String>,
	},
	ToolCallOutput {
		id: String,
		output: String,
	},
}

/// Parts of a multimodal input message.
#[derive(Debug, Clone)]
pub enum ContentPart {
	Text {
		text: String,
	},
	/// Raw image bytes. `media_type` is the image's MIME type, e.g. `image/jpeg`.
	Image {
		media_type: String,
		data: Vec<u8>,
	},
}

impl From<Output> for Input {
	fn from(output: Output) -> Self {
		match output {
			Output::Text { content } => Input::Text {
				role: Role::Assistant,
				content,
			},
			Output::ToolCall {
				id,
				name,
				input,
				context,
			} => Input::ToolCall {
				id,
				name,
				input,
				context,
			},
		}
	}
}

#[derive(Debug, Clone, Copy)]
pub enum Role {
	User,
	Assistant,
}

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

impl Model {
	pub const ALL: &'static [Model] = &[
		Model::Gpt6_3Astra,
		Model::Gpt6_2Sol,
		Model::Gpt6Luna,
		Model::ClaudeFable5_2,
		Model::ClaudeOpus5_6,
		Model::ClaudeSonnet5_6,
		Model::ClaudeHaiku5_5,
		Model::Gemini4Carbon,
		Model::Gemini4Neon,
		Model::GeminiHelium,
		Model::GeminiFlash3_5Lite,
		Model::Grok4_7,
		Model::MistralLarge4,
		Model::Mistral5Flash,
		Model::MistralSmall,
		Model::Ministral14b,
		Model::Apertus1_5_70b,
		Model::OpenRouter(None),
	];

	/// Built-in models that can accept images. OpenRouter's auto route selects
	/// a vision-capable model for image requests; custom routes depend on the
	/// selected model.
	pub const ALL_IMAGES: &'static [Model] = &[
		Model::Gpt6_3Astra,
		Model::Gpt6_2Sol,
		Model::Gpt6Luna,
		Model::ClaudeFable5_2,
		Model::ClaudeOpus5_6,
		Model::ClaudeSonnet5_6,
		Model::ClaudeHaiku5_5,
		Model::Gemini4Carbon,
		Model::Gemini4Neon,
		Model::GeminiHelium,
		Model::GeminiFlash3_5Lite,
		Model::Grok4_7,
		Model::MistralLarge4,
		Model::Mistral5Flash,
		Model::MistralSmall,
		Model::Ministral14b,
		Model::OpenRouter(None),
	];

	/// The model's total context window in tokens (input + output combined).
	///
	/// Values are taken from each provider's public documentation. Providers
	/// occasionally bump these without changing the model name, so treat them
	/// as conservative defaults — if you need a stricter or more accurate
	/// budget, pass your own number directly to [`Usage::remaining_tokens`] /
	/// [`Usage::fraction_used`].
	pub fn context_window(&self) -> u32 {
		match self {
			Model::Gpt6_3Astra | Model::Gpt6_2Sol | Model::Gpt6Luna => {
				1_050_000
			}

			Model::ClaudeFable5_2
			| Model::ClaudeOpus5_6
			| Model::ClaudeSonnet5_6
			| Model::ClaudeHaiku5_5 => 1_000_000,

			Model::Gemini4Carbon
			| Model::Gemini4Neon
			| Model::GeminiHelium
			| Model::GeminiFlash3_5Lite => 1_048_576,

			Model::Grok4_7 => 500_000,

			Model::MistralLarge4 | Model::Mistral5Flash => 1_048_576,

			Model::MistralSmall | Model::Ministral14b => 256_000,

			Model::Apertus1_5_70b => 262_144,

			// The real context window depends on whichever model OpenRouter
			// routes to; this is only a conservative default.
			Model::OpenRouter(_) => 128_000,
		}
	}
}

#[derive(Debug, Clone)]
pub struct Tool {
	pub name: String,
	pub description: String,
	/// JSON Schema object for the tool's input parameters, e.g.:
	/// ```json
	/// {
	///   "type": "object",
	///   "properties": {
	///     "location": { "type": "string", "description": "City name" }
	///   },
	///   "required": ["location"]
	/// }
	/// ```
	// None = { "type": "object", "properties": {} }
	pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct LlmsConfig {
	pub openai_api_key: Option<String>,
	pub anthropic_api_key: Option<String>,
	pub google_api_key: Option<String>,
	pub xai_api_key: Option<String>,
	pub mistral_api_key: Option<String>,
	pub publicai_api_key: Option<String>,
	pub openrouter_api_key: Option<String>,
}

impl LlmsConfig {
	pub fn new() -> Self {
		Self::default()
	}

	pub fn openai(mut self, api_key: impl Into<Option<String>>) -> Self {
		self.openai_api_key = api_key.into();
		self
	}

	pub fn anthropic(mut self, api_key: impl Into<Option<String>>) -> Self {
		self.anthropic_api_key = api_key.into();
		self
	}

	pub fn google(mut self, api_key: impl Into<Option<String>>) -> Self {
		self.google_api_key = api_key.into();
		self
	}

	pub fn xai(mut self, api_key: impl Into<Option<String>>) -> Self {
		self.xai_api_key = api_key.into();
		self
	}

	pub fn mistral(mut self, api_key: impl Into<Option<String>>) -> Self {
		self.mistral_api_key = api_key.into();
		self
	}

	pub fn publicai(mut self, api_key: impl Into<Option<String>>) -> Self {
		self.publicai_api_key = api_key.into();
		self
	}

	pub fn openrouter(mut self, api_key: impl Into<Option<String>>) -> Self {
		self.openrouter_api_key = api_key.into();
		self
	}
}

#[derive(Debug, Clone)]
struct LlmProviders {
	open_ai: Option<openai::OpenAi>,
	anthropic: Option<anthropic::Anthropic>,
	google: Option<google::Google>,
	xai: Option<xai::XAi>,
	mistral: Option<mistral::Mistral>,
	publicai: Option<publicai::PublicAi>,
	openrouter: Option<openrouter::OpenRouter>,
}

#[derive(Debug, Clone)]
pub struct Llms {
	inner: LlmProviders,
}

impl Llms {
	pub fn new(config: LlmsConfig) -> Self {
		Self {
			inner: LlmProviders {
				open_ai: config.openai_api_key.map(openai::OpenAi::new),
				anthropic: config
					.anthropic_api_key
					.map(anthropic::Anthropic::new),
				google: config.google_api_key.map(google::Google::new),
				xai: config.xai_api_key.map(xai::XAi::new),
				mistral: config.mistral_api_key.map(mistral::Mistral::new),
				publicai: config.publicai_api_key.map(publicai::PublicAi::new),
				openrouter: config
					.openrouter_api_key
					.map(openrouter::OpenRouter::new),
			},
		}
	}

	pub async fn request(
		&self,
		req: &Request,
	) -> Result<ResponseStream, LlmsError> {
		for input in &req.input {
			if let Input::Message { role, parts } = input {
				if parts
					.iter()
					.any(|part| matches!(part, ContentPart::Image { .. }))
				{
					if matches!(role, Role::Assistant) {
						return Err(LlmsError::InvalidInput(
							"image inputs require a user message".into(),
						));
					}

					if matches!(req.model, Model::Apertus1_5_70b) {
						return Err(LlmsError::InvalidInput(
							"image inputs are not supported by Apertus1_5_70b"
								.into(),
						));
					}
				}
			}
		}

		match &req.model {
			Model::Gpt6_3Astra | Model::Gpt6_2Sol | Model::Gpt6Luna => {
				let llm = self.inner.open_ai.as_ref().ok_or_else(|| {
					LlmsError::LlmNotConfigured("OpenAI".into())
				})?;
				LlmProvider::request(llm, req).await.map(Into::into)
			}
			Model::ClaudeFable5_2
			| Model::ClaudeOpus5_6
			| Model::ClaudeSonnet5_6
			| Model::ClaudeHaiku5_5 => {
				let llm = self.inner.anthropic.as_ref().ok_or_else(|| {
					LlmsError::LlmNotConfigured("Anthropic".into())
				})?;
				LlmProvider::request(llm, req).await.map(Into::into)
			}
			Model::Gemini4Carbon
			| Model::Gemini4Neon
			| Model::GeminiHelium
			| Model::GeminiFlash3_5Lite => {
				let llm = self.inner.google.as_ref().ok_or_else(|| {
					LlmsError::LlmNotConfigured("Google".into())
				})?;
				LlmProvider::request(llm, req).await.map(Into::into)
			}
			Model::Grok4_7 => {
				let llm =
					self.inner.xai.as_ref().ok_or_else(|| {
						LlmsError::LlmNotConfigured("xAI".into())
					})?;
				LlmProvider::request(llm, req).await.map(Into::into)
			}
			Model::MistralLarge4
			| Model::Mistral5Flash
			| Model::MistralSmall
			| Model::Ministral14b => {
				let llm = self.inner.mistral.as_ref().ok_or_else(|| {
					LlmsError::LlmNotConfigured("Mistral".into())
				})?;
				LlmProvider::request(llm, req).await.map(Into::into)
			}
			Model::Apertus1_5_70b => {
				let llm = self.inner.publicai.as_ref().ok_or_else(|| {
					LlmsError::LlmNotConfigured("PublicAI".into())
				})?;
				LlmProvider::request(llm, req).await.map(Into::into)
			}
			Model::OpenRouter(_) => {
				let llm = self.inner.openrouter.as_ref().ok_or_else(|| {
					LlmsError::LlmNotConfigured("OpenRouter".into())
				})?;
				LlmProvider::request(llm, req).await.map(Into::into)
			}
		}
	}
}

pub(crate) trait LlmProvider {
	type Stream: LlmResponseStream;

	async fn request(&self, req: &Request) -> Result<Self::Stream, LlmsError>;
}

pub(crate) trait LlmResponseStream {
	async fn next(&mut self) -> Option<Result<LlmResponseEvent, LlmsError>>;
}

#[derive(Debug)]
pub(crate) enum LlmResponseEvent {
	/// Note, on some providers the last TextDelta may not be emitted
	/// but returned as part of the final Completed event instead.
	TextDelta {
		content: String,
	},
	Completed(Response),
}

#[derive(Debug)]
pub enum ResponseEvent {
	/// Note, on some providers the last TextDelta may not be emitted
	/// but returned as part of the final Completed event instead.
	TextDelta { content: String },
}

#[derive(Debug)]
#[non_exhaustive]
pub struct Response {
	pub output: Vec<Output>,
	pub usage: Usage,
}

/// Token usage reported by the provider for a single request.
///
/// Every supported provider always reports usage on a successful response;
/// if it doesn't, the request fails with [`LlmsError::Response`] rather than
/// silently producing zero counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Usage {
	/// All input tokens, including the cached ones below.
	pub input_tokens: u32,
	pub output_tokens: u32,
	/// Input tokens read from the prompt cache, providers bill them for a
	/// fraction of the normal input price. Only reported by OpenRouter and
	/// Anthropic for now, else 0.
	pub cached_input_tokens: u32,
	/// Input tokens written to the prompt cache, Anthropic bills them for
	/// a bit more than normal input. Only reported by OpenRouter and
	/// Anthropic for now, else 0.
	pub cache_write_tokens: u32,
}

impl Usage {
	pub fn total_tokens(&self) -> u32 {
		self.input_tokens.saturating_add(self.output_tokens)
	}

	/// Tokens still available before hitting `context_window`.
	pub fn remaining_tokens(&self, context_window: u32) -> u32 {
		context_window.saturating_sub(self.total_tokens())
	}

	/// Fraction of the context window consumed, in `[0.0, 1.0]`.
	pub fn fraction_used(&self, context_window: u32) -> f32 {
		if context_window == 0 {
			return 0.0;
		}

		(self.total_tokens() as f32 / context_window as f32).min(1.0)
	}
}

#[derive(Debug)]
pub enum Output {
	Text {
		content: String,
	},
	ToolCall {
		id: String,
		name: String,
		input: Value,
		/// Opaque, provider-specific context to be round-tripped into
		/// [`Input::ToolCall::context`] until the corresponding
		/// [`Input::ToolCallOutput`] is added. After that it can be discarded.
		///
		/// Currently populated by Gemini 3 thinking models (`thoughtSignature`)
		/// to preserve reasoning state across multi-step tool use within a
		/// single turn. All other providers set this to `None`.
		context: Option<String>,
	},
}

#[derive(Debug)]
pub struct ResponseStream {
	inner: RespStreamInner,
	response: Option<Response>,
}

#[derive(Debug)]
enum RespStreamInner {
	OpenAi(openai::ResponseStream),
	Anthropic(anthropic::ResponseStream),
	Google(google::ResponseStream),
	XAi(xai::ResponseStream),
	Mistral(mistral::ResponseStream),
	PublicAi(publicai::ResponseStream),
	OpenRouter(openrouter::ResponseStream),
}

impl ResponseStream {
	fn new(inner: RespStreamInner) -> Self {
		Self {
			inner,
			response: None,
		}
	}

	/// Get the next event.
	///
	/// # Cancel safety
	///
	/// This method is cancellation safe.
	pub async fn next(&mut self) -> Option<Result<ResponseEvent, LlmsError>> {
		use RespStreamInner::*;

		loop {
			let ev = match &mut self.inner {
				OpenAi(stream) => LlmResponseStream::next(stream).await,
				Anthropic(stream) => LlmResponseStream::next(stream).await,
				Google(stream) => LlmResponseStream::next(stream).await,
				XAi(stream) => LlmResponseStream::next(stream).await,
				Mistral(stream) => LlmResponseStream::next(stream).await,
				PublicAi(stream) => LlmResponseStream::next(stream).await,
				OpenRouter(stream) => LlmResponseStream::next(stream).await,
			};

			break match ev {
				Some(Ok(LlmResponseEvent::TextDelta { content })) => {
					Some(Ok(ResponseEvent::TextDelta { content }))
				}
				Some(Ok(LlmResponseEvent::Completed(resp))) => {
					self.response = Some(resp);
					continue;
				}
				Some(Err(e)) => Some(Err(e)),
				None if self.response.is_some() => None,
				None => Some(Err(LlmsError::IncompleteStream)),
			};
		}
	}

	/// Wait for the stream to complete and return the final response
	///
	/// ## Cancel safety
	/// This method is cancellation safe until a response was returned.
	/// Then it will panic.
	///
	/// ## Panic
	/// This method will panic after you received the response once.
	pub async fn wait(&mut self) -> Result<Response, LlmsError> {
		while let Some(result) = self.next().await {
			result?;
		}

		Ok(self.response.take().unwrap())
	}

	/// Get the final response after the stream has completed.
	///
	/// Returns `None` if the stream has not completed yet.
	pub fn into_response(self) -> Option<Response> {
		self.response
	}
}

impl From<openai::ResponseStream> for ResponseStream {
	fn from(stream: openai::ResponseStream) -> Self {
		Self::new(RespStreamInner::OpenAi(stream))
	}
}

impl From<anthropic::ResponseStream> for ResponseStream {
	fn from(stream: anthropic::ResponseStream) -> Self {
		Self::new(RespStreamInner::Anthropic(stream))
	}
}

impl From<google::ResponseStream> for ResponseStream {
	fn from(stream: google::ResponseStream) -> Self {
		Self::new(RespStreamInner::Google(stream))
	}
}

impl From<xai::ResponseStream> for ResponseStream {
	fn from(stream: xai::ResponseStream) -> Self {
		Self::new(RespStreamInner::XAi(stream))
	}
}

impl From<mistral::ResponseStream> for ResponseStream {
	fn from(stream: mistral::ResponseStream) -> Self {
		Self::new(RespStreamInner::Mistral(stream))
	}
}

impl From<publicai::ResponseStream> for ResponseStream {
	fn from(stream: publicai::ResponseStream) -> Self {
		Self::new(RespStreamInner::PublicAi(stream))
	}
}

impl From<openrouter::ResponseStream> for ResponseStream {
	fn from(stream: openrouter::ResponseStream) -> Self {
		Self::new(RespStreamInner::OpenRouter(stream))
	}
}
