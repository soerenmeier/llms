use std::fmt;

use base64::Engine;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::trace;

use crate::{
	llms::{self, LlmProvider, LlmResponseStream, LlmsError},
	utils::{
		default_parameters,
		sse::{SseError, SseResponse},
	},
};

const ANTHROPIC_VERSION: &str = "2023-06-01";
/// Room for long answers like whole files written by a tool call, a cut off
/// tool call can't be parsed.
const DEFAULT_MAX_TOKENS: u32 = 32768;
/// Used when adaptive thinking is on; the model needs room for both
/// reasoning and the final answer within this single cap.
const EFFORT_MAX_TOKENS: u32 = 65536;

#[derive(Clone)]
pub struct Anthropic {
	pub client: Client,
	pub api_key: String,
}

impl Anthropic {
	pub fn new(api_key: String) -> Self {
		Self {
			client: Client::new(),
			api_key,
		}
	}

	pub async fn request(
		&self,
		req: &Request,
	) -> Result<ResponseStream, AnthropicError> {
		#[derive(Debug, Serialize)]
		struct ApiReq<'a> {
			model: &'a str,
			max_tokens: u32,
			#[serde(skip_serializing_if = "Option::is_none")]
			system: Option<&'a str>,
			messages: &'a Vec<ApiMessage>,
			#[serde(skip_serializing_if = "Vec::is_empty")]
			tools: &'a Vec<ApiTool>,
			#[serde(skip_serializing_if = "Option::is_none")]
			thinking: Option<Thinking>,
			#[serde(skip_serializing_if = "Option::is_none")]
			output_config: Option<OutputConfig>,
			cache_control: CacheControl,
			stream: bool,
		}

		let (thinking, output_config) = match req.effort {
			Some(effort) => {
				(Some(Thinking::Adaptive), Some(OutputConfig { effort }))
			}
			None => (None, None),
		};

		let api_req = ApiReq {
			model: req.model.as_str(),
			max_tokens: req.max_tokens,
			system: req.system.as_deref(),
			messages: &req.messages,
			tools: &req.tools,
			thinking,
			output_config,
			// automatic caching: the breakpoint moves to the end of every
			// request, so a growing conversation reads its earlier part from
			// the cache (about a tenth of the input price)
			cache_control: CacheControl { kind: "ephemeral" },
			stream: true,
		};

		trace!(
			model = req.model.as_str(),
			message_count = req.messages.len(),
			tool_count = req.tools.len(),
			"anthropic request"
		);

		let resp = self
			.client
			.post("https://api.anthropic.com/v1/messages")
			.header("x-api-key", &self.api_key)
			.header("anthropic-version", ANTHROPIC_VERSION)
			.json(&api_req)
			.send()
			.await?;

		if !resp.status().is_success() {
			let status = resp.status();
			let body = resp.text().await?;
			return Err(AnthropicError::ResponseError { status, body });
		}

		Ok(ResponseStream::new(SseResponse::new(resp)))
	}
}

impl fmt::Debug for Anthropic {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("Anthropic")
			.field("api_key", &"***")
			.finish()
	}
}

impl LlmProvider for Anthropic {
	type Stream = ResponseStream;

	async fn request(
		&self,
		req: &llms::Request,
	) -> Result<Self::Stream, LlmsError> {
		let model = match &req.model {
			llms::Model::ClaudeFable5_2 => AnthropicModel::Fable5_2,
			llms::Model::ClaudeOpus5_6 => AnthropicModel::Opus5_6,
			llms::Model::ClaudeSonnet5_6 => AnthropicModel::Sonnet5_6,
			llms::Model::ClaudeHaiku5_5 => AnthropicModel::Haiku5_5,
			m => unreachable!("unsupported model: {m:?}"),
		};

		let system = if req.instructions.is_empty() {
			None
		} else {
			Some(req.instructions.clone())
		};

		let effort = req.reasoning_effort.map(|e| match e {
			llms::ReasoningEffort::Low => Effort::Low,
			llms::ReasoningEffort::Medium => Effort::Medium,
			llms::ReasoningEffort::High => Effort::High,
		});

		// Thinking tokens count toward max_tokens; give the model headroom
		// for both reasoning and the final answer when effort is set.
		let max_tokens = if effort.is_some() {
			EFFORT_MAX_TOKENS
		} else {
			DEFAULT_MAX_TOKENS
		};

		self.request(&Request {
			messages: req.input.iter().cloned().map(Into::into).collect(),
			model,
			system,
			tools: req.tools.iter().cloned().map(Into::into).collect(),
			max_tokens,
			effort,
		})
		.await
		.map_err(Into::into)
	}
}

#[derive(Debug)]
pub struct Request {
	pub messages: Vec<ApiMessage>,
	pub model: AnthropicModel,
	pub system: Option<String>,
	pub tools: Vec<ApiTool>,
	/// Max tokens for the whole response. Adaptive thinking tokens count
	/// toward this cap, so callers should pass a larger value when `effort`
	/// is set.
	pub max_tokens: u32,
	/// `output_config.effort`. `None` omits the thinking/output_config fields.
	pub effort: Option<Effort>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Thinking {
	Adaptive,
}

#[derive(Debug, Serialize)]
struct CacheControl {
	#[serde(rename = "type")]
	kind: &'static str,
}

#[derive(Debug, Serialize)]
struct OutputConfig {
	effort: Effort,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
	Low,
	Medium,
	High,
}

#[derive(Debug, Serialize)]
pub struct ApiMessage {
	pub role: ApiRole,
	pub content: ApiMessageContent,
}

impl From<llms::Input> for ApiMessage {
	fn from(input: llms::Input) -> Self {
		match input {
			llms::Input::Text { role, content } => ApiMessage {
				role: role.into(),
				content: ApiMessageContent::Text(content),
			},
			llms::Input::Message { role, parts } => {
				let mut blocks = Vec::with_capacity(parts.len());

				for part in parts {
					blocks.push(match part {
						llms::ContentPart::Text { text } => {
							ApiContentBlock::Text { text }
						}
						llms::ContentPart::Image { media_type, data } => {
							ApiContentBlock::Image {
								source: ApiImageSource::Base64 {
									media_type,
									data: base64::engine::general_purpose::STANDARD
										.encode(data),
								},
							}
						}
					});
				}

				ApiMessage {
					role: role.into(),
					content: ApiMessageContent::Blocks(blocks),
				}
			}
			llms::Input::ToolCall {
				id, name, input, ..
			} => ApiMessage {
				role: ApiRole::Assistant,
				content: ApiMessageContent::Blocks(vec![
					ApiContentBlock::ToolUse { id, name, input },
				]),
			},
			llms::Input::ToolCallOutput { id, output } => ApiMessage {
				role: ApiRole::User,
				content: ApiMessageContent::Blocks(vec![
					ApiContentBlock::ToolResult {
						tool_use_id: id,
						content: output,
					},
				]),
			},
		}
	}
}

#[derive(Debug, Serialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum ApiRole {
	User,
	Assistant,
}

impl From<llms::Role> for ApiRole {
	fn from(role: llms::Role) -> Self {
		match role {
			llms::Role::User => ApiRole::User,
			llms::Role::Assistant => ApiRole::Assistant,
		}
	}
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum ApiMessageContent {
	Text(String),
	Blocks(Vec<ApiContentBlock>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ApiContentBlock {
	Text {
		text: String,
	},
	Image {
		source: ApiImageSource,
	},
	ToolUse {
		id: String,
		name: String,
		input: Value,
	},
	ToolResult {
		tool_use_id: String,
		content: String,
	},
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ApiImageSource {
	Base64 { media_type: String, data: String },
}

#[derive(Debug, Serialize)]
pub struct ApiTool {
	pub name: String,
	pub description: String,
	/// Full JSON Schema object sent verbatim as `input_schema`.
	/// Anthropic requires at minimum `{ "type": "object", "properties": {} }`.
	pub input_schema: Value,
}

impl From<llms::Tool> for ApiTool {
	fn from(tool: llms::Tool) -> Self {
		ApiTool {
			name: tool.name,
			description: tool.description,
			input_schema: tool.parameters.unwrap_or_else(default_parameters),
		}
	}
}

#[derive(Debug, Clone, Copy)]
pub enum AnthropicModel {
	Fable5_2,
	Opus5_6,
	Sonnet5_6,
	Haiku5_5,
}

impl AnthropicModel {
	pub fn as_str(&self) -> &'static str {
		match self {
			AnthropicModel::Fable5_2 => "claude-fable-5-2",
			AnthropicModel::Opus5_6 => "claude-opus-5-6",
			AnthropicModel::Sonnet5_6 => "claude-sonnet-5-6",
			AnthropicModel::Haiku5_5 => "claude-haiku-5-5",
		}
	}
}

#[derive(Debug, Deserialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
	MessageStart {
		message: MessageStartData,
	},
	ContentBlockStart {
		index: u32,
		content_block: ContentBlockStartData,
	},
	ContentBlockDelta {
		index: u32,
		delta: ContentDelta,
	},
	ContentBlockStop {
		index: u32,
	},
	MessageDelta {
		delta: MessageDeltaData,
		usage: Option<MessageDeltaUsage>,
	},
	MessageStop,
	Ping,
	Error {
		error: ApiError,
	},
}

#[derive(Debug, Deserialize, Clone)]
pub struct MessageStartData {
	pub id: String,
	pub model: String,
	pub usage: Option<MessageStartUsage>,
}

/// `input_tokens` doesn't include the tokens read from or written to the
/// cache.
#[derive(Debug, Deserialize, Clone)]
pub struct MessageStartUsage {
	pub input_tokens: u32,
	#[serde(default)]
	pub cache_read_input_tokens: Option<u32>,
	#[serde(default)]
	pub cache_creation_input_tokens: Option<u32>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlockStartData {
	Text {
		text: String,
	},
	ToolUse {
		id: String,
		name: String,
	},
	/// Adaptive-thinking content block. We don't surface reasoning text to
	/// callers, so the fields are deserialized but ignored.
	Thinking {
		#[serde(default)]
		thinking: String,
		#[serde(default)]
		signature: String,
	},
}

#[derive(Debug, Deserialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentDelta {
	TextDelta {
		text: String,
	},
	InputJsonDelta {
		partial_json: String,
	},
	/// Streaming delta for a `thinking` content block. Ignored.
	ThinkingDelta {
		thinking: String,
	},
	/// Streaming signature for a `thinking` block. Ignored.
	SignatureDelta {
		signature: String,
	},
}

#[derive(Debug, Deserialize, Clone)]
pub struct MessageDeltaData {
	pub stop_reason: Option<String>,
	pub stop_sequence: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct MessageDeltaUsage {
	pub output_tokens: u32,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ApiError {
	#[serde(rename = "type")]
	pub error_type: String,
	pub message: String,
}

#[derive(Debug, thiserror::Error)]
pub enum AnthropicError {
	#[error("Invalid LLM response: {0}")]
	InvalidLlmResponse(String),
	#[error("Response error: status {status}, body {body}")]
	ResponseError { status: StatusCode, body: String },
	#[error("API error: {error_type}: {message}")]
	ApiError { error_type: String, message: String },
	/// The response ended before the model was done.
	#[error("response stopped early: {0}")]
	Stopped(String),
	#[error("Reqwest error: {0}")]
	ReqwestError(#[from] reqwest::Error),
}

impl From<AnthropicError> for LlmsError {
	fn from(e: AnthropicError) -> Self {
		match e {
			AnthropicError::InvalidLlmResponse(msg) => LlmsError::Response {
				status: StatusCode::OK,
				body: msg,
			},
			AnthropicError::ResponseError { status, body } => {
				LlmsError::Response { status, body }
			}
			AnthropicError::ApiError {
				error_type,
				message,
			} => LlmsError::Response {
				status: StatusCode::OK,
				body: format!("{error_type}: {message}"),
			},
			e @ AnthropicError::Stopped(_) => LlmsError::Response {
				status: StatusCode::OK,
				body: e.to_string(),
			},
			AnthropicError::ReqwestError(e) => LlmsError::Reqwest(e),
		}
	}
}

/// Fails for responses that ended early: their text is incomplete and their
/// tool calls must not be run.
fn check_stop_reason(reason: Option<&str>) -> Result<(), AnthropicError> {
	match reason {
		Some(
			reason @ ("refusal"
			| "max_tokens"
			| "model_context_window_exceeded"),
		) => Err(AnthropicError::Stopped(reason.into())),
		_ => Ok(()),
	}
}

enum BlockAccumulator {
	Text {
		text: String,
	},
	ToolUse {
		id: String,
		name: String,
		input_json: String,
	},
	/// Thinking blocks are accumulated as a placeholder so block indices
	/// stay aligned with what Anthropic emits, but the content is dropped
	/// when building the final response.
	Thinking,
}

pub struct ResponseStream {
	inner: SseResponse,
	/// Content blocks accumulated in arrival order (Anthropic always sends
	/// them sequentially, so index == position in this Vec).
	blocks: Vec<BlockAccumulator>,
	/// Token usage accumulated across `message_start` (input) and
	/// `message_delta` (output) events. `None` until the first event with a
	/// `usage` payload arrives.
	usage: Option<llms::Usage>,
	stop_reason: Option<String>,
	done: bool,
}

impl std::fmt::Debug for ResponseStream {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("ResponseStream")
			.field("done", &self.done)
			.finish()
	}
}

impl ResponseStream {
	fn new(inner: SseResponse) -> Self {
		Self {
			inner,
			blocks: Vec::new(),
			usage: None,
			stop_reason: None,
			done: false,
		}
	}

	async fn next_event(&mut self) -> Option<Result<Event, SseError>> {
		match self.inner.next().await {
			Some(Ok(ev)) => {
				trace!("anthropic event: {ev:?}");
				Some(Ok(ev))
			}
			other => other,
		}
	}

	fn build_response(&mut self) -> Result<llms::Response, AnthropicError> {
		check_stop_reason(self.stop_reason.as_deref())?;

		let mut output = Vec::new();
		for block in self.blocks.drain(..) {
			match block {
				BlockAccumulator::Text { text } if !text.is_empty() => {
					output.push(llms::Output::Text { content: text });
				}
				BlockAccumulator::Text { .. } => {}
				BlockAccumulator::Thinking => {}
				BlockAccumulator::ToolUse {
					id,
					name,
					input_json,
				} => {
					let input = if input_json.is_empty() {
						Value::Object(Default::default())
					} else {
						serde_json::from_str(&input_json).map_err(|e| {
							AnthropicError::InvalidLlmResponse(format!(
								"invalid tool input JSON for '{name}': {e}"
							))
						})?
					};

					output.push(llms::Output::ToolCall {
						id,
						name,
						input,
						context: None,
					});
				}
			}
		}
		let usage = self.usage.take().ok_or_else(|| {
			AnthropicError::InvalidLlmResponse(
				"missing usage in response".into(),
			)
		})?;

		Ok(llms::Response { output, usage })
	}
}

impl LlmResponseStream for ResponseStream {
	async fn next(
		&mut self,
	) -> Option<Result<llms::LlmResponseEvent, LlmsError>> {
		if self.done {
			return None;
		}

		loop {
			let ev = match self.next_event().await {
				Some(Ok(ev)) => ev,
				Some(Err(e)) => return Some(Err(e.into())),
				None => return None,
			};

			match ev {
				Event::MessageStart { message } => {
					if let Some(usage) = message.usage {
						let read = usage.cache_read_input_tokens.unwrap_or(0);
						let write =
							usage.cache_creation_input_tokens.unwrap_or(0);
						let u =
							self.usage.get_or_insert_with(llms::Usage::default);
						u.input_tokens = usage.input_tokens + read + write;
						u.cached_input_tokens = read;
						u.cache_write_tokens = write;
					}
					continue;
				}
				Event::MessageDelta { delta, usage } => {
					if delta.stop_reason.is_some() {
						self.stop_reason = delta.stop_reason;
					}
					if let Some(usage) = usage {
						self.usage
							.get_or_insert_with(llms::Usage::default)
							.output_tokens = usage.output_tokens;
					}
					continue;
				}
				Event::ContentBlockStart { content_block, .. } => {
					let block = match content_block {
						ContentBlockStartData::Text { text } => {
							BlockAccumulator::Text { text }
						}
						ContentBlockStartData::ToolUse { id, name } => {
							BlockAccumulator::ToolUse {
								id,
								name,
								input_json: String::new(),
							}
						}
						ContentBlockStartData::Thinking { .. } => {
							BlockAccumulator::Thinking
						}
					};

					self.blocks.push(block);
					continue;
				}
				Event::ContentBlockDelta { index, delta } => {
					let acc = self.blocks.get_mut(index as usize).expect(
						"received delta for non-existent content block",
					);

					match (delta, acc) {
						(
							ContentDelta::TextDelta { text },
							BlockAccumulator::Text { text: acc },
						) => {
							acc.push_str(&text);

							return Some(Ok(
								llms::LlmResponseEvent::TextDelta {
									content: text,
								},
							));
						}
						(
							ContentDelta::InputJsonDelta { partial_json },
							BlockAccumulator::ToolUse { input_json, .. },
						) => {
							input_json.push_str(&partial_json);
							continue;
						}
						(
							ContentDelta::ThinkingDelta { .. }
							| ContentDelta::SignatureDelta { .. },
							BlockAccumulator::Thinking,
						) => continue,
						_ => unreachable!(
							"received delta of wrong type for content block"
						),
					}
				}
				Event::MessageStop => {
					self.done = true;
					let response = self
						.build_response()
						.map(llms::LlmResponseEvent::Completed)
						.map_err(Into::into);
					return Some(response);
				}
				Event::Error { error } => {
					self.done = true;
					return Some(Err(LlmsError::Response {
						status: StatusCode::OK,
						body: format!(
							"{}: {}",
							error.error_type, error.message
						),
					}));
				}
				_ => continue,
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use serde_json::json;

	#[test]
	fn serializes_mixed_message_parts() {
		let message = ApiMessage::from(llms::Input::Message {
			role: llms::Role::User,
			parts: vec![
				llms::ContentPart::Text {
					text: "What is this?".into(),
				},
				llms::ContentPart::Image {
					media_type: "image/png".into(),
					data: vec![0, 1, 2, 255],
				},
			],
		});

		assert_eq!(
			serde_json::to_value(message).unwrap(),
			json!({
				"role": "user",
				"content": [
					{ "type": "text", "text": "What is this?" },
					{
						"type": "image",
						"source": {
							"type": "base64",
							"media_type": "image/png",
							"data": "AAEC/w=="
						}
					}
				]
			})
		);
	}

	#[test]
	fn responses_stopped_early_are_errors() {
		for reason in ["refusal", "max_tokens", "model_context_window_exceeded"]
		{
			assert!(check_stop_reason(Some(reason)).is_err());
		}
		for reason in [None, Some("end_turn"), Some("tool_use")] {
			assert!(check_stop_reason(reason).is_ok());
		}
	}

	#[test]
	fn text_input_still_serializes_as_string() {
		let message = ApiMessage::from(llms::Input::Text {
			role: llms::Role::Assistant,
			content: "hello".into(),
		});

		assert_eq!(
			serde_json::to_value(message).unwrap(),
			json!({ "role": "assistant", "content": "hello" })
		);
	}
}
