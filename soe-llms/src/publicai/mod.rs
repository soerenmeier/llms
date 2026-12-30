mod thinking;

use std::fmt;

use reqwest::{
	Client, StatusCode,
	header::{HeaderValue, USER_AGENT},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, trace};

use thinking::ThinkingFilter;

use crate::{
	llms::{self, LlmProvider, LlmResponseStream, LlmsError},
	utils::{
		default_parameters,
		sse::{SseError, SseResponse},
	},
};

#[derive(Clone)]
pub struct PublicAi {
	pub client: Client,
	pub api_key: String,
}

impl PublicAi {
	pub fn new(api_key: String) -> Self {
		Self {
			client: Client::new(),
			api_key,
		}
	}

	pub async fn request(
		&self,
		req: &Request,
	) -> Result<ResponseStream, PublicAiError> {
		#[derive(Debug, Serialize)]
		struct ApiReq<'a> {
			model: &'a str,
			messages: &'a Vec<ApiMessage>,
			#[serde(skip_serializing_if = "Vec::is_empty")]
			tools: &'a Vec<ApiTool>,
			#[serde(skip_serializing_if = "Option::is_none")]
			reasoning_effort: Option<ReasoningEffort>,
			stream: bool,
			stream_options: StreamOptions,
		}

		#[derive(Debug, Serialize)]
		struct StreamOptions {
			include_usage: bool,
		}

		let api_req = ApiReq {
			model: req.model.as_str(),
			messages: &req.messages,
			tools: &req.tools,
			reasoning_effort: req.reasoning_effort,
			stream: true,
			stream_options: StreamOptions {
				include_usage: true,
			},
		};

		trace!(
			model = req.model.as_str(),
			messages = req.messages.len(),
			"sending request"
		);

		let resp = self
			.client
			.post("https://api.publicai.co/v1/chat/completions")
			.bearer_auth(&self.api_key)
			.header(USER_AGENT, HeaderValue::from_static("soe-llms/1.0"))
			.json(&api_req)
			.send()
			.await?;

		if !resp.status().is_success() {
			let status = resp.status();
			let body = resp.text().await?;
			return Err(PublicAiError::ResponseError { status, body });
		}

		Ok(ResponseStream::new(SseResponse::new(resp)))
	}
}

impl fmt::Debug for PublicAi {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("PublicAi").field("api_key", &"***").finish()
	}
}

impl LlmProvider for PublicAi {
	type Stream = ResponseStream;

	async fn request(
		&self,
		req: &llms::Request,
	) -> Result<Self::Stream, LlmsError> {
		// Apertus doesn't support tool calls while thinking
		let reasoning_effort = if req.tools.is_empty() {
			req.reasoning_effort.map(Into::into)
		} else {
			if req.reasoning_effort.is_some() {
				debug!("reasoning_effort is ignored for PublicAi with tools");
			}
			None
		};

		let model = match &req.model {
			llms::Model::Apertus1_5_70b => ApertusModel::Apertus1_5_70b,
			m => unreachable!("unsupported model: {m:?}"),
		};

		let mut messages: Vec<ApiMessage> = Vec::new();

		if !req.instructions.is_empty() {
			messages.push(ApiMessage::System {
				content: req.instructions.clone(),
			});
		}

		messages.extend(req.input.iter().cloned().map(ApiMessage::from));

		self.request(&Request {
			messages,
			model,
			tools: req.tools.iter().cloned().map(Into::into).collect(),
			reasoning_effort,
		})
		.await
		.map_err(Into::into)
	}
}

pub struct Request {
	pub messages: Vec<ApiMessage>,
	pub model: ApertusModel,
	pub tools: Vec<ApiTool>,
	/// Any value turns thinking on, Apertus has no levels.
	pub reasoning_effort: Option<ReasoningEffort>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
	Low,
	Medium,
	High,
}

impl From<llms::ReasoningEffort> for ReasoningEffort {
	fn from(e: llms::ReasoningEffort) -> Self {
		match e {
			llms::ReasoningEffort::Low => ReasoningEffort::Low,
			llms::ReasoningEffort::Medium => ReasoningEffort::Medium,
			llms::ReasoningEffort::High => ReasoningEffort::High,
		}
	}
}

#[derive(Debug, Clone, Copy)]
pub enum ApertusModel {
	Apertus1_5_70b,
}

impl ApertusModel {
	pub fn as_str(&self) -> &'static str {
		match self {
			ApertusModel::Apertus1_5_70b => "swiss-ai/apertus-v1.5-70b",
		}
	}
}

#[derive(Debug, Serialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum ApiMessage {
	System {
		content: String,
	},
	User {
		content: String,
	},
	#[serde(rename = "user")]
	UserParts {
		content: Vec<ApiContentPart>,
	},
	#[serde(rename = "assistant")]
	AssistantParts {
		content: Vec<ApiContentPart>,
	},
	Assistant {
		#[serde(skip_serializing_if = "Option::is_none")]
		content: Option<String>,
		#[serde(skip_serializing_if = "Option::is_none")]
		tool_calls: Option<Vec<ApiToolCall>>,
	},
	Tool {
		tool_call_id: String,
		content: String,
	},
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ApiContentPart {
	Text { text: String },
	ImageUrl { image_url: ApiImageUrl },
}

#[derive(Debug, Serialize)]
pub struct ApiImageUrl {
	url: String,
}

impl From<llms::ContentPart> for ApiContentPart {
	fn from(part: llms::ContentPart) -> Self {
		match part {
			llms::ContentPart::Text { text } => Self::Text { text },
			llms::ContentPart::Image { media_type, data } => {
				use base64::Engine;

				Self::ImageUrl {
					image_url: ApiImageUrl {
						url: format!(
							"data:{media_type};base64,{}",
							base64::engine::general_purpose::STANDARD
								.encode(data)
						),
					},
				}
			}
		}
	}
}

impl From<llms::Input> for ApiMessage {
	fn from(input: llms::Input) -> Self {
		match input {
			llms::Input::Text { role, content } => match role {
				llms::Role::User => ApiMessage::User { content },
				llms::Role::Assistant => ApiMessage::Assistant {
					content: Some(content),
					tool_calls: None,
				},
			},
			llms::Input::Message { role, parts } => {
				let content = parts.into_iter().map(Into::into).collect();

				match role {
					llms::Role::User => ApiMessage::UserParts { content },
					llms::Role::Assistant => {
						ApiMessage::AssistantParts { content }
					}
				}
			}
			llms::Input::ToolCall {
				id, name, input, ..
			} => ApiMessage::Assistant {
				content: None,
				tool_calls: Some(vec![ApiToolCall {
					id,
					kind: "function".into(),
					function: ApiToolCallFunction {
						name,
						arguments: input.to_string(),
					},
				}]),
			},
			llms::Input::ToolCallOutput { id, output } => ApiMessage::Tool {
				tool_call_id: id,
				content: output,
			},
		}
	}
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ApiToolCall {
	pub id: String,
	#[serde(rename = "type")]
	pub kind: String,
	pub function: ApiToolCallFunction,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ApiToolCallFunction {
	pub name: String,
	/// JSON-encoded arguments string.
	pub arguments: String,
}

#[derive(Debug, Serialize)]
pub struct ApiTool {
	#[serde(rename = "type")]
	pub kind: String,
	pub function: ApiToolFunction,
}

#[derive(Debug, Serialize)]
pub struct ApiToolFunction {
	pub name: String,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub description: Option<String>,
	/// Full JSON Schema object (`{ "type": "object", "properties": { … } }`).
	pub parameters: Value,
}

impl From<llms::Tool> for ApiTool {
	fn from(tool: llms::Tool) -> Self {
		ApiTool {
			kind: "function".into(),
			function: ApiToolFunction {
				name: tool.name,
				description: Some(tool.description).filter(|d| !d.is_empty()),
				parameters: tool.parameters.unwrap_or_else(default_parameters),
			},
		}
	}
}

#[derive(Debug, Deserialize)]
pub struct Chunk {
	#[serde(default)]
	pub choices: Vec<ChunkChoice>,
	/// Present on the final chunk when the upstream honors
	/// `stream_options.include_usage`. Older deployments may omit it.
	pub usage: Option<ApiUsage>,
	/// Present when the upstream emits a mid-stream error frame instead of
	/// a normal completion chunk. OpenAI-compatible APIs wrap the error in
	/// `{ "error": { "message": ..., ... } }`.
	pub error: Option<ApiErrorBody>,
}

#[derive(Debug, Deserialize)]
pub struct ApiErrorBody {
	pub message: String,
}

#[derive(Debug, Deserialize)]
pub struct ApiUsage {
	#[serde(default)]
	pub prompt_tokens: u32,
	#[serde(default)]
	pub completion_tokens: u32,
}

#[derive(Debug, Deserialize)]
pub struct ChunkChoice {
	pub delta: Delta,
}

#[derive(Debug, Deserialize)]
pub struct Delta {
	pub content: Option<String>,
	pub tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Deserialize)]
pub struct ToolCallDelta {
	pub index: usize,
	/// Only present on the first delta for a given slot.
	pub id: Option<String>,
	pub function: Option<ToolCallFunctionDelta>,
}

#[derive(Debug, Deserialize)]
pub struct ToolCallFunctionDelta {
	/// Only present on the first delta for a given slot.
	pub name: Option<String>,
	pub arguments: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum PublicAiError {
	#[error("Invalid LLM response: {0}")]
	InvalidLlmResponse(String),
	#[error("No output in response")]
	NoOutput,
	#[error("Response error: status {status}, body {body}")]
	ResponseError { status: StatusCode, body: String },
	#[error("Reqwest error: {0}")]
	ReqwestError(#[from] reqwest::Error),
}

impl From<PublicAiError> for LlmsError {
	fn from(e: PublicAiError) -> Self {
		match e {
			PublicAiError::InvalidLlmResponse(msg) => LlmsError::Response {
				status: StatusCode::OK,
				body: msg,
			},
			PublicAiError::NoOutput => LlmsError::Response {
				status: StatusCode::OK,
				body: "no output in response".into(),
			},
			PublicAiError::ResponseError { status, body } => {
				LlmsError::Response { status, body }
			}
			PublicAiError::ReqwestError(e) => LlmsError::Reqwest(e),
		}
	}
}

impl From<SseError> for PublicAiError {
	fn from(e: SseError) -> Self {
		match e {
			SseError::Reqwest(e) => PublicAiError::ReqwestError(e),
			other => PublicAiError::InvalidLlmResponse(other.to_string()),
		}
	}
}

#[derive(Default)]
struct ToolCallAccumulator {
	id: String,
	name: String,
	arguments: String,
}

pub struct ResponseStream {
	inner: SseResponse,
	/// Accumulated text across all content deltas. `None` until the first
	/// non-empty content delta arrives.
	text: Option<String>,
	thinking: ThinkingFilter,
	/// Per-index tool call state. The index matches the `index` field in the
	/// streaming delta and grows on demand.
	tool_calls: Vec<ToolCallAccumulator>,
	/// Token usage from the final stream chunk (when reported by the upstream).
	/// `None` until that chunk arrives.
	usage: Option<llms::Usage>,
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
			text: None,
			thinking: ThinkingFilter::default(),
			tool_calls: Vec::new(),
			usage: None,
			done: false,
		}
	}

	fn build_response(&mut self) -> Result<llms::Response, PublicAiError> {
		let mut output =
			Vec::with_capacity(self.tool_calls.len() + 1 /* text */);

		let rest = self.thinking.finish();
		if !rest.is_empty() {
			self.text.get_or_insert_default().push_str(&rest);
		}

		if let Some(text) = self.text.take() {
			output.push(llms::Output::Text { content: text });
		}

		for tc in self.tool_calls.drain(..) {
			let input = serde_json::from_str(&tc.arguments).map_err(|e| {
				PublicAiError::InvalidLlmResponse(format!(
					"invalid tool call arguments JSON for '{}': {e}",
					tc.name
				))
			})?;

			output.push(llms::Output::ToolCall {
				id: tc.id,
				name: tc.name,
				input,
				context: None,
			});
		}

		if output.is_empty() {
			return Err(PublicAiError::NoOutput);
		}

		let usage = self.usage.take().ok_or_else(|| {
			PublicAiError::InvalidLlmResponse(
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
			let chunk: Chunk = match self.inner.next().await {
				Some(Ok(c)) => c,
				Some(Err(e)) => return Some(Err(e.into())),
				None => {
					self.done = true;
					let response = self
						.build_response()
						.map(llms::LlmResponseEvent::Completed)
						.map_err(Into::into);
					return Some(response);
				}
			};

			trace!("publicai chunk: {chunk:?}");

			if let Some(err) = chunk.error {
				self.done = true;
				return Some(Err(PublicAiError::ResponseError {
					status: StatusCode::OK,
					body: err.message,
				}
				.into()));
			}

			if let Some(usage) = chunk.usage {
				self.usage = Some(llms::Usage {
					input_tokens: usage.prompt_tokens,
					output_tokens: usage.completion_tokens,
					..Default::default()
				});
			}

			let choice = match chunk.choices.into_iter().next() {
				Some(c) => c,
				None => continue,
			};

			if let Some(tc_deltas) = choice.delta.tool_calls {
				for delta in tc_deltas {
					// Grow the accumulator vec on demand (indices are always
					// contiguous and arrive in order per the spec).
					self.tool_calls
						.resize_with(delta.index + 1, Default::default);

					let acc = &mut self.tool_calls[delta.index];

					if let Some(id) = delta.id {
						acc.id = id;
					}

					if let Some(func) = delta.function {
						if let Some(name) = func.name {
							acc.name = name;
						}
						if let Some(args) = func.arguments {
							acc.arguments.push_str(&args);
						}
					}
				}
			}

			let text = choice.delta.content.unwrap_or_default();
			let text = self.thinking.push(&text);
			if !text.is_empty() {
				self.text.get_or_insert_with(String::new).push_str(&text);
				return Some(Ok(llms::LlmResponseEvent::TextDelta {
					content: text,
				}));
			}
		}
	}
}
