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

const BASE_URL: &str =
	"https://generativelanguage.googleapis.com/v1beta/models";

#[derive(Clone)]
pub struct Google {
	pub client: Client,
	pub api_key: String,
}

impl Google {
	pub fn new(api_key: String) -> Self {
		Self {
			client: Client::new(),
			api_key,
		}
	}

	pub async fn request(
		&self,
		req: &Request,
	) -> Result<ResponseStream, GoogleError> {
		#[derive(Debug, Serialize)]
		#[serde(rename_all = "camelCase")]
		struct ApiReq<'a> {
			contents: &'a Vec<ApiContent>,
			#[serde(skip_serializing_if = "Option::is_none")]
			system_instruction: Option<ApiSystemInstruction>,
			#[serde(skip_serializing_if = "Vec::is_empty")]
			tools: &'a Vec<ApiTool>,
			#[serde(skip_serializing_if = "Option::is_none")]
			generation_config: Option<GenerationConfig>,
		}

		#[derive(Debug, Serialize)]
		struct ApiSystemInstruction {
			parts: Vec<ApiPart>,
		}

		let system_instruction =
			req.system_instruction.as_deref().map(|text| {
				ApiSystemInstruction {
					parts: vec![ApiPart::Text {
						text: text.to_string(),
					}],
				}
			});

		let generation_config =
			req.thinking_level.map(|level| GenerationConfig {
				thinking_config: ThinkingConfig {
					thinking_level: level,
				},
			});

		let api_req = ApiReq {
			contents: &req.contents,
			system_instruction,
			tools: &req.tools,
			generation_config,
		};

		trace!(
			model = req.model.as_str(),
			message_count = req.contents.len(),
			tool_count = req.tools.len(),
			"google request"
		);

		let url = format!(
			"{}/{}:streamGenerateContent?alt=sse",
			BASE_URL,
			req.model.as_str(),
		);

		let resp = self
			.client
			.post(&url)
			.header("x-goog-api-key", &self.api_key)
			.json(&api_req)
			.send()
			.await?;

		if !resp.status().is_success() {
			let status = resp.status();
			let body = resp.text().await?;
			return Err(GoogleError::ResponseError { status, body });
		}

		Ok(ResponseStream::new(SseResponse::new(resp)))
	}
}

impl fmt::Debug for Google {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("Google").field("api_key", &"***").finish()
	}
}

impl LlmProvider for Google {
	type Stream = ResponseStream;

	async fn request(
		&self,
		req: &llms::Request,
	) -> Result<Self::Stream, LlmsError> {
		let model = match &req.model {
			llms::Model::Gemini4Carbon => GeminiModel::Carbon4,
			llms::Model::Gemini4Neon => GeminiModel::Neon4,
			llms::Model::GeminiHelium => GeminiModel::Helium,
			llms::Model::GeminiFlash3_5Lite => GeminiModel::Flash3_5Lite,
			m => unreachable!("unsupported model: {m:?}"),
		};

		let system_instruction = if req.instructions.is_empty() {
			None
		} else {
			Some(req.instructions.clone())
		};

		let thinking_level = req.reasoning_effort.map(|e| match e {
			llms::ReasoningEffort::Low => ThinkingLevel::Low,
			llms::ReasoningEffort::Medium => ThinkingLevel::Medium,
			llms::ReasoningEffort::High => ThinkingLevel::High,
		});

		self.request(&Request {
			contents: req.input.iter().cloned().map(Into::into).collect(),
			model,
			system_instruction,
			tools: req.tools.iter().cloned().map(Into::into).collect(),
			thinking_level,
		})
		.await
		.map_err(Into::into)
	}
}

#[derive(Debug)]
pub struct Request {
	pub contents: Vec<ApiContent>,
	pub model: GeminiModel,
	pub system_instruction: Option<String>,
	pub tools: Vec<ApiTool>,
	/// `thinkingConfig.thinkingLevel`. `None` omits the field (Gemini
	/// defaults to dynamic thinking).
	pub thinking_level: Option<ThinkingLevel>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GenerationConfig {
	thinking_config: ThinkingConfig,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ThinkingConfig {
	thinking_level: ThinkingLevel,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
	Low,
	Medium,
	High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApiRole {
	User,
	Model,
}

impl From<llms::Role> for ApiRole {
	fn from(role: llms::Role) -> Self {
		match role {
			llms::Role::User => ApiRole::User,
			llms::Role::Assistant => ApiRole::Model,
		}
	}
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ApiContent {
	pub role: ApiRole,
	pub parts: Vec<ApiPart>,
}

impl From<llms::Input> for ApiContent {
	fn from(input: llms::Input) -> Self {
		match input {
			llms::Input::Text { role, content } => ApiContent {
				role: role.into(),
				parts: vec![ApiPart::Text { text: content }],
			},
			llms::Input::Message { role, parts } => {
				let mut api_parts = Vec::with_capacity(parts.len());

				for part in parts {
					api_parts.push(match part {
						llms::ContentPart::Text { text } => ApiPart::Text { text },
						llms::ContentPart::Image { media_type, data } => {
							ApiPart::InlineData {
								inline_data: ApiInlineData {
									mime_type: media_type,
									data: base64::engine::general_purpose::STANDARD
										.encode(data),
								},
							}
						}
					});
				}

				ApiContent {
					role: role.into(),
					parts: api_parts,
				}
			}
			llms::Input::ToolCall {
				name,
				input,
				context,
				..
			} => ApiContent {
				role: ApiRole::Model,
				parts: vec![ApiPart::FunctionCall {
					function_call: ApiFunctionCall { name, args: input },
					thought_signature: context,
				}],
			},
			llms::Input::ToolCallOutput { id, output } => ApiContent {
				role: ApiRole::User,
				parts: vec![ApiPart::FunctionResponse {
					function_response: ApiFunctionResponse {
						// Gemini identifies responses by function name.
						// Output::ToolCall sets id == name, so the id here
						// is already the function name.
						name: id,
						response: serde_json::json!({ "output": output }),
					},
				}],
			},
		}
	}
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all_fields = "camelCase")]
#[serde(untagged)]
pub enum ApiPart {
	Text {
		text: String,
	},
	InlineData {
		inline_data: ApiInlineData,
	},
	FunctionCall {
		function_call: ApiFunctionCall,
		/// Gemini 3 thought signature – must be echoed back exactly as received.
		/// Stored as the generic `context` field in [`llms::Input::ToolCall`].
		#[serde(skip_serializing_if = "Option::is_none")]
		thought_signature: Option<String>,
	},
	FunctionResponse {
		function_response: ApiFunctionResponse,
	},
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ApiInlineData {
	pub mime_type: String,
	pub data: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiFunctionCall {
	pub name: String,
	/// The arguments as a JSON object.
	pub args: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiFunctionResponse {
	pub name: String,
	/// The response payload as a JSON object.
	pub response: Value,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ApiTool {
	pub function_declarations: Vec<ApiFunctionDeclaration>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ApiFunctionDeclaration {
	pub name: String,
	pub description: String,
	/// JSON Schema object describing the function's parameters.
	/// Must be `{ "type": "object", "properties": { … } }`.
	pub parameters: Value,
}

impl From<llms::Tool> for ApiTool {
	fn from(tool: llms::Tool) -> Self {
		ApiTool {
			function_declarations: vec![ApiFunctionDeclaration {
				name: tool.name,
				description: tool.description,
				parameters: tool.parameters.unwrap_or_else(default_parameters),
			}],
		}
	}
}

#[derive(Debug, Clone, Copy)]
pub enum GeminiModel {
	Carbon4,
	Neon4,
	Helium,
	Flash3_5Lite,
}

impl GeminiModel {
	pub fn as_str(&self) -> &'static str {
		match self {
			GeminiModel::Carbon4 => "gemini-4-carbon",
			GeminiModel::Neon4 => "gemini-4-neon",
			GeminiModel::Helium => "gemini-helium",
			GeminiModel::Flash3_5Lite => "gemini-3.5-flash-lite",
		}
	}
}

/// A single streaming chunk from Gemini's `streamGenerateContent` endpoint.
/// Each SSE `data:` event carries a full `GenerateContentResponse` JSON object.
#[derive(Debug, Deserialize, Clone)]
pub struct StreamChunk {
	#[serde(default)]
	pub candidates: Vec<Candidate>,
	/// Cumulative token usage. Gemini emits this on most chunks; the last
	/// non-`None` value seen is authoritative for the whole response.
	#[serde(default, rename = "usageMetadata")]
	pub usage_metadata: Option<UsageMetadata>,
	pub error: Option<ApiErrorBody>,
}

#[derive(Debug, Deserialize, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct UsageMetadata {
	#[serde(default)]
	pub prompt_token_count: u32,
	#[serde(default)]
	pub candidates_token_count: u32,
	#[serde(default)]
	pub total_token_count: u32,
}

#[derive(Debug, Deserialize, Clone)]
pub struct Candidate {
	pub content: Option<CandidateContent>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct CandidateContent {
	pub parts: Vec<CandidatePart>,
}

/// Response parts deserialized from the model's candidate content.
///
/// Uses `#[serde(untagged)]` for the same reason as `ApiPart`: the wire
/// format discriminates by field name rather than a `"type"` tag.
/// `FunctionCall` is tried first so that an object carrying a `functionCall`
/// key is never mistakenly matched as plain text.
#[derive(Debug, Deserialize, Clone)]
#[serde(rename_all_fields = "camelCase")]
#[serde(untagged)]
pub enum CandidatePart {
	FunctionCall {
		function_call: ApiFunctionCall,
		/// Gemini 3 thought signature. Mapped to the generic `context` field in
		/// [`llms::Output::ToolCall`] and must be round-tripped back until the
		/// corresponding tool response has been added to the history.
		thought_signature: Option<String>,
	},
	Text {
		text: String,
	},
}

#[derive(Debug, Deserialize, Clone)]
pub struct ApiErrorBody {
	pub code: Option<u32>,
	pub message: String,
	pub status: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum GoogleError {
	#[error("Invalid LLM response: {0}")]
	InvalidLlmResponse(String),
	#[error("No output in response")]
	NoOutput,
	#[error("Response error: status {status}, body {body}")]
	ResponseError { status: StatusCode, body: String },
	#[error("API error {code}: {message}")]
	ApiError { code: u32, message: String },
	#[error("Reqwest error: {0}")]
	ReqwestError(#[from] reqwest::Error),
}

impl From<GoogleError> for LlmsError {
	fn from(e: GoogleError) -> Self {
		match e {
			GoogleError::InvalidLlmResponse(msg) => LlmsError::Response {
				status: StatusCode::OK,
				body: msg,
			},
			GoogleError::NoOutput => LlmsError::Response {
				status: StatusCode::OK,
				body: "no output in response".into(),
			},
			GoogleError::ResponseError { status, body } => {
				LlmsError::Response { status, body }
			}
			GoogleError::ApiError { code, message } => LlmsError::Response {
				status: StatusCode::from_u16(code as u16)
					.unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
				body: message,
			},
			GoogleError::ReqwestError(e) => LlmsError::Reqwest(e),
		}
	}
}

pub struct ResponseStream {
	inner: SseResponse,
	/// Accumulated text across all content deltas. `None` until the first
	/// non-empty content delta arrives.
	text_acc: Option<String>,
	tool_calls: Vec<llms::Output>,
	/// Latest token usage seen on a chunk. Gemini's `usageMetadata` is
	/// cumulative, so the value from the last chunk that carries it wins.
	/// `None` until the first chunk with `usageMetadata` arrives.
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
			text_acc: None,
			tool_calls: Vec::new(),
			usage: None,
			done: false,
		}
	}

	async fn next_chunk(&mut self) -> Option<Result<StreamChunk, SseError>> {
		match self.inner.next().await {
			Some(Ok(chunk)) => {
				trace!("google chunk: {chunk:?}");
				Some(Ok(chunk))
			}
			other => other,
		}
	}

	fn build_response(&mut self) -> Result<llms::Response, GoogleError> {
		let mut output: Vec<llms::Output> =
			Vec::with_capacity(self.tool_calls.len() + 1 /* text */);

		if let Some(text) = self.text_acc.take() {
			output.push(llms::Output::Text { content: text });
		}

		output.append(&mut self.tool_calls);

		if output.is_empty() {
			return Err(GoogleError::NoOutput);
		}

		let usage = self.usage.take().ok_or_else(|| {
			GoogleError::InvalidLlmResponse("missing usage in response".into())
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
			let chunk = match self.next_chunk().await {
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

			if let Some(usage) = chunk.usage_metadata {
				self.usage = Some(llms::Usage {
					input_tokens: usage.prompt_token_count,
					output_tokens: usage.candidates_token_count,
					..Default::default()
				});
			}

			if let Some(err) = chunk.error {
				self.done = true;
				return Some(Err(GoogleError::ApiError {
					code: err.code.unwrap_or(0),
					message: err.message,
				}
				.into()));
			}

			// We only ever inspect the first candidate.
			let Some(candidate) = chunk.candidates.into_iter().next() else {
				continue;
			};

			let mut text_delta: Option<String> = None;

			if let Some(content) = candidate.content {
				for part in content.parts {
					match part {
						CandidatePart::Text { text } if !text.is_empty() => {
							self.text_acc
								.get_or_insert_with(String::new)
								.push_str(&text);
							text_delta
								.get_or_insert_with(String::new)
								.push_str(&text);
						}
						CandidatePart::Text { .. } => {}
						CandidatePart::FunctionCall {
							function_call,
							thought_signature,
						} => {
							self.tool_calls.push(llms::Output::ToolCall {
								// Gemini has no separate opaque call id.
								// We use the function name for both fields so
								// that ToolCallOutput can round-trip via id.
								id: function_call.name.clone(),
								name: function_call.name,
								input: function_call.args,
								context: thought_signature,
							});
						}
					}
				}
			}

			if let Some(text) = text_delta {
				return Some(Ok(llms::LlmResponseEvent::TextDelta {
					content: text,
				}));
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
		let content = ApiContent::from(llms::Input::Message {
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
			serde_json::to_value(content).unwrap(),
			json!({
				"role": "user",
				"parts": [
					{ "text": "What is this?" },
					{
						"inlineData": {
							"mimeType": "image/png",
							"data": "AAEC/w=="
						}
					}
				]
			})
		);
	}

	#[test]
	fn text_input_still_serializes_as_text_part() {
		let content = ApiContent::from(llms::Input::Text {
			role: llms::Role::Assistant,
			content: "hello".into(),
		});

		assert_eq!(
			serde_json::to_value(content).unwrap(),
			json!({ "role": "model", "parts": [{ "text": "hello" }] })
		);
	}
}
