const START: &str = "<|inner_prefix|>";
const END: &str = "<|inner_suffix|>";

/// Removes the reasoning from streamed text.
///
/// PublicAI streams the reasoning of Apertus as normal content between two
/// markers, which may be split across deltas.
#[derive(Debug, Default)]
pub struct ThinkingFilter {
	/// Text not returned yet, it may be the start of a marker.
	pending: String,
	thinking: bool,
	/// Drop the whitespace between the reasoning and the answer.
	trim: bool,
}

impl ThinkingFilter {
	/// Returns the visible part of the text received so far.
	pub fn push(&mut self, delta: &str) -> String {
		self.pending.push_str(delta);
		let mut visible = String::new();

		loop {
			let marker = if self.thinking { END } else { START };
			let found = self.pending.find(marker);
			let end = found.unwrap_or_else(|| {
				self.pending.len() - partial_marker(&self.pending, marker)
			});

			let text: String = self.pending.drain(..end).collect();
			if !self.thinking {
				self.show(&text, &mut visible);
			}

			if found.is_none() {
				return visible;
			}
			self.pending.drain(..marker.len());
			self.trim = self.thinking;
			self.thinking = !self.thinking;
		}
	}

	/// Returns the text held back at the end of the stream.
	pub fn finish(&mut self) -> String {
		let text = std::mem::take(&mut self.pending);
		let mut visible = String::new();
		if !self.thinking {
			self.show(&text, &mut visible);
		}
		visible
	}

	fn show(&mut self, text: &str, visible: &mut String) {
		let text = if self.trim { text.trim_start() } else { text };
		if !text.is_empty() {
			self.trim = false;
			visible.push_str(text);
		}
	}
}

/// Length of the longest end of `text` that `marker` starts with.
fn partial_marker(text: &str, marker: &str) -> usize {
	(1..marker.len())
		.rev()
		.find(|len| text.ends_with(&marker[..*len]))
		.unwrap_or(0)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn filter(deltas: &[&str]) -> String {
		let mut filter = ThinkingFilter::default();
		let mut text: String = deltas.iter().map(|d| filter.push(d)).collect();
		text.push_str(&filter.finish());
		text
	}

	#[test]
	fn removes_the_reasoning() {
		let deltas = [START, "We", " can", END, "\n", "\n391", "\n"];
		assert_eq!(filter(&deltas), "391\n");
		assert_eq!(filter(&["<|inner_prefix|>a<|inner_suffix|>b"]), "b");
	}

	#[test]
	fn finds_split_markers() {
		let text = "<|inner_prefix|>für 3 < 4<|inner_suffix|> Zürich";
		let deltas: Vec<_> = text.split_inclusive(|_| true).collect();
		assert_eq!(filter(&deltas), "Zürich");
	}

	#[test]
	fn keeps_other_text() {
		assert_eq!(filter(&[" a <", "| b", " <|inner"]), " a <| b <|inner");
	}

	#[test]
	fn hides_unfinished_reasoning() {
		assert_eq!(filter(&[START, "We need"]), "");
	}
}
