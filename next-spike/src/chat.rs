//! Chat tự do theo chuẩn OpenAI (`POST /v1/chat/completions`) trên các model đa dụng
//! của koharu-llm — để MC-Trans dùng model chạy tại máy cho mọi việc AI của nó (dịch
//! truyện chữ, trích nhân vật, viết…), không chỉ cho bước dịch truyện tranh.
//!
//! Chỉ model đa dụng (`translation == false`) nhận chat: model chuyên dịch được
//! huấn luyện trên một khuôn lời nhắc riêng và trả lời sai mọi thứ khác.

use axum::http::StatusCode;
use futures::StreamExt as _;
use koharu_llm::{
    KOHARU,
    rig::{
        ProviderError,
        completion::{CompletionRequest, FinishReason, GenerationOptions, Message, Reasoning},
        driver::DynModel,
        error::FailureClass,
        operation::Completion,
        streaming::{Item, StreamEvent},
    },
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::translate::{self, Choice};

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    /// Một chữ như `translate::reasoning`; vắng hay rỗng là tắt — model nghĩ
    /// trước khi trả lời làm mỗi chương lâu gấp mấy lần và không dịch tốt hơn.
    #[serde(default)]
    pub reasoning: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: ChatContent,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum ChatContent {
    Text(String),
    Parts(Vec<ChatPart>),
    Empty,
}

impl Default for ChatContent {
    fn default() -> Self {
        Self::Empty
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatPart {
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

impl ChatMessage {
    /// Phần chữ của message; phần không phải chữ (ảnh…) bị bỏ.
    pub fn text(&self) -> String {
        match &self.content {
            ChatContent::Text(text) => text.clone(),
            ChatContent::Parts(parts) => parts
                .iter()
                .filter(|part| part.kind.is_empty() || part.kind == "text")
                .filter_map(|part| part.text.as_deref())
                .collect::<Vec<_>>()
                .join(""),
            ChatContent::Empty => String::new(),
        }
    }
}

#[derive(Debug)]
pub enum ChatError {
    Bad(String),
    TooLong { prompt: Option<u64>, window: Option<u32> },
    /// Bên nhận đã ngắt kết nối giữa chừng.
    Gone,
    Failed(anyhow::Error),
}

impl ChatError {
    /// Mã HTTP và thân lỗi theo dạng của OpenAI, để SDK bên web đọc được.
    pub fn openai_error(&self) -> (StatusCode, Value) {
        let (status, kind, message) = match self {
            Self::Bad(message) => (StatusCode::BAD_REQUEST, "invalid_request_error", message.clone()),
            Self::TooLong { prompt, window } => {
                let mut message = String::from("This request is longer than the model's context window");
                match (prompt, window) {
                    (Some(prompt), Some(window)) => {
                        message.push_str(&format!(": {prompt} tokens, the window is {window}"));
                    }
                    (None, Some(window)) => message.push_str(&format!(" ({window} tokens)")),
                    (Some(prompt), None) => message.push_str(&format!(" ({prompt} tokens)")),
                    (None, None) => {}
                }
                message.push('.');
                (StatusCode::BAD_REQUEST, "context_length_exceeded", message)
            }
            Self::Gone => (StatusCode::BAD_REQUEST, "invalid_request_error", "client disconnected".into()),
            Self::Failed(error) => (StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("{error:#}")),
        };
        (status, json!({ "error": { "message": message, "type": kind } }))
    }
}

/// `koharu/<id>` cho một id trần, như danh sách `/models` viết.
pub fn chat_reference(id: &str) -> String {
    if id.starts_with(&format!("{KOHARU}/")) {
        id.to_owned()
    } else {
        format!("{KOHARU}/{id}")
    }
}

/// Model đa dụng có id (hoặc tham chiếu `koharu/<id>`) này.
pub fn general_model(id: &str) -> Result<&'static Choice, ChatError> {
    let choice = translate::find(&chat_reference(id.trim()))
        .ok_or_else(|| ChatError::Bad(format!("unknown model '{id}'")))?;
    if choice.translation {
        return Err(ChatError::Bad(format!(
            "'{id}' is a translation-only model; pick a general-purpose one"
        )));
    }
    Ok(choice)
}

/// Yêu cầu của rig từ yêu cầu chat: các message `system` gộp làm lời nhắc hệ
/// thống, `user` / `assistant` giữ thứ tự, message cuối phải là của `user`.
pub fn completion_request(req: &ChatRequest) -> Result<CompletionRequest, ChatError> {
    let mut system = Vec::new();
    let mut history = Vec::new();
    for message in &req.messages {
        let text = message.text();
        match message.role.as_str() {
            "system" | "developer" => {
                if !text.trim().is_empty() {
                    system.push(text);
                }
            }
            "user" => history.push(Message::user(text)),
            "assistant" => {
                if !text.is_empty() {
                    history.push(Message::assistant(text));
                }
            }
            other => return Err(ChatError::Bad(format!("unsupported role '{other}'"))),
        }
    }
    // Lịch sử phải kết thúc bằng câu hỏi của người dùng.
    while matches!(history.last(), Some(Message::Assistant { .. })) {
        history.pop();
    }
    if history.is_empty() {
        return Err(ChatError::Bad("no user message".into()));
    }
    let reasoning = translate::reasoning(req.reasoning.as_deref().unwrap_or(""))
        .map_err(|error| ChatError::Bad(format!("{error:#}")))?
        .unwrap_or(Reasoning::Off);
    let mut request = CompletionRequest::from(history)
        .options(GenerationOptions::default().reasoning(reasoning))
        .temperature(req.temperature)
        .max_tokens(req.max_tokens);
    if !system.is_empty() {
        request = request.preamble(system.join("\n\n"));
    }
    Ok(request)
}

pub struct Finished {
    pub text: String,
    pub finish_reason: &'static str,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

pub fn finish_word(reason: Option<FinishReason>) -> &'static str {
    match reason {
        Some(FinishReason::Length) => "length",
        _ => "stop",
    }
}

fn provider_error(error: ProviderError) -> ChatError {
    if error.failure_class() == FailureClass::ContextOverflow {
        ChatError::TooLong { prompt: None, window: Some(translate::CONTEXT) }
    } else {
        ChatError::Failed(anyhow::Error::new(error))
    }
}

/// Hỏi model và đọc câu trả lời từng mẩu: `on_text` nhận từng mẩu chữ (phần
/// suy luận không gửi đi); trả `false` là bên nhận đã đi, việc dừng ở đó.
pub async fn answer(
    model: &DynModel<Completion>,
    request: CompletionRequest,
    mut on_text: impl FnMut(&str) -> bool,
) -> Result<Finished, ChatError> {
    let mut stream = model.stream(request).map_err(provider_error)?;
    let mut text = String::new();
    while let Some(item) = stream.next().await {
        match item.map_err(provider_error)? {
            Item::Event(StreamEvent::Text { text: piece, .. }) => {
                if !on_text(&piece) {
                    return Err(ChatError::Gone);
                }
                text.push_str(&piece);
            }
            _ => {}
        }
    }
    let response = stream.partial();
    Ok(Finished {
        text,
        finish_reason: finish_word(response.finish_reason()),
        prompt_tokens: response.usage.input_tokens,
        completion_tokens: response.usage.output_tokens,
    })
}

fn usage(finished: &Finished) -> Value {
    let total = finished.prompt_tokens.zip(finished.completion_tokens).map(|(a, b)| a + b);
    json!({
        "prompt_tokens": finished.prompt_tokens,
        "completion_tokens": finished.completion_tokens,
        "total_tokens": total,
    })
}

pub fn completion_body(id: &str, created: u64, model: &str, finished: &Finished) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": finished.text },
            "finish_reason": finished.finish_reason,
        }],
        "usage": usage(finished),
    })
}

pub fn chunk_body(
    id: &str,
    created: u64,
    model: &str,
    delta: Option<&str>,
    finish_reason: Option<&str>,
) -> Value {
    let delta = match delta {
        Some(text) => json!({ "content": text }),
        None => json!({}),
    };
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }],
    })
}

#[cfg(test)]
mod tests {
    use futures::FutureExt as _;
    use koharu_llm::rig::{
        catalog::ModelSpec,
        completion::{FinishReason, Reasoning},
        driver::DynModel,
        operation::Completion,
        providers::registry::ProviderId,
        test_utils::{MockCompletionModel, MockStreamEvent},
    };
    use koharu_llm::KOHARU;

    use super::*;

    fn local(mock: &MockCompletionModel) -> DynModel<Completion> {
        let spec = ModelSpec::new(ProviderId::declare(KOHARU).expect("vendor"), "mock");
        mock.clone().priced_as(spec).erase()
    }

    fn request(json: serde_json::Value) -> ChatRequest {
        serde_json::from_value(json).expect("request")
    }

    fn sent_text(request: &CompletionRequest) -> String {
        serde_json::to_string(&request.chat_history).expect("history")
    }

    #[test]
    fn parses_string_and_part_content() {
        let plain = request(json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}));
        let parts = request(json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "data:,"}}
        ]}]}));
        assert_eq!(plain.messages[0].text(), "hi");
        assert_eq!(parts.messages[0].text(), "hi");
        let a = completion_request(&plain).expect("plain");
        let b = completion_request(&parts).expect("parts");
        assert_eq!(sent_text(&a), sent_text(&b));
    }

    #[test]
    fn system_messages_become_preamble() {
        let built = completion_request(&request(json!({"model": "m", "messages": [
            {"role": "system", "content": "Rule one."},
            {"role": "system", "content": "Rule two."},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"}
        ]})))
        .expect("request");
        assert_eq!(built.system_instructions(), Some("Rule one.\n\nRule two."));
        let sent = sent_text(&built);
        let first = sent.find("first").expect("first");
        let reply = sent.find("reply").expect("reply");
        let second = sent.find("second").expect("second");
        assert!(first < reply && reply < second, "{sent}");
        assert!(sent.ends_with("]") && sent.rfind("second") > sent.rfind("reply"));
    }

    #[test]
    fn a_request_without_a_user_message_is_refused() {
        let error = completion_request(&request(json!({"model": "m", "messages": [
            {"role": "system", "content": "Rule."}
        ]})))
        .expect_err("no prompt");
        assert!(matches!(error, ChatError::Bad(_)));
    }

    #[test]
    fn rejects_translation_model() {
        assert!(matches!(general_model("koharu/index-translate-9b"), Err(ChatError::Bad(_))));
        assert!(matches!(general_model("index-translate-9b"), Err(ChatError::Bad(_))));
    }

    #[test]
    fn rejects_unknown_model() {
        assert!(matches!(general_model("nope"), Err(ChatError::Bad(_))));
        assert!(matches!(general_model("openai/gpt-5"), Err(ChatError::Bad(_))));
    }

    #[test]
    fn accepts_general_model_by_reference_or_id() {
        assert_eq!(general_model("koharu/gemma4-e4b-uncensored").expect("ref").id, "gemma4-e4b-uncensored");
        assert_eq!(general_model("gemma4-e4b-uncensored").expect("id").id, "gemma4-e4b-uncensored");
        assert_eq!(chat_reference("gemma4-e4b-uncensored"), "koharu/gemma4-e4b-uncensored");
        assert_eq!(chat_reference("koharu/gemma4-e4b-uncensored"), "koharu/gemma4-e4b-uncensored");
        assert!(crate::translate::find(&chat_reference("gemma4-e4b-uncensored")).is_some());
    }

    #[test]
    fn reasoning_defaults_off_and_options_apply() {
        let built = completion_request(&request(json!({"model": "m", "temperature": 0.3, "max_tokens": 500,
            "messages": [{"role": "user", "content": "x"}]})))
        .expect("request");
        assert_eq!(built.options.reasoning, Some(Reasoning::Off));
        assert_eq!(built.temperature, Some(0.3));
        assert_eq!(built.max_tokens, Some(500));
        let high = completion_request(&request(json!({"model": "m", "reasoning": "high",
            "messages": [{"role": "user", "content": "x"}]})))
        .expect("high");
        assert_ne!(high.options.reasoning, Some(Reasoning::Off));
        assert!(matches!(
            completion_request(&request(json!({"model": "m", "reasoning": "lots",
                "messages": [{"role": "user", "content": "x"}]}))),
            Err(ChatError::Bad(_))
        ));
    }

    #[tokio::test]
    async fn answer_joins_text_and_skips_reasoning() {
        let mock = MockCompletionModel::from_stream_turns([vec![
            MockStreamEvent::reasoning_delta("think"),
            MockStreamEvent::text("Xin "),
            MockStreamEvent::text("chào"),
            MockStreamEvent::final_response_with_default_usage(),
        ]]);
        let built = completion_request(&request(json!({"model": "m",
            "messages": [{"role": "user", "content": "你好"}]})))
        .expect("request");
        let mut seen = Vec::new();
        let finished = answer(&local(&mock), built, |piece| {
            seen.push(piece.to_owned());
            true
        })
        .await
        .expect("answer");
        assert_eq!(finished.text, "Xin chào");
        assert_eq!(seen.concat(), "Xin chào");
        assert!(seen.iter().all(|piece| !piece.contains("think")));
        assert_eq!(finished.finish_reason, "stop");
    }

    #[test]
    fn answer_reports_length() {
        assert_eq!(finish_word(Some(FinishReason::Length)), "length");
        assert_eq!(finish_word(Some(FinishReason::Stop)), "stop");
        assert_eq!(finish_word(None), "stop");
    }

    #[test]
    fn answer_stops_when_receiver_gone() {
        let mock = MockCompletionModel::from_stream_turns([vec![
            MockStreamEvent::text("a"),
            MockStreamEvent::text("b"),
            MockStreamEvent::final_response_with_default_usage(),
        ]]);
        let built = completion_request(&request(json!({"model": "m",
            "messages": [{"role": "user", "content": "x"}]})))
        .expect("request");
        let result = answer(&local(&mock), built, |_| false).now_or_never().expect("ready");
        assert!(matches!(result, Err(ChatError::Gone)));
    }

    #[test]
    fn chunk_and_completion_shape() {
        let chunk = chunk_body("id", 1, "koharu/m", Some("a"), None);
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["choices"][0]["delta"]["content"], "a");
        assert!(chunk["choices"][0]["finish_reason"].is_null());
        let end = chunk_body("id", 1, "koharu/m", None, Some("stop"));
        assert_eq!(end["choices"][0]["delta"], json!({}));
        assert_eq!(end["choices"][0]["finish_reason"], "stop");
        let done = completion_body("id", 1, "koharu/m", &Finished {
            text: "xin chào".into(),
            finish_reason: "length",
            prompt_tokens: Some(3),
            completion_tokens: Some(4),
        });
        assert_eq!(done["object"], "chat.completion");
        assert_eq!(done["choices"][0]["message"]["role"], "assistant");
        assert_eq!(done["choices"][0]["message"]["content"], "xin chào");
        assert_eq!(done["choices"][0]["finish_reason"], "length");
        assert_eq!(done["usage"]["total_tokens"], 7);
    }

    #[test]
    fn errors_are_openai_shaped() {
        let (status, body) = ChatError::Bad("no".into()).openai_error();
        assert_eq!(status.as_u16(), 400);
        assert_eq!(body["error"]["message"], "no");
        let (status, body) = ChatError::TooLong { prompt: Some(40000), window: Some(32768) }.openai_error();
        assert_eq!(status.as_u16(), 400);
        let message = body["error"]["message"].as_str().expect("message");
        assert!(message.contains("40000") && message.contains("32768"), "{message}");
    }
}
