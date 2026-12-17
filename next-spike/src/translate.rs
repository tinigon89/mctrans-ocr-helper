//! Dịch chữ của một trang bằng model ngôn ngữ chạy tại máy (llama.cpp, qua
//! koharu-llm).
//!
//! Lời nhắc, cách đánh số các ô chữ, schema của câu trả lời và các cách hỏi lại
//! là của bước dịch trong app Koharu (koharu-pipeline `stages/translate`, commit
//! 54e39658, MIT OR Apache-2.0), chép lại gần nguyên văn để helper cho cùng kết
//! quả với app. Khác một chỗ: helper không giữ trạng thái giữa các request, nên
//! lịch sử các trang trước do bên gọi gửi kèm, và đoạn lịch sử đưa cho model
//! được tính lại từ chính danh sách đó (`window`).

use std::io;

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use koharu_llm::{
    KOHARU, PromptError, Size,
    rig::{
        catalog::ModelSpec,
        completion::{
            Effort, GenerationOptions, Message, Reasoning, Usage,
            message::{DocumentSourceKind, Image, ImageMediaType, UserContent},
        },
        driver::DynModel,
        operation::Completion,
        providers::registry::ProviderId,
        structured_output::json_in_text,
    },
};
use serde::{Deserialize, Serialize as _};
use serde_json::{Map, Value, json};

/// Model mặc định của app Koharu.
pub const DEFAULT: &str = "koharu/index-translate-9b";

/// Số token mỗi request được dùng, cả lời nhắc lẫn câu trả lời — như bước dịch
/// của Koharu. Máy thiếu bộ nhớ thì model nhận ít hơn và tự nói ra con số thật.
pub const CONTEXT: u32 = 32_768;

/// Cạnh dài nhất của ảnh trang đưa cho model đọc ảnh.
pub const SIGHT: u32 = 1280;

// ---------------------------------------------------------------------------
// Danh mục model
// ---------------------------------------------------------------------------

/// Một model trong danh mục llama.cpp của koharu-llm.
pub struct Choice {
    pub id: &'static str,
    pub label: &'static str,
    /// Model chỉ được huấn luyện để dịch (Index-Translate, Hy-MT, PLaMo).
    pub translation: bool,
    /// Có bộ đọc ảnh (projector), nên xem được trang khi dịch.
    pub vision: bool,
}

const fn choice(id: &'static str, label: &'static str, translation: bool, vision: bool) -> Choice {
    Choice { id, label, translation, vision }
}

/// Danh mục của koharu-llm ở commit đang ghim (`local/catalog.rs`). Danh mục đó
/// không công khai, nên chép tay; test bên dưới kiểm từng id còn tồn tại. Model
/// chuyên dịch đứng trước, như trong app.
pub const CHOICES: &[Choice] = &[
    choice("index-translate-2b", "Index-Translate 2B", true, true),
    choice("index-translate-9b", "Index-Translate 9B", true, true),
    choice("index-translate-35b-a3b-preview", "Index-Translate 35B A3B Preview", true, true),
    choice("hy-mt3-1.8b", "Hy-MT3 1.8B", true, false),
    choice("hy-mt3-7b", "Hy-MT3 7B", true, false),
    choice("hy-mt3-30b-a3b", "Hy-MT3 30B A3B", true, false),
    choice("plamo-3-translate-0.8b", "PLaMo 3 Translate 0.8B", true, false),
    choice("plamo-3-translate-2b", "PLaMo 3 Translate 2B", true, false),
    choice("plamo-3-translate-8b", "PLaMo 3 Translate 8B", true, false),
    choice("plamo-3-translate-31b", "PLaMo 3 Translate 31B", true, false),
    choice("lfm3-1.7b", "LFM3 1.7B", false, false),
    choice("gemma4-e2b-it", "Gemma 4 E2B Instruct", false, true),
    choice("gemma4-e4b-it", "Gemma 4 E4B Instruct", false, true),
    choice("gemma4-12b-it", "Gemma 4 12B Instruct", false, true),
    choice("gemma4-26b-a4b-it", "Gemma 4 26B A4B Instruct", false, true),
    choice("gemma4-31b-it", "Gemma 4 31B Instruct", false, true),
    choice("gemma4-e2b-uncensored", "Gemma 4 E2B Uncensored", false, true),
    choice("gemma4-e4b-uncensored", "Gemma 4 E4B Uncensored", false, true),
    choice("gemma4-12b-uncensored", "Gemma 4 12B Uncensored", false, true),
    choice("gemma4-26b-a4b-uncensored", "Gemma 4 26B A4B Uncensored", false, true),
    choice("gemma4-31b-uncensored", "Gemma 4 31B Uncensored", false, true),
    choice("qwen3.5-0.8b", "Qwen 3.5 0.8B", false, true),
    choice("qwen3.5-2b", "Qwen 3.5 2B", false, true),
    choice("qwen3.5-4b", "Qwen 3.5 4B", false, true),
    choice("qwen3.5-9b", "Qwen 3.5 9B", false, true),
    choice("qwen3.5-27b", "Qwen 3.5 27B", false, true),
    choice("qwen3.5-35b-a3b", "Qwen 3.5 35B A3B", false, true),
    choice("qwen3.6-27b", "Qwen 3.6 27B", false, true),
    choice("qwen3.6-35b-a3b", "Qwen 3.6 35B A3B", false, true),
    choice("qwen3.8-27b", "Qwen 3.8 27B", false, true),
    choice("qwen4-35b-a3b", "Qwen 4 35B A3B", false, true),
    choice("qwen3.5-2b-uncensored", "Qwen 3.5 2B Uncensored", false, true),
    choice("qwen3.5-4b-uncensored", "Qwen 3.5 4B Uncensored", false, true),
    choice("qwen3.5-9b-uncensored", "Qwen 3.5 9B Uncensored", false, true),
    choice("qwen3.6-27b-uncensored", "Qwen 3.6 27B Uncensored", false, true),
    choice("qwen3.6-35b-a3b-uncensored", "Qwen 3.6 35B A3B Uncensored", false, true),
    choice("qwen3.8-27b-uncensored", "Qwen 3.8 27B Uncensored", false, true),
];

/// Model mà `reference` gọi tên: `koharu/<id>`, có thể kèm mức lượng tử hoá sau
/// dấu hai chấm như app (`koharu/index-translate-9b:Q8_0`). Helper chỉ chạy
/// model tại máy, nên nhà cung cấp khác bị từ chối ở đây.
pub fn find(reference: &str) -> Option<&'static Choice> {
    let id = reference.strip_prefix(KOHARU)?.strip_prefix('/')?;
    let id = id.split_once(':').map_or(id, |(id, _)| id);
    CHOICES.iter().find(|choice| choice.id == id)
}

fn spec(id: &str) -> Option<ModelSpec> {
    Some(ModelSpec::new(ProviderId::declare(KOHARU).ok()?, id))
}

/// `reference` bỏ phần mức lượng tử hoá: `koharu/<id>`.
pub fn base(reference: &str) -> &str {
    reference.split_once(':').map_or(reference, |(base, _)| base)
}

/// Danh sách cho GET /models: mỗi model kèm việc file của nó đã có trong kho
/// chưa (không đụng tới mạng). koharu-llm chỉ coi một model là đã tải khi có cả
/// bộ đọc ảnh của nó, thứ mà helper không tải khi không bật xem ảnh — nên model
/// nào đã từng nạp được (`ready`) cũng tính là đã có.
pub fn listed(ready: &[String]) -> Vec<Value> {
    CHOICES
        .iter()
        .map(|choice| {
            let local = spec(choice.id).and_then(|spec| koharu_llm::local(&spec));
            let quantizations: Vec<Value> = local
                .iter()
                .flat_map(|local| &local.quantizations)
                .map(|it| json!({ "id": it.id, "downloaded": it.downloaded }))
                .collect();
            let id = format!("{KOHARU}/{}", choice.id);
            let downloaded = ready.contains(&id)
                || local
                    .as_ref()
                    .and_then(|local| local.quantizations.first())
                    .is_some_and(|first| first.downloaded);
            json!({
                "id": id,
                "label": choice.label,
                "translation": choice.translation,
                "vision": choice.vision,
                "downloaded": downloaded,
                "languages": local.and_then(|local| local.languages),
                "quantizations": quantizations,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Ngôn ngữ đích
// ---------------------------------------------------------------------------

/// Thẻ ngôn ngữ, tên tiếng Anh theo CLDR (thứ Koharu viết vào lời nhắc), và
/// thẻ mà chat template của PLaMo 3 Translate đọc ở `target_lang`.
const LANGUAGES: &[(&str, &str, &str)] = &[
    ("vi", "Vietnamese", "vi"),
    ("en", "English", "en"),
    ("ja", "Japanese", "ja"),
    ("ko", "Korean", "ko"),
    ("zh", "Simplified Chinese", "zh-hans"),
    ("zh-cn", "Simplified Chinese", "zh-hans"),
    ("zh-sg", "Simplified Chinese", "zh-hans"),
    ("zh-hans", "Simplified Chinese", "zh-hans"),
    ("zh-tw", "Traditional Chinese", "zh-hant"),
    ("zh-hk", "Traditional Chinese", "zh-hant"),
    ("zh-hant", "Traditional Chinese", "zh-hant"),
    ("fr", "French", "fr"),
    ("de", "German", "de"),
    ("es", "Spanish", "es"),
    ("pt", "Portuguese", "pt"),
    ("pt-br", "Brazilian Portuguese", "pt"),
    ("it", "Italian", "it"),
    ("ru", "Russian", "ru"),
    ("uk", "Ukrainian", "uk"),
    ("pl", "Polish", "pl"),
    ("nl", "Dutch", "nl"),
    ("tr", "Turkish", "tr"),
    ("id", "Indonesian", "id"),
    ("ms", "Malay", "ms"),
    ("th", "Thai", "th"),
    ("fil", "Filipino", "fil"),
    ("ar", "Arabic", "ar"),
    ("hi", "Hindi", "hi"),
    ("bn", "Bangla", "bn"),
    ("he", "Hebrew", "he"),
    ("fa", "Persian", "fa"),
    ("cs", "Czech", "cs"),
    ("ro", "Romanian", "ro"),
    ("hu", "Hungarian", "hu"),
    ("el", "Greek", "el"),
    ("sv", "Swedish", "sv"),
    ("da", "Danish", "da"),
    ("fi", "Finnish", "fi"),
    ("no", "Norwegian", "no"),
    ("my", "Burmese", "my"),
    ("km", "Khmer", "km"),
    ("lo", "Lao", "lo"),
];

/// Ngôn ngữ đích của một request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    /// Tên tiếng Anh, viết vào lời nhắc.
    pub name: String,
    /// Thẻ viết thường cho chat template.
    pub lang: String,
}

/// Ngôn ngữ mà `tag` gọi tên (`vi`, `zh-TW`, `pt_BR`…). Thẻ có vùng mà bảng
/// không có riêng thì theo ngôn ngữ gốc (`en-GB` → English). Thẻ lạ thì dùng
/// `name` bên gọi đưa kèm; không có thì thôi — đưa nguyên thẻ vào lời nhắc là
/// để model đoán.
pub fn target(tag: &str, name: Option<&str>) -> Option<Target> {
    let tag = tag.trim().replace('_', "-").to_ascii_lowercase();
    let primary = tag.split('-').next().unwrap_or_default();
    let known = LANGUAGES
        .iter()
        .find(|(known, ..)| *known == tag)
        .or_else(|| LANGUAGES.iter().find(|(known, ..)| *known == primary));
    if let Some((_, name, lang)) = known {
        return Some(Target { name: (*name).to_owned(), lang: (*lang).to_owned() });
    }
    let name = name.map(str::trim).filter(|name| !name.is_empty())?;
    ensure_tag(&tag).then(|| Target { name: name.to_owned(), lang: tag })
}

fn ensure_tag(tag: &str) -> bool {
    !tag.is_empty() && tag.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

/// Mức suy luận trước khi trả lời, một chữ như trong cấu hình của Koharu: rỗng
/// là theo model, `off` là tắt.
pub fn reasoning(word: &str) -> Result<Option<Reasoning>> {
    Ok(Some(match word.trim().to_ascii_lowercase().as_str() {
        "" | "default" => return Ok(None),
        "off" => Reasoning::Off,
        "minimal" => Reasoning::Effort(Effort::Minimal),
        "low" => Reasoning::Effort(Effort::Low),
        "medium" => Reasoning::Effort(Effort::Medium),
        "high" => Reasoning::Effort(Effort::High),
        other => bail!("mức suy luận '{other}' không có (off | minimal | low | medium | high)"),
    }))
}

/// Lời nhắc hệ thống của Koharu, rồi tới chỉ dẫn của người dùng, nguyên văn.
pub fn system(target: &str, instructions: &str) -> String {
    let template = format!(
        "Translate the manga text in each message into {target}. Each message is a page's texts as a JSON object, numbered in reading order: translate only the values, and never alter the structure or the keys. Output only the translated JSON, without any explanation."
    );
    match instructions.trim() {
        "" => template,
        instructions => format!("{template}\n\n{instructions}"),
    }
}

// ---------------------------------------------------------------------------
// Model đã nạp
// ---------------------------------------------------------------------------

/// Một model dịch đang nằm trong bộ nhớ. Bỏ nó đi là luồng giữ model kết thúc
/// và VRAM được trả lại.
pub struct Translator {
    pub reference: String,
    /// Đã nạp kèm bộ đọc ảnh.
    pub images: bool,
    model: DynModel<Completion>,
}

impl Translator {
    /// Nạp `reference`, tải file về trước nếu kho chưa có; bộ đọc ảnh chỉ được
    /// tải và nạp khi `images`.
    pub async fn load(reference: &str, images: bool) -> Result<Self> {
        ensure!(find(reference).is_some(), "model dịch '{reference}' không có");
        let size = Size { sequences: 1, context: CONTEXT, images };
        let model = koharu_llm::connect(reference, size).await?;
        Ok(Self { reference: reference.to_owned(), images, model })
    }

    /// Số token model thật sự nhận được.
    pub fn context(&self) -> Option<u32> {
        self.model.spec().and_then(|spec| spec.input_limit())
    }

    /// Model đã nạp, cho chat tự do (`chat.rs`).
    pub fn model(&self) -> &DynModel<Completion> {
        &self.model
    }

    /// Dịch `texts` sang `target`, sau những trang trước trong `history`.
    pub async fn translate(&self, page: &Page<'_>, history: &[Exchange]) -> Result<Taken> {
        Turn::new(page).take(history, &self.model).await
    }
}

/// Một trang cần dịch.
pub struct Page<'a> {
    pub system: String,
    pub target: Target,
    pub texts: &'a [String],
    /// Ảnh trang, JPEG base64, cho model đọc ảnh.
    pub image: Option<&'a str>,
    pub reasoning: Option<Reasoning>,
}

/// Kết quả của một lượt.
#[derive(Debug)]
pub struct Taken {
    pub translations: Vec<String>,
    pub usage: Usage,
    /// Số trang lịch sử đã gửi kèm.
    pub history: usize,
}

// ---------------------------------------------------------------------------
// Lịch sử
// ---------------------------------------------------------------------------

/// Một trang trước do bên gọi gửi kèm.
#[derive(Deserialize)]
pub struct Earlier {
    pub texts: Vec<String>,
    pub translations: Vec<String>,
}

/// Một lượt hỏi – đáp của lịch sử: chữ của một trang trước và bản dịch của nó,
/// viết đúng như một lượt thật.
pub struct Exchange {
    texts: Vec<String>,
    translations: Vec<String>,
    messages: [Message; 2],
    /// Ước lượng số token của hai tin nhắn.
    tokens: u64,
}

/// Lịch sử từ các trang bên gọi gửi: mỗi trang chỉ giữ những cặp có đủ chữ và
/// bản dịch; trang không còn cặp nào thì bỏ.
pub fn history(earlier: Vec<Earlier>) -> Vec<Exchange> {
    earlier
        .into_iter()
        .filter_map(|page| {
            let (texts, translations): (Vec<_>, Vec<_>) = page
                .texts
                .into_iter()
                .zip(page.translations)
                .filter(|(text, translated)| !text.trim().is_empty() && !translated.trim().is_empty())
                .unzip();
            if texts.is_empty() {
                return None;
            }
            let keys = keys(texts.len());
            let (asked, answered) = (numbered(&keys, &texts), answer(&keys, &translations));
            let tokens = estimate(&asked) + estimate(&answered);
            Some(Exchange {
                texts,
                translations,
                messages: [Message::user(asked), Message::assistant(answered)],
                tokens,
            })
        })
        .collect()
}

/// Ước lượng số token của một tin nhắn, cố ý dư: chữ Hán / kana / Hangul và chữ
/// có dấu tính một token mỗi ký tự, ASCII ba ký tự một token. Ước lượng 4 ký tự
/// một token của rig đếm thiếu tiếng Nhật và tiếng Trung; Koharu chữa bằng số
/// token model báo về ở request trước, thứ mà helper không giữ.
fn estimate(text: &str) -> u64 {
    let (ascii, other) = text.chars().fold((0u64, 0u64), |(ascii, other), c| match c.is_ascii() {
        true => (ascii + 1, other),
        false => (ascii, other + 1),
    });
    8 + ascii.div_ceil(3) + other
}

fn tokens(exchanges: &[Exchange]) -> u64 {
    exchanges.iter().map(|it| it.tokens).sum()
}

/// Chỗ dành riêng và phần lịch sử được giữ lại khi cửa sổ đầy.
#[derive(Clone, Copy)]
struct Budget {
    limit: u64,
    reserve: u64,
    keep: u64,
}

impl Budget {
    fn of(model: &DynModel<Completion>) -> Option<Self> {
        let spec = model.spec()?;
        let limit = u64::from(spec.input_limit()?);
        let settings = koharu_llm::compaction(spec);
        Some(Self {
            limit,
            reserve: settings.reserve_tokens,
            keep: settings.keep_recent_tokens,
        })
    }

    fn full(self, tokens: u64) -> bool {
        tokens > self.limit.saturating_sub(self.reserve)
    }
}

/// Đoạn lịch sử gửi kèm trang đang hỏi (`asked` token, gồm cả lời nhắc hệ
/// thống). Koharu giữ điểm bắt đầu của đoạn này qua các trang và chỉ dời nó khi
/// cửa sổ của model đầy, để llama.cpp dùng lại phần lời nhắc đã đọc ở trang
/// trước. Helper không nhớ gì giữa hai request, nên đi lại từ trang đầu: trang
/// thứ i được hỏi sau `history[from..i]`, đầy thì `from` dời tới chỗ còn vừa
/// `keep`. Hai request liên tiếp của cùng một lượt dịch vì thế ra cùng điểm
/// bắt đầu, miễn là bên gọi gửi lịch sử từ đầu lượt.
fn window(history: &[Exchange], asked: u64, system: u64, budget: Option<Budget>) -> &[Exchange] {
    let Some(budget) = budget else {
        return history;
    };
    let mut from = 0;
    for page in 0..=history.len() {
        // Trang thứ `page` khi được hỏi: chính nó nếu đã nằm trong lịch sử.
        let asked = match history.get(page) {
            Some(exchange) => system + estimate_user(exchange),
            None => asked,
        };
        if budget.full(tokens(&history[from..page]) + asked) {
            from = (from..=page)
                .find(|&start| tokens(&history[start..page]) <= budget.keep)
                .unwrap_or(page);
        }
    }
    &history[from..]
}

/// Ước lượng phần câu hỏi của một lượt lịch sử (không tính câu trả lời).
fn estimate_user(exchange: &Exchange) -> u64 {
    let keys = keys(exchange.texts.len());
    estimate(&numbered(&keys, &exchange.texts))
}

// ---------------------------------------------------------------------------
// Một lượt
// ---------------------------------------------------------------------------

struct Turn<'a> {
    system: &'a str,
    target: &'a str,
    page: String,
    keys: Vec<String>,
    texts: &'a [String],
    image: Option<&'a str>,
    reasoning: Option<Reasoning>,
}

impl<'a> Turn<'a> {
    fn new(page: &'a Page<'_>) -> Self {
        let keys = keys(page.texts.len());
        Self {
            system: &page.system,
            target: &page.target.lang,
            page: numbered(&keys, page.texts),
            keys,
            texts: page.texts,
            image: page.image,
            reasoning: page.reasoning,
        }
    }

    async fn take(self, history: &[Exchange], model: &DynModel<Completion>) -> Result<Taken> {
        let message = self.message(model);
        let system = estimate(self.system);
        let asked = system + estimate(&self.page);
        let window = window(history, asked, system, Budget::of(model));
        let (mut translations, mut usage, mut sent) = self.ask(model, &message, window).await?;
        // Model nhỏ có khi trả lại nguyên câu trả lời của trang trước (Koharu
        // gặp ở Index-Translate 2B); không có câu đó để chép thì nó đọc trang.
        if self.echoes(&translations, window.last()) {
            tracing::info!("câu trả lời lặp lại trang trước; hỏi lại không kèm lịch sử");
            (translations, usage, sent) = self.ask(model, &message, &[]).await?;
        }
        Ok(Taken { translations, usage, history: sent.len() })
    }

    /// Hỏi `message` sau `history`, rồi hỏi lại theo từng cách chữa nếu chưa
    /// có câu trả lời dùng được.
    async fn ask<'h>(
        &self,
        model: &DynModel<Completion>,
        message: &Message,
        history: &'h [Exchange],
    ) -> Result<(Vec<String>, Usage, &'h [Exchange])> {
        let mut options = GenerationOptions::default();
        if let Some(reasoning) = self.reasoning {
            options = options.reasoning(reasoning);
        }
        let builder = koharu_llm::answers(model, schema(&self.keys)?)
            .preamble(self.system)
            .options(options);
        // Model của Koharu nhận ngôn ngữ đích qua `target_lang` của chat
        // template — PLaMo 3 Translate đọc nó.
        let agent = match model.spec().map(|spec| spec.provider.vendor()) {
            Some(KOHARU) => builder.additional_params(json!({"target_lang": self.target})),
            _ => builder,
        }
        .build();
        let request = |exchanges: &[Exchange]| {
            let history = exchanges.iter().flat_map(|it| it.messages.iter().cloned());
            agent.prompt(message.clone()).history(history)
        };
        let mut sent = history;
        let mut answer = request(sent).await;
        let remedies = match &answer {
            Ok(_) => &[],
            Err(error) => remedies(error, model, sent),
        };
        for remedy in remedies {
            tracing::info!(?remedy, "hỏi lại trang");
            answer = match remedy {
                Remedy::Alone => {
                    sent = &[];
                    request(sent).await
                }
                Remedy::Halved => {
                    sent = &sent[sent.len().div_ceil(2)..];
                    request(sent).await
                }
                Remedy::Warmer(temperature) => request(sent).temperature(*temperature).await,
            };
            if answer.is_ok() {
                break;
            }
        }
        let response = answer.map_err(failure)?;
        let translations = answers(&response.output(), &self.keys).map_err(Unusable)?;
        let usage = response
            .completion_calls
            .first()
            .map_or_else(Usage::default, |call| call.usage);
        Ok((translations, usage, sent))
    }

    /// Chữ của trang, đứng sau ảnh trang khi model đọc được ảnh.
    fn message(&self, model: &DynModel<Completion>) -> Message {
        let mut content = Vec::new();
        match self.image {
            Some(image) if model.spec().is_some_and(|spec| spec.input.image) => {
                content.push(UserContent::Image(Image {
                    data: DocumentSourceKind::Base64(image.to_owned()),
                    media_type: Some(ImageMediaType::JPEG),
                    detail: None,
                    native: None,
                }));
            }
            Some(_) => tracing::warn!("model dịch không đọc ảnh; bỏ ảnh trang"),
            None => {}
        }
        content.push(UserContent::text(self.page.clone()));
        Message::from(content)
    }

    /// Bản dịch lặp lại của trang `last`, đúng thứ tự, ở ít nhất hai ô và một
    /// nửa số ô, dù chữ gốc khác.
    fn echoes(&self, translations: &[String], last: Option<&Exchange>) -> bool {
        let Some(last) = last else {
            return false;
        };
        let same = translations
            .iter()
            .zip(&last.translations)
            .filter(|(new, old)| new == old)
            .count();
        last.texts.as_slice() != self.texts && same >= 2 && 2 * same >= translations.len()
    }
}

/// Lỗi của riêng trang này: model từ chối, câu trả lời bị cắt, hay không khớp
/// các ô đã hỏi. Trang khác vẫn dịch được — khác với lỗi mà trang sau cũng sẽ
/// gặp (không nạp được model). Handler trả 422 cho lỗi này.
#[derive(Debug)]
pub struct Unusable(anyhow::Error);

impl std::fmt::Display for Unusable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#}", self.0)
    }
}

impl std::error::Error for Unusable {}

/// Vì sao một trang không có câu trả lời dùng được.
enum Refusal {
    Blocked,
    TooLong,
    CutOff,
    Misfit,
}

impl Refusal {
    fn of(error: &PromptError) -> Option<Self> {
        match error {
            PromptError::Report(report) if report.refusal => Some(Self::Blocked),
            PromptError::Report(report) if report.is_context_overflow() => Some(Self::TooLong),
            // rig gọi câu trả lời bị cắt là một lượt bị huỷ.
            PromptError::Cancelled { .. } => Some(Self::CutOff),
            PromptError::OutputSchemaMismatch { .. } => Some(Self::Misfit),
            _ => None,
        }
    }
}

#[derive(Debug)]
enum Remedy {
    /// Không kèm lịch sử.
    Alone,
    /// Kèm nửa mới hơn của lịch sử.
    Halved,
    /// Ở nhiệt độ cao hơn mặc định của model.
    Warmer(f64),
}

fn remedies(
    error: &PromptError,
    model: &DynModel<Completion>,
    history: &[Exchange],
) -> &'static [Remedy] {
    let spec = model.spec();
    match Refusal::of(error) {
        // Model tại máy giải mã tham lam nên hỏi lại y nguyên sẽ ra y nguyên,
        // ví dụ một câu cứ lặp mãi; Whisper của OpenAI cũng lùi như vậy.
        Some(Refusal::CutOff) if spec.is_some_and(|it| it.provider.vendor() == KOHARU) => {
            &[Remedy::Warmer(0.4), Remedy::Warmer(0.8)]
        }
        _ if history.is_empty() => &[],
        Some(Refusal::Blocked) => &[Remedy::Alone],
        Some(Refusal::TooLong) => &[Remedy::Halved],
        Some(Refusal::CutOff) if spec.is_none_or(|it| it.input_limit().is_none()) => {
            &[Remedy::Halved]
        }
        _ => &[],
    }
}

/// `error`, là lỗi của riêng trang khi model đã từ chối trang đó.
fn failure(error: PromptError) -> anyhow::Error {
    let refused = Refusal::of(&error).is_some();
    let error = match error {
        PromptError::Cancelled { reason, .. } => anyhow!(reason),
        error => error.into(),
    };
    match refused {
        true => Unusable(error).into(),
        false => error,
    }
}

/// Khoá cho từng ô chữ, đánh số từ 1 và thêm số 0 ở đầu cho cùng độ rộng, để
/// sắp theo thứ tự đọc ở mọi nơi sắp khoá của object. Độ rộng dư một chữ số nên
/// khoá nào cũng mở đầu bằng 0: JavaScript đưa khoá đọc được thành số nguyên
/// (`10`) lên đầu object.
pub fn keys(count: usize) -> Vec<String> {
    let width = count.to_string().len() + 1;
    (1..=count).map(|number| format!("{number:0width$}")).collect()
}

/// Trang dưới dạng object JSON `keys` → `texts`, mỗi ô một dòng.
fn numbered(keys: &[String], texts: &[String]) -> String {
    format!("{:#}", object(keys, texts))
}

/// Câu trả lời `translations` viết như model tại máy viết: một dòng, với các
/// dấu ngăn mà grammar của koharu-llm buộc nó dùng — để lịch sử không cho model
/// thấy một câu trả lời trình bày theo kiểu nó không viết được.
fn answer(keys: &[String], translations: &[String]) -> String {
    let mut bytes = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut bytes, Separators);
    object(keys, translations)
        .serialize(&mut serializer)
        .expect("JSON ghi được vào bộ nhớ");
    String::from_utf8(bytes).expect("serde_json viết UTF-8")
}

struct Separators;

impl serde_json::ser::Formatter for Separators {
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        self.begin_object_key(out, first)
    }

    fn begin_object_key<W: ?Sized + io::Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        match first {
            true => Ok(()),
            false => out.write_all(b", "),
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }
}

fn object(keys: &[String], texts: &[String]) -> Value {
    Value::Object(
        keys.iter()
            .cloned()
            .zip(texts.iter().cloned().map(Value::String))
            .collect(),
    )
}

/// Object có một chuỗi cho mỗi khoá, khoá nào cũng bắt buộc.
fn schema(keys: &[String]) -> Result<schemars::Schema> {
    let properties: Map<String, Value> = keys
        .iter()
        .map(|key| (key.clone(), json!({"type": "string"})))
        .collect();
    schemars::Schema::try_from(json!({
        "type": "object",
        "properties": properties,
        "required": keys,
        "additionalProperties": false,
    }))
    .context("schema của câu trả lời không hợp lệ")
}

/// Bản dịch cho từng khoá trong `answer`, vốn phải có đúng các khoá đó, mỗi khoá
/// một chuỗi không rỗng. Model được hỏi qua lời nhắc có thể viết thêm lời dẫn
/// hay rào ```json quanh nó.
fn answers(answer: &str, keys: &[String]) -> Result<Vec<String>> {
    let mut answer: Map<String, Value> =
        json_in_text(answer).context("câu trả lời không phải một object JSON")?;
    let translations = keys
        .iter()
        .map(|key| match answer.remove(key) {
            Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.trim().to_owned()),
            Some(Value::String(_)) => bail!("câu trả lời để trống ô {key}"),
            Some(_) => bail!("câu trả lời cho ô {key} không phải chữ"),
            None => bail!("câu trả lời thiếu ô {key}"),
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(answer.is_empty(), "câu trả lời có ô mà trang không có");
    Ok(translations)
}

#[cfg(test)]
mod tests {
    use koharu_llm::rig::{
        completion::FinishReason,
        test_utils::{MockCompletionModel, MockTurn},
    };

    use super::*;

    fn strings(texts: &[&str]) -> Vec<String> {
        texts.iter().map(|text| (*text).to_owned()).collect()
    }

    fn earlier(texts: &[&str], translations: &[&str]) -> Earlier {
        Earlier { texts: strings(texts), translations: strings(translations) }
    }

    fn page<'a>(texts: &'a [String]) -> Page<'a> {
        Page {
            system: system("Vietnamese", ""),
            target: target("vi", None).expect("tiếng Việt"),
            texts,
            image: None,
            reasoning: None,
        }
    }

    fn local(mock: &MockCompletionModel) -> DynModel<Completion> {
        mock.clone()
            .priced_as(spec("mock").expect("spec"))
            .erase()
    }

    #[test]
    fn every_listed_model_is_in_the_pinned_catalogue_and_the_default_is_listed() {
        for choice in CHOICES {
            let spec = spec(choice.id).expect("spec");
            let local = koharu_llm::local(&spec);
            assert!(local.is_some(), "danh mục của koharu-llm không có {}", choice.id);
            assert!(!local.expect("có").quantizations.is_empty());
        }
        assert!(find(DEFAULT).is_some_and(|choice| choice.translation && choice.vision));
        assert!(find("koharu/index-translate-9b:Q8_0").is_some());
        assert!(find("openai/gpt-5.5").is_none(), "helper chỉ chạy model tại máy");
        assert!(find("index-translate-9b").is_none());
        assert_eq!(listed(&[]).len(), CHOICES.len());
        assert_eq!(base("koharu/index-translate-9b:Q8_0"), "koharu/index-translate-9b");
        // Model đã từng nạp được thì tính là đã có trên máy, dù thiếu bộ đọc ảnh.
        let ready = [DEFAULT.to_owned()];
        let marked: Vec<bool> = listed(&ready)
            .iter()
            .filter(|model| model["id"] == DEFAULT)
            .map(|model| model["downloaded"] == true)
            .collect();
        assert_eq!(marked, [true]);
    }

    #[test]
    fn a_target_is_named_in_english_and_an_unknown_tag_needs_a_name() {
        let vi = target("vi", None).expect("vi");
        assert_eq!((vi.name.as_str(), vi.lang.as_str()), ("Vietnamese", "vi"));
        let tw = target("zh_TW", None).expect("zh-TW");
        assert_eq!((tw.name.as_str(), tw.lang.as_str()), ("Traditional Chinese", "zh-hant"));
        assert_eq!(target("en-GB", None).expect("en-GB").name, "English");
        assert_eq!(target("zh", None).expect("zh").lang, "zh-hans");
        assert!(target("tlh", None).is_none());
        let named = target("tlh", Some("Klingon")).expect("có tên");
        assert_eq!((named.name.as_str(), named.lang.as_str()), ("Klingon", "tlh"));
        assert!(target("", Some("Klingon")).is_none());
    }

    #[test]
    fn the_system_prompt_is_koharus_followed_by_the_users_instructions() {
        let plain = system("Vietnamese", "  ");
        assert!(plain.starts_with("Translate the manga text in each message into Vietnamese."));
        assert!(plain.ends_with("without any explanation."));
        let with = system("Vietnamese", "Giữ nguyên tên riêng.\n");
        assert_eq!(with, format!("{plain}\n\nGiữ nguyên tên riêng."));
    }

    #[test]
    fn keys_sort_in_reading_order_and_none_is_a_whole_number() {
        let mut sorted = keys(12);
        sorted.sort();
        assert_eq!(sorted, keys(12));
        assert_eq!(keys(12)[0], "001");
        assert!(keys(12).iter().all(|key| key.starts_with('0')));
    }

    #[test]
    fn an_answer_must_hold_every_text_and_no_other() {
        let keys = keys(2);
        assert_eq!(
            answers(r#"{"01": " Một ", "02": "Hai"}"#, &keys).expect("đọc được"),
            ["Một", "Hai"]
        );
        assert!(answers(r#"{"01": "Một"}"#, &keys).is_err());
        assert!(answers(r#"{"01": "Một", "02": " "}"#, &keys).is_err());
        assert!(answers(r#"{"01": "Một", "02": "Hai", "03": "Ba"}"#, &keys).is_err());
        assert!(answers("Một, Hai", &keys).is_err());
        let fenced = "```json\n{\"01\": \"Một\", \"02\": \"Hai\"}\n```";
        assert_eq!(answers(fenced, &keys).expect("đọc được"), ["Một", "Hai"]);
    }

    #[test]
    fn the_history_keeps_only_pairs_with_both_sides_and_writes_them_as_a_turn_does() {
        let history = history(vec![
            earlier(&["こんにちは", "  ", "さようなら"], &["Xin chào", "bỏ", ""]),
            earlier(&["", " "], &["a", "b"]),
        ]);
        assert_eq!(history.len(), 1, "trang không còn cặp nào thì bỏ");
        assert_eq!(history[0].texts, ["こんにちは"]);
        let keys = keys(1);
        assert_eq!(numbered(&keys, &history[0].texts), "{\n  \"01\": \"こんにちは\"\n}");
        assert_eq!(answer(&keys, &history[0].translations), r#"{"01": "Xin chào"}"#);
        let two = self::keys(2);
        assert_eq!(answer(&two, &strings(&["a", "b"])), r#"{"01": "a", "02": "b"}"#);
    }

    #[test]
    fn the_window_starts_at_the_same_page_for_the_next_request_and_moves_only_when_full() {
        // Mỗi trang ~58 token hỏi + ~58 token đáp theo ước lượng.
        let pages: Vec<Earlier> = (0..40)
            .map(|page| {
                let text = format!("{page:02}{}", "あ".repeat(40));
                earlier(&[text.as_str()], &[text.as_str()])
            })
            .collect();
        let history = history(pages);
        let each = history[0].tokens;
        let budget = Budget { limit: 20 * each, reserve: 5 * each, keep: 5 * each };

        // Chưa đầy: gửi hết.
        assert_eq!(window(&history[..10], 60, 30, Some(budget)).len(), 10);
        // Không biết giới hạn của model: gửi hết.
        assert_eq!(window(&history, 60, 30, None).len(), history.len());

        // Đầy thì điểm bắt đầu dời một lần, rồi đứng yên cho tới lần đầy sau:
        // hai request liên tiếp chung phần đầu lời nhắc.
        let starts: Vec<usize> = (0..=history.len())
            .map(|sent| sent - window(&history[..sent], 60, 30, Some(budget)).len())
            .collect();
        assert!(starts.windows(2).all(|pair| pair[0] <= pair[1]), "không lùi lại");
        let moves = starts.windows(2).filter(|pair| pair[0] != pair[1]).count();
        assert!((2..=5).contains(&moves), "dời {moves} lần trong 40 trang: {starts:?}");
        for (sent, start) in starts.iter().enumerate() {
            let sent_tokens = tokens(&history[*start..sent]);
            assert!(sent_tokens + 60 <= budget.limit, "trang {sent}: gửi {sent_tokens} token");
        }
    }

    #[tokio::test]
    async fn a_page_is_asked_with_koharus_prompt_and_its_answer_comes_back_in_order() -> Result<()> {
        let mock = MockCompletionModel::from_turns([MockTurn::text(
            r#"{"01": "Xin chào", "02": "Tạm biệt"}"#,
        )]);
        let texts = strings(&["こんにちは", "さようなら"]);
        let history = history(vec![earlier(&["はい"], &["Vâng"])]);
        let taken = Turn::new(&page(&texts)).take(&history, &local(&mock)).await?;
        assert_eq!(taken.translations, ["Xin chào", "Tạm biệt"]);
        assert_eq!(taken.history, 1);

        let requests = mock.requests();
        assert_eq!(requests.len(), 1);
        let sent = serde_json::to_string(&requests[0])?;
        assert!(sent.contains("Translate the manga text in each message into Vietnamese."));
        assert!(sent.contains("はい") && sent.contains("Vâng"), "lịch sử đi kèm");
        assert!(sent.contains("target_lang"), "ngôn ngữ đích cho chat template");
        Ok(())
    }

    #[tokio::test]
    async fn a_local_answer_cut_off_is_asked_for_again_sampled() -> Result<()> {
        let mock = MockCompletionModel::from_turns([
            MockTurn::text(r#"{"01": "Aaaaaa"#).with_finish_reason(FinishReason::Length),
            MockTurn::text(r#"{"01": "Á!"}"#),
        ]);
        let texts = strings(&["ぎゃああ"]);
        let taken = Turn::new(&page(&texts)).take(&[], &local(&mock)).await?;
        assert_eq!(taken.translations, ["Á!"]);
        let temperatures: Vec<_> = mock.requests().iter().map(|asked| asked.temperature).collect();
        assert_eq!(temperatures, [None, Some(0.4)]);
        Ok(())
    }

    #[tokio::test]
    async fn an_answer_that_echoes_the_page_before_is_asked_again_without_the_history() -> Result<()> {
        let mock = MockCompletionModel::from_turns([
            MockTurn::text(r#"{"01": "Một", "02": "Hai"}"#),
            MockTurn::text(r#"{"01": "Ba", "02": "Bốn"}"#),
        ]);
        let texts = strings(&["三", "四"]);
        let history = history(vec![earlier(&["一", "二"], &["Một", "Hai"])]);
        let taken = Turn::new(&page(&texts)).take(&history, &local(&mock)).await?;
        assert_eq!(taken.translations, ["Ba", "Bốn"]);
        assert_eq!(taken.history, 0);
        assert_eq!(mock.requests().len(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn an_answer_that_never_fits_the_page_is_the_pages_own_failure() {
        // Hai lần liền thiếu ô 02: rig hỏi lại một lần rồi thôi.
        let mock = MockCompletionModel::from_turns([
            MockTurn::text(r#"{"01": "Một"}"#),
            MockTurn::text(r#"{"01": "Một"}"#),
        ]);
        let texts = strings(&["一", "二"]);
        let error = Turn::new(&page(&texts))
            .take(&[], &local(&mock))
            .await
            .expect_err("không có câu trả lời dùng được");
        assert!(error.is::<Unusable>(), "{error:#}");
    }

    #[test]
    fn reasoning_is_one_word() {
        assert!(reasoning("").expect("rỗng").is_none());
        assert_eq!(reasoning("off").expect("off"), Some(Reasoning::Off));
        assert_eq!(reasoning("High").expect("high"), Some(Reasoning::Effort(Effort::High)));
        assert!(reasoning("rất nhiều").is_err());
    }
}
