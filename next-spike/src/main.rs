//! MC-Trans OCR helper trên koharu mới (libtorch) — bản phát hành từ 0.2.0, thay
//! cho helper Candle 0.1.x ở thư mục cha.
//!
//! Các model đã chọn được lưu vào `config.json` cạnh file exe, để lần chạy sau (và
//! MC-Trans, vốn không gửi tên model) dùng lại.
//!
//! Cùng định dạng trả về với helper 0.1.x:
//!   GET  /                -> trang cài đặt + thử (chọn model, chạy thử một trang)
//!   GET  /health          -> { ok, name, version, device, … }
//!   GET  /config, POST /config -> { ocr, inpainter, prompt, flat, grow, textThreshold, … } (lưu vào config.json)
//!   POST /store           { path } -> thư mục kho cho lần chạy sau (rỗng = mặc định); chỉ
//!       trang cài đặt của helper gọi được. POST /config không đổi được trường `store`.
//!   GET  /models          -> các model chọn được, như trang Settings của app Koharu
//!       kèm `colorize`: các bộ model tô màu, bộ nào máy này chạy nổi, còn thiếu bao nhiêu byte
//!   POST /ocr-page        (file[, inpaint, direction, skipSfx, ocr, inpainter, prompt, flat, grow, textThreshold]) -> { boxes, cleanedImage? }
//!   POST /detect          (file[, direction, skipSfx, textThreshold])     -> { boxes, mask }
//!       box của chữ trong bong bóng có thêm `room` + `balloon`: chỗ đặt bản dịch (`room.rs`)
//!   POST /ocr             (file, boxes[, ocr])                            -> { boxes }
//!   POST /inpaint         (file[, inpainter, prompt, grow, textThreshold]) -> { cleanedImage }
//!   POST /inpaint-region  (file, boxes[, inpainter, prompt, grow])        -> { cleanedImage }
//!   POST /colorize        (file[, size, denoise])                         -> { colorizedImage }
//!       `engine` chọn bộ model: manga-v2 (mặc định) | qwen-image | panelpainter | panelpainter-aio
//!       (`engines.rs`); ba bộ sau là model sinh ảnh, nhận thêm reference, prompt, seed, merge;
//!       `job` đặt tên cho lượt để huỷ nó
//!   POST /colorize/cancel [?job=…]                                        -> { cancelled }
//!       dừng lượt tô đang chờ / đang chạy (`jobs.rs`); lượt bị dừng trả 409 "cancelled"
//!   POST /translate       (texts[, target, history, …])                   -> { translations }
//!   GET  /update-check, POST /update, POST /restart — xem `update.rs`
//!
//! Model: Koharu Layout HighRes (dò chữ + tiếng động + mặt nạ glyph + bong bóng
//! + khung, một model); OCR chọn trong Hayai (ja/zh/ko/en) / manga-ocr-ar (ja) /
//! Baberu (ja); xoá chữ chọn trong LaMa / FLUX.3 Klein / Qwen-Image 2.1 Turbo /
//! Qwen-Image 2.1 Uncensored / Ideogram 4.6 dev. Xoá chữ theo cách của app
//! Koharu — xem `cleanup/mod.rs`. Dịch bằng model ngôn ngữ tại máy (llama.cpp),
//! theo bước dịch của app Koharu — xem `translate.rs`.
//!
//! Máy không có GPU nào koharu dùng được thì helper chạy bằng CPU (`cpu.rs`): dò,
//! đọc, xoá chữ bằng LaMa; không dịch. Mọi lượt tải in tiến trình ra log
//! (`progress.rs`).

mod chat;
mod cleanup;
mod colorize;
mod cpu;
mod cutout;
mod engines;
mod jobs;
mod panel;
mod progress;
mod recolor;
mod room;
mod translate;
mod update;

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Instant,
};

use anyhow::Context;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, Query, State},
    http::{HeaderMap, HeaderValue, Request, StatusCode, header},
    middleware::{self, Next},
    response::{
        Html, IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use base64::Engine as _;
use image::{DynamicImage, GrayImage, Rgb, RgbImage, imageops};
use koharu_ml::{
    baberu_ocr::BaberuOcr,
    flux3_klein::{self, Flux3Klein},
    hayai_ocr::HayaiOcr,
    ideogram4_6::{self, Ideogram46},
    koharu_layout_highres::{Kind, KoharuLayoutHighres, Layout, Mask, Options},
    lama::{self, Lama},
    manga_ocr_ar::MangaOcrAr,
    qwen_image::{self, QwenImage},
    qwen_image_uncensored::{self, QwenImageUncensored},
};
use koharu_runtime::{Backend, Device};
use kurbo::{Affine, BezPath};
use serde::{Deserialize, Serialize};
use tower_http::cors::CorsLayer;

/// Cổng MC-Trans gọi mặc định. `MCTRANS_HELPER_BIND` đổi cổng, để chạy một bản
/// thứ hai cạnh bản đang dùng.
const BIND: &str = "127.0.0.1:7842";

// File của phần tô màu, tải ở lần gọi /colorize đầu tiên. `ort` chạy kiểu
// `load-dynamic`, nên ONNX Runtime bản DirectML (onnxruntime.dll 1.22.x) và
// DirectML.dll cũng là dữ liệu tải về: DirectML chạy trên mọi GPU DX12, không
// phải khớp phiên bản CUDA / cuDNN.
const COLORIZE_BASE: &str = "https://huggingface.co/Tinigon/manga-colorizer-onnx/resolve/main";
const COLORIZER_FILE: &str = "colorizer.onnx";
const DENOISER_FILE: &str = "denoiser.onnx"; // FFDNet, bước lọc nhiễu tuỳ chọn
const ORT_DLL_FILE: &str = "onnxruntime.dll";
const DIRECTML_DLL_FILE: &str = "DirectML.dll";
/// Hai phiên tô màu bị bỏ sau ngần này giây không dùng: vùng nhớ của ONNX Runtime
/// DirectML giữ VRAM ở mức cao nhất từng dùng cho tới khi phiên bị huỷ.
const COLORIZE_IDLE_SECS: u64 = 90;

const TEST_HTML: &str = include_str!("test.html");

// ---------------------------------------------------------------------------
// Trạng thái
// ---------------------------------------------------------------------------

/// Bộ đọc chữ. Hayai là mặc định vì là bộ duy nhất đọc cả Trung / Hàn / Anh;
/// hai bộ còn lại chỉ đọc tiếng Nhật.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OcrKind {
    Hayai,
    MangaAr,
    Baberu,
}

impl OcrKind {
    fn parse(name: &str) -> Option<Self> {
        match name.trim() {
            "hayai" => Some(Self::Hayai),
            "manga-ocr-ar" => Some(Self::MangaAr),
            "baberu" => Some(Self::Baberu),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Hayai => "hayai",
            Self::MangaAr => "manga-ocr-ar",
            Self::Baberu => "baberu",
        }
    }
}

/// Model xoá chữ, cùng danh sách và cùng id với app Koharu. LaMa chỉ vẽ lại
/// dưới mặt nạ; bốn model còn lại là model sinh ảnh: vẽ lại cả cửa sổ theo
/// `prompt`, nặng hơn nhiều (vài GB tải về, vài giây mỗi cửa sổ).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InpaintKind {
    Lama,
    Flux3Klein,
    QwenImage,
    QwenImageUncensored,
    Ideogram46,
}

impl InpaintKind {
    const ALL: [Self; 5] = [
        Self::Lama,
        Self::Flux3Klein,
        Self::QwenImage,
        Self::QwenImageUncensored,
        Self::Ideogram46,
    ];

    fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name.trim())
    }

    fn name(self) -> &'static str {
        match self {
            Self::Lama => "lama",
            Self::Flux3Klein => "flux3-klein",
            Self::QwenImage => "qwen-image",
            Self::QwenImageUncensored => "qwen-image-uncensored",
            Self::Ideogram46 => "ideogram-4.6",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Lama => "LaMa",
            Self::Flux3Klein => "FLUX.3 Klein",
            Self::QwenImage => "Qwen-Image 2.1 Turbo",
            Self::QwenImageUncensored => "Qwen-Image 2.1 Uncensored",
            Self::Ideogram46 => "Ideogram 4.6 dev",
        }
    }

    fn generative(self) -> bool {
        self != Self::Lama
    }

    /// Cạnh dài nhất của một cửa sổ model vẽ lại trong một lượt. Quá cỡ đó LaMa
    /// tự cắt quanh từng vùng mặt nạ và chạy mỗi vùng một lần.
    fn pass(self) -> u32 {
        match self {
            Self::Lama => lama::WHOLE,
            _ => u32::MAX,
        }
    }
}

/// Một model xoá chữ đã nạp. Cách gọi từng model chép từ
/// koharu-pipeline `stages/inpaint/model.rs`.
enum Inpainter {
    Lama(Lama),
    Flux3Klein(Flux3Klein),
    QwenImage(QwenImage),
    QwenImageUncensored(QwenImageUncensored),
    Ideogram46(Ideogram46),
}

impl Inpainter {
    async fn load(kind: InpaintKind, device: &'static Device) -> anyhow::Result<Self> {
        Ok(match kind {
            InpaintKind::Lama => Self::Lama(Lama::load(device).await?),
            InpaintKind::Flux3Klein => Self::Flux3Klein(Flux3Klein::load(device).await?),
            InpaintKind::QwenImage => Self::QwenImage(QwenImage::load(device).await?),
            InpaintKind::QwenImageUncensored => {
                Self::QwenImageUncensored(QwenImageUncensored::load(device).await?)
            }
            InpaintKind::Ideogram46 => Self::Ideogram46(Ideogram46::load(device).await?),
        })
    }

    fn kind(&self) -> InpaintKind {
        match self {
            Self::Lama(_) => InpaintKind::Lama,
            Self::Flux3Klein(_) => InpaintKind::Flux3Klein,
            Self::QwenImage(_) => InpaintKind::QwenImage,
            Self::QwenImageUncensored(_) => InpaintKind::QwenImageUncensored,
            Self::Ideogram46(_) => InpaintKind::Ideogram46,
        }
    }

    /// Ảnh model sinh ra theo `prompt` từ các ảnh điều kiện `images` (ảnh cần sửa đứng
    /// cuối: tỉ lệ khung của ảnh sinh theo nó), trong lưới `side` pixel một cạnh.
    /// Chỉ model sửa ảnh theo lời nhắc nhận nhiều ảnh điều kiện mới làm được.
    fn edit(&self, prompt: &str, images: &[DynamicImage], side: u32) -> anyhow::Result<RgbImage> {
        match self {
            Self::QwenImage(model) => {
                let options = qwen_image::Options {
                    output_resolution: side,
                    ..qwen_image::Options::default()
                };
                let edited = model
                    .generate(prompt, images, &options)?
                    .into_iter()
                    .next()
                    .context("Qwen-Image 2.1 Turbo không trả về ảnh nào")?;
                Ok(DynamicImage::ImageRgba8(edited).into_rgb8())
            }
            Self::QwenImageUncensored(model) => {
                let options = qwen_image_uncensored::Options {
                    output_resolution: side,
                    ..qwen_image_uncensored::Options::default()
                };
                let edited = model
                    .generate(prompt, images, &options)?
                    .into_iter()
                    .next()
                    .context("Qwen-Image 2.1 Uncensored không trả về ảnh nào")?;
                Ok(DynamicImage::ImageRgba8(edited).into_rgb8())
            }
            other => anyhow::bail!("{} không tô màu được", other.kind().label()),
        }
    }

    /// `image` vẽ lại ở chỗ `mask` bật. Model sinh ảnh tự tìm chữ theo `prompt`,
    /// không nhận mặt nạ, và vẽ trên lưới riêng của nó (tối đa một megapixel).
    fn redraw(&self, image: &RgbImage, mask: &GrayImage, prompt: &str) -> anyhow::Result<RgbImage> {
        let reference = || [DynamicImage::ImageRgb8(image.clone())];
        let side = (f64::from(image.width()) * f64::from(image.height())).sqrt();
        match self {
            Self::Lama(model) => model.inference(&reference()[0], mask),
            Self::Flux3Klein(model) => model
                .generate(&reference(), prompt, &flux3_klein::GenerateOptions::default())?
                .into_iter()
                .next()
                .context("FLUX.3 Klein không trả về ảnh nào"),
            Self::QwenImage(model) => {
                let options = qwen_image::Options {
                    output_resolution: side.min(1024.0).round() as u32,
                    ..qwen_image::Options::default()
                };
                let edited = model
                    .generate(prompt, &reference(), &options)?
                    .into_iter()
                    .next()
                    .context("Qwen-Image 2.1 Turbo không trả về ảnh nào")?;
                Ok(DynamicImage::ImageRgba8(edited).into_rgb8())
            }
            Self::QwenImageUncensored(model) => {
                let options = qwen_image_uncensored::Options {
                    output_resolution: side.min(1024.0).round() as u32,
                    ..qwen_image_uncensored::Options::default()
                };
                let edited = model
                    .generate(prompt, &reference(), &options)?
                    .into_iter()
                    .next()
                    .context("Qwen-Image 2.1 Uncensored không trả về ảnh nào")?;
                Ok(DynamicImage::ImageRgba8(edited).into_rgb8())
            }
            Self::Ideogram46(model) => model.generate(
                prompt,
                &reference(),
                &ideogram4_6::Options {
                    max_reference_pixels: 1024 * 1024,
                    ..ideogram4_6::Options::default()
                },
            ),
        }
    }
}

/// Model dò luôn có sẵn; các model còn lại nạp ở lần dùng đầu tiên (lần đó
/// gồm cả thời gian tải trọng số về). Chỉ giữ MỘT model xoá chữ: đổi model thì
/// bỏ model cũ trước khi nạp model mới, vì model sinh ảnh chiếm gần hết VRAM.
/// Model dịch cũng chỉ một, và không nằm cùng lúc với model xoá chữ sinh ảnh.
struct Models {
    layout: KoharuLayoutHighres,
    hayai: Option<HayaiOcr>,
    manga: Option<MangaOcrAr>,
    baberu: Option<BaberuOcr>,
    inpainter: Option<Inpainter>,
    translator: Option<translate::Translator>,
    /// Tô màu (ONNX Runtime + DirectML), nạp ở lần gọi /colorize đầu tiên.
    colorizer: Option<ort::session::Session>,
    denoiser: Option<ort::session::Session>,
    /// Tách nhân vật khỏi nền (ToonOut, `cutout.rs`), nạp ở lần gọi /cutout đầu tiên;
    /// bỏ cùng lúc với hai phiên tô màu khi lâu không dùng.
    cutout: Option<ort::session::Session>,
    /// Tô màu bằng Qwen-Image-Edit + LoRA PanelPainter (`panel.rs`). Chiếm gần hết
    /// VRAM như model xoá chữ sinh ảnh, nên không nằm cùng lúc với nó hay model dịch.
    painter: Option<panel::Painter>,
}

/// Lời nhắc mặc định cho model sinh ảnh — của app Koharu.
const PROMPT: &str = "Remove all the text, including dialogue, sound effects, and handwritten notes.\nLeave speech bubbles empty and keep everything else exactly the same.";

/// Ngưỡng dò chữ mặc định — mức model dò khuyến nghị (config.json của nó).
const TEXT_THRESHOLD: f32 = 0.25;
/// Khoảng ngưỡng nhận được. Dưới 0.05 thì gần như mọi vệt mực đều thành "chữ".
const TEXT_THRESHOLD_RANGE: std::ops::RangeInclusive<f32> = 0.05..=0.9;

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct Settings {
    /// "hayai" | "manga-ocr-ar" | "baberu" — dùng khi request không gửi `ocr`
    /// (MC-Trans không gửi).
    ocr: String,
    /// Model xoá chữ — id trong `InpaintKind` ("lama", "flux3-klein", …).
    inpainter: String,
    /// Lời nhắc cho model sinh ảnh; LaMa không dùng.
    prompt: String,
    /// Tô giấy trơn / dải chuyển màu mà không cần model, như Koharu. Tắt thì
    /// khối nào cũng tới model.
    flat: bool,
    /// Mặt nạ xoá chữ nới ra bao nhiêu pixel quanh nét chữ. 3 là mặc định
    /// của koharu.
    grow: u8,
    /// Điểm thấp nhất để một khối CHỮ được giữ (0.05–0.9). Hạ xuống thì bắt
    /// thêm chữ nhỏ, chữ viết tay, và cũng thêm khối nhầm.
    text_threshold: f32,
    /// Model dịch, `koharu/<id>` như trong app Koharu.
    translator: String,
    /// Ngôn ngữ đích khi request không gửi `target` (thẻ như `vi`, `zh-TW`).
    target: String,
    /// Chỉ dẫn thêm cho model dịch, nối sau lời nhắc của Koharu; request gửi
    /// `instructions` thì dùng cái của request.
    instructions: String,
    /// Cho model dịch xem ảnh trang cùng với chữ (model có bộ đọc ảnh).
    vision: bool,
    /// Mức suy luận của model dịch: rỗng là theo model, hoặc off | minimal |
    /// low | medium | high.
    reasoning: String,
    /// Độ phân giải tô màu của các bộ PanelPainter khi request không gửi `resolution`:
    /// `standard` | `high`. MC-Trans gửi trường đó khi người dùng chọn ở app, và nó thắng.
    colorize_resolution: String,
    /// Thư mục kho: nơi thư viện GPU và mọi model được tải về. Rỗng là chỗ mặc
    /// định (`store` cạnh file exe). Chỉ POST /store đổi được nó, và helper chỉ
    /// dùng thư mục mới từ lần chạy sau.
    store: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ocr: OcrKind::Hayai.name().into(),
            inpainter: InpaintKind::Lama.name().into(),
            prompt: PROMPT.into(),
            flat: true,
            grow: 3,
            text_threshold: TEXT_THRESHOLD,
            translator: translate::DEFAULT.into(),
            target: "vi".into(),
            instructions: String::new(),
            vision: false,
            reasoning: String::new(),
            colorize_resolution: panel::Resolution::Standard.name().into(),
            store: String::new(),
        }
    }
}

impl Settings {
    /// Tên model nào không còn (file cấu hình của bản khác, sửa tay sai) thì về
    /// mặc định, thay vì để request nào cũng lỗi.
    fn checked(mut self) -> Self {
        let default = Self::default();
        if OcrKind::parse(&self.ocr).is_none() {
            self.ocr = default.ocr;
        }
        if InpaintKind::parse(&self.inpainter).is_none() {
            self.inpainter = default.inpainter;
        }
        if translate::find(&self.translator).is_none() {
            self.translator = default.translator;
        }
        if translate::target(&self.target, None).is_none() {
            self.target = default.target;
        }
        if translate::reasoning(&self.reasoning).is_err() {
            self.reasoning = default.reasoning;
        }
        if !TEXT_THRESHOLD_RANGE.contains(&self.text_threshold) {
            self.text_threshold = default.text_threshold;
        }
        if panel::Resolution::parse(&self.colorize_resolution).is_none() {
            self.colorize_resolution = default.colorize_resolution;
        }
        self
    }

    /// Cấu hình đã lưu ở `path`; chưa có file, hoặc file hỏng, thì mặc định.
    fn load(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(text) => match serde_json::from_str::<Self>(&text) {
                Ok(settings) => settings.checked(),
                Err(error) => {
                    tracing::warn!("{} không đọc được ({error}); dùng mặc định", path.display());
                    Self::default()
                }
            },
            Err(_) => Self::default(),
        }
    }

    fn save(&self, path: &Path) -> anyhow::Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("không ghi được {}", path.display()))
    }
}

/// `config.json` cạnh file exe — cùng chỗ với thư mục `store` của koharu.
fn config_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_owned))
        .unwrap_or_default()
        .join("config.json")
}

/// `translators.json` cạnh `config.json`: các model dịch đã từng nạp được trên
/// máy này, để GET /models nói đúng model nào không còn phải tải.
fn ready_path() -> PathBuf {
    config_path().with_file_name("translators.json")
}

fn ready_translators(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

fn mark_ready(path: &Path, reference: &str) {
    let mut ready = ready_translators(path);
    let base = translate::base(reference).to_owned();
    if ready.contains(&base) {
        return;
    }
    ready.push(base);
    let written = serde_json::to_string_pretty(&ready)
        .map_err(anyhow::Error::from)
        .and_then(|text| Ok(std::fs::write(path, text)?));
    if let Err(error) = written {
        tracing::warn!("không ghi được {}: {error:#}", path.display());
    }
}

// ---------------------------------------------------------------------------
// Thư mục kho
// ---------------------------------------------------------------------------

/// Lý do thư mục kho trong cấu hình không dùng được ở lần chạy này (helper đang
/// dùng chỗ mặc định thay cho nó). Trang cài đặt hiện dòng này.
static STORE_ERROR: OnceLock<String> = OnceLock::new();

/// Đường dẫn người dùng nhập cho thư mục kho: `None` là chỗ mặc định. Bỏ khoảng
/// trắng và cặp dấu nháy quanh nó ("Copy as path" của Explorer kèm dấu nháy).
/// Đường dẫn tương đối bị từ chối: nó sẽ tính từ thư mục helper đang đứng, thứ
/// thay đổi theo cách chạy.
fn store_folder(text: &str) -> Result<Option<PathBuf>, String> {
    let text = text.trim();
    let text = text
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .unwrap_or(text)
        .trim();
    if text.is_empty() {
        return Ok(None);
    }
    let folder = PathBuf::from(text);
    if !folder.is_absolute() {
        return Err(format!(
            "'{text}' không phải đường dẫn đầy đủ (ví dụ D:\\mctrans-models)"
        ));
    }
    Ok(Some(folder))
}

/// Tạo `folder` nếu chưa có và thử ghi một file vào đó.
fn writable(folder: &Path) -> Result<(), String> {
    std::fs::create_dir_all(folder)
        .map_err(|error| format!("không tạo được {}: {error}", folder.display()))?;
    let probe = folder.join(format!(".mctrans-helper-{}", nanoid::nanoid!(8)));
    std::fs::write(&probe, b"")
        .map_err(|error| format!("không ghi được vào {}: {error}", folder.display()))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

/// Đặt kho theo cấu hình. Phải chạy trước mọi lời gọi vào koharu: đường dẫn kho
/// được chốt ở lần đầu nó được dùng. Thư mục không dùng được (ổ đã tháo, hết
/// quyền ghi) thì dùng chỗ mặc định và ghi lại lý do — helper vẫn phải chạy được
/// để người dùng mở trang cài đặt mà sửa.
fn place_store(settings: &Settings) {
    let problem = match store_folder(&settings.store) {
        Ok(None) => None,
        Ok(Some(folder)) => match writable(&folder) {
            Ok(()) => {
                koharu_runtime::set_store(folder);
                None
            }
            Err(error) => Some(error),
        },
        Err(error) => Some(error),
    };
    if let Some(problem) = problem {
        tracing::warn!(
            "thư mục model đã đặt không dùng được ({problem}); dùng {}",
            koharu_runtime::default_store().display()
        );
        let _ = STORE_ERROR.set(problem);
    }
    tracing::info!("thư mục model: {}", koharu_runtime::store().display());
}

/// Thư mục kho cho trang cài đặt: `path` đang dùng, `saved` trong cấu hình (rỗng
/// là mặc định), `pending` khi hai cái khác nhau — tức cần khởi động lại.
fn store_status(settings: &Settings) -> serde_json::Value {
    let current = koharu_runtime::store();
    let wanted = match store_folder(&settings.store) {
        Ok(Some(folder)) => folder,
        _ => koharu_runtime::default_store(),
    };
    serde_json::json!({
        "path": current.display().to_string(),
        "saved": settings.store,
        "default": koharu_runtime::default_store().display().to_string(),
        "pending": wanted != current,
        "error": STORE_ERROR.get(),
    })
}

/// Request có tới từ chính trang cài đặt của helper không. Mọi trang web đều gọi
/// được helper (CORS mở cho MC-Trans), nhưng đổi thư mục kho là đổi nơi helper
/// ghi và dọn file trên máy: chỉ trang của nó — cùng origin, địa chỉ loopback —
/// hoặc một chương trình trên máy (không gửi `Origin`) mới được làm.
/// So `Origin` với `Host` chứ không tin riêng `Host`: một trang lạ trỏ tên miền
/// của nó về 127.0.0.1 (DNS rebinding) có `Host` khớp nhưng không phải loopback.
fn own_page(origin: Option<&str>, host: Option<&str>) -> bool {
    let Some(origin) = origin else {
        return true;
    };
    let Some(host) = host else {
        return false;
    };
    if origin != format!("http://{host}") {
        return false;
    }
    let name = match host.strip_prefix('[') {
        // IPv6: "[::1]:7842".
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => host.rsplit_once(':').map_or(host, |(name, _port)| name),
    };
    matches!(name, "127.0.0.1" | "localhost" | "::1")
}

#[derive(Clone)]
struct AppState {
    device: &'static Device,
    models: Arc<Mutex<Models>>,
    settings: Arc<Mutex<Settings>>,
    runtime: tokio::runtime::Handle,
    /// Lần gọi /colorize gần nhất — để bỏ hai phiên tô màu khi không dùng nữa.
    colorize_last: Arc<Mutex<Instant>>,
    /// Các lượt /colorize đang chờ khoá model hoặc đang chạy — để `POST /colorize/cancel`
    /// dừng được chúng mà không cần khoá đó (`jobs.rs`).
    colorize_jobs: jobs::Jobs,
}

impl AppState {
    /// Chế độ CPU (xem cpu.rs): không dịch, không model xoá chữ sinh ảnh, và không
    /// được gọi vào llama.cpp — binding của nó chưa nạp.
    fn cpu(&self) -> bool {
        self.device.backend == Backend::Cpu
    }

    fn settings(&self) -> Settings {
        self.settings.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Chạy `work` trên luồng blocking, giữ khoá model: mỗi lúc một request dùng GPU.
async fn on_gpu<T, F>(state: &AppState, work: F) -> Result<T, AppError>
where
    T: Send + 'static,
    F: FnOnce(&mut Models, &AppState) -> anyhow::Result<T> + Send + 'static,
{
    let state = state.clone();
    tokio::task::spawn_blocking(move || {
        let mut models = state.models.lock().unwrap_or_else(|e| e.into_inner());
        work(&mut models, &state)
    })
    .await
    .map_err(AppError::internal)?
    .map_err(|error| {
        if error.downcast_ref::<jobs::Cancelled>().is_some() {
            AppError::cancelled()
        } else {
            AppError::internal(format!("{error:#}"))
        }
    })
}

// ---------------------------------------------------------------------------
// Khởi động
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let result = run().await;
    // Sau khi cập nhật / khởi động lại, file exe chạy thẳng trong một cửa sổ console
    // mới (không qua run.bat): không dừng lại thì lỗi lúc khởi động biến mất cùng cửa sổ.
    if let (Err(error), true) = (&result, update::relaunched() && !update::managed()) {
        eprintln!("\nLỗi: {error:#}\n\nNhấn Enter để đóng…");
        let _ = std::io::stdin().read_line(&mut String::new());
    }
    result
}

async fn run() -> anyhow::Result<()> {
    // Không dùng `.init()`: nó gắn thêm cầu nối từ crate `log`, mà trong cây
    // phụ thuộc của koharu `tracing` cũng phát mỗi sự kiện ra `log` — mỗi dòng
    // sẽ in hai lần.
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| "info".into()),
            )
            .finish(),
    )
    .context("không đặt được bộ ghi log")?;

    // File exe cũ mà lần cập nhật trước để lại.
    update::cleanup_update_temp();

    // Cấu hình đọc trước mọi thứ của koharu: nó mang thư mục kho.
    let settings = Settings::load(&config_path());
    place_store(&settings);

    // Giữ cổng trước khi tải / nạp bất cứ thứ gì: nếu cổng bận thì báo ngay.
    let bind = std::env::var("MCTRANS_HELPER_BIND").unwrap_or_else(|_| BIND.to_string());
    // Sau khi cập nhật / khởi động lại, tiến trình cũ có thể còn giữ cổng một lúc.
    let mut attempts = if update::relaunched() { 40 } else { 1 };
    let listener = loop {
        match tokio::net::TcpListener::bind(&bind).await {
            Ok(listener) => break listener,
            Err(_) if attempts > 1 => {
                attempts -= 1;
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("không mở được {bind} (đã có bản khác đang chạy?)")
                });
            }
        }
    };

    // Lần chạy đầu: tải CUDA 13.3, libtorch, llama.cpp, stable-diffusion.cpp
    // vào kho của koharu (thư mục cache của người dùng) — vài GB.
    // Mọi lượt tải từ đây in tiến trình ra log.
    progress::watch();
    let started = Instant::now();
    let device = if cpu::forced() {
        tracing::info!("MCTRANS_HELPER_CPU: chạy bằng CPU dù máy có GPU hay không…");
        cpu::start().await.context("không khởi động được chế độ CPU")?
    } else {
        tracing::info!("chuẩn bị GPU (lần đầu sẽ tải vài GB thư viện native; tiến trình in bên dưới)…");
        match koharu_runtime::device().await {
            Ok(device) => device,
            Err(error) => {
                // Lỗi vì máy không có GPU dùng được thì chạy CPU; còn một GPU dùng
                // được mà khởi động hỏng thì báo lỗi đó.
                let gpus = koharu_runtime::hardware().await;
                if !cpu::falls_back(&gpus) {
                    return Err(error.context(
                        "không dùng được GPU (đặt MCTRANS_HELPER_CPU=1 để chạy bằng CPU)",
                    ));
                }
                tracing::warn!("không có GPU dùng được ({error:#})");
                tracing::warn!(
                    "chạy bằng CPU: dò chữ, đọc chữ và xoá chữ (LaMa) chậm hơn; không dịch bằng helper"
                );
                cpu::start().await.context("không khởi động được chế độ CPU")?
            }
        }
    };
    tracing::info!(
        "thiết bị: {} ({:?}) — sẵn sàng sau {:.1}s",
        device.description,
        device.backend,
        started.elapsed().as_secs_f32()
    );

    let started = Instant::now();
    let layout = KoharuLayoutHighres::load(device)
        .await
        .context("không nạp được Koharu Layout HighRes")?;
    tracing::info!("model dò đã nạp sau {:.1}s", started.elapsed().as_secs_f32());

    let state = AppState {
        device,
        models: Arc::new(Mutex::new(Models {
            layout,
            hayai: None,
            manga: None,
            baberu: None,
            inpainter: None,
            translator: None,
            colorizer: None,
            denoiser: None,
            cutout: None,
            painter: None,
        })),
        settings: Arc::new(Mutex::new(settings)),
        runtime: tokio::runtime::Handle::current(),
        colorize_last: Arc::new(Mutex::new(Instant::now())),
        colorize_jobs: jobs::Jobs::default(),
    };
    let idle = state.clone();

    let app = Router::new()
        .route("/", get(test_page))
        .route("/health", get(health))
        .route("/config", get(get_config).post(post_config))
        .route("/store", post(post_store))
        .route("/models", get(models_handler))
        .route("/ocr-page", post(ocr_page))
        .route("/detect", post(detect_handler))
        .route("/ocr", post(ocr_handler))
        .route("/inpaint", post(inpaint_handler))
        .route("/inpaint-region", post(inpaint_region_handler))
        .route("/colorize", post(colorize_handler))
        .route("/colorize/cancel", post(colorize_cancel_handler))
        .route("/cutout", post(cutout_handler))
        .route("/translate", post(translate_handler))
        .route("/v1/chat/completions", post(chat_handler))
        .route("/v1/models", get(chat_models_handler))
        .route("/update-check", get(update_check))
        .route("/update", post(update_apply))
        .route("/restart", post(restart_handler))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .layer(CorsLayer::very_permissive())
        .layer(middleware::from_fn(add_pna_header))
        .with_state(state);

    // Bỏ hai phiên tô màu sau một lúc không dùng; lần /colorize sau nạp lại (1–2 giây).
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(15)).await;
            let quiet = idle
                .colorize_last
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .elapsed()
                .as_secs();
            if quiet < COLORIZE_IDLE_SECS {
                continue;
            }
            // Đang có request dùng GPU thì để lượt sau.
            if let Ok(mut models) = idle.models.try_lock()
                && (models.colorizer.is_some() || models.denoiser.is_some() || models.cutout.is_some())
            {
                models.colorizer = None;
                models.denoiser = None;
                models.cutout = None;
                tracing::info!("tô màu / tách nền không dùng {quiet}s — đã bỏ model, trả VRAM");
            }
        }
    });

    // Chỉ ghi log; người dùng tự bấm cập nhật trên trang cài đặt. Lỗi mạng bỏ qua.
    let page = bind.clone();
    tokio::spawn(async move {
        if let Ok(Ok((current, latest))) = tokio::task::spawn_blocking(update::check_latest).await
            && update::newer(&current, &latest)
        {
            tracing::info!("có bản mới: v{current} -> v{latest} (mở http://{page} để cập nhật)");
        }
    });

    tracing::info!(
        "MC-Trans OCR helper v{}: http://{bind}  (mở trong trình duyệt để cài đặt / thử)",
        env!("CARGO_PKG_VERSION")
    );
    axum::serve(listener, app).await?;
    Ok(())
}

/// Để trang https gọi được server loopback này (Private Network Access).
async fn add_pna_header(req: Request<axum::body::Body>, next: Next) -> Response {
    let mut res = next.run(req).await;
    res.headers_mut().insert(
        "Access-Control-Allow-Private-Network",
        HeaderValue::from_static("true"),
    );
    res
}

// ---------------------------------------------------------------------------
// Dò chữ
// ---------------------------------------------------------------------------

/// Một khối chữ trên trang, toạ độ pixel của cả trang.
struct Found {
    bbox: [f32; 4],
    score: f32,
    /// Tiếng động / chữ vẽ (model tự phân loại).
    sfx: bool,
    /// Pixel của chính các nét chữ.
    mask: Mask,
    /// Viền bong bóng chứa khối chữ, nếu nó nằm trong một bong bóng.
    balloon: Option<BezPath>,
    /// Phần bong bóng dành cho khối chữ này (cả bong bóng khi nó đứng một
    /// mình): chỗ đặt bản dịch — xem `room.rs`.
    room: Option<BezPath>,
    /// Box của khung truyện chứa nó (hoặc chứa bong bóng của nó).
    panel: Option<[f32; 4]>,
    /// Mặt nạ xoá được với ra ngoài box bao xa [ngang, dọc]: một cỡ chữ dọc
    /// theo dòng. Chỉ đo khi `detect(.., measure = true)`.
    reach: [f32; 2],
}

/// Các dải dọc [y0, y1) phủ kín ảnh. Trang thường (cao ≤ 2× rộng) là một dải:
/// model tự thu cạnh dài về độ phân giải của nó. Dải webtoon dài thì cắt thành
/// các mảnh có tỉ lệ gần một trang, mỗi nhát cắt dời tới hàng "trống" nhất gần
/// đó để không cắt ngang bong bóng — cùng cách với helper cũ.
fn smart_tiles(img: &DynamicImage) -> Vec<(u32, u32)> {
    let (w, h) = (img.width(), img.height());
    if h <= w.saturating_mul(2) {
        return vec![(0, h)];
    }
    let tile = ((w as f32 * 1.4) as u32).max(256);
    let activity = row_activity(img);
    let window = tile / 4;
    let mut tiles = Vec::new();
    let mut y = 0u32;
    while y < h {
        if h - y <= tile + window {
            tiles.push((y, h));
            break;
        }
        let target = y + tile;
        let lo = target.saturating_sub(window).max(y + tile / 2);
        let hi = (target + window).min(h - 1);
        let mut best = target.min(h - 1);
        let mut best_activity = u32::MAX;
        for cut in lo..=hi {
            if activity[cut as usize] < best_activity {
                best_activity = activity[cut as usize];
                best = cut;
            }
        }
        tiles.push((y, best));
        y = best;
    }
    tiles
}

/// Độ "bận" của từng hàng pixel (0 = hàng phẳng / khe giữa hai khung), lấy mẫu
/// khoảng 200 cột mỗi hàng.
fn row_activity(img: &DynamicImage) -> Vec<u32> {
    let gray = img.to_luma8();
    let (w, h) = (gray.width(), gray.height());
    let step = (w / 200).max(1) as usize;
    (0..h)
        .map(|y| {
            let row: Vec<i32> = (0..w)
                .step_by(step)
                .map(|x| i32::from(gray.get_pixel(x, y)[0]))
                .collect();
            let mean = row.iter().sum::<i32>() / row.len().max(1) as i32;
            row.iter().filter(|&&v| (v - mean).abs() > 24).count() as u32
        })
        .collect()
}

/// Khoá sắp theo hàng (~40 px) rồi theo chiều ngang, như helper cũ.
fn order_key(bbox: [f32; 4], rtl: bool) -> f32 {
    let [x1, y1, _, _] = bbox;
    (y1 / 40.0).floor() * 100_000.0 + if rtl { -x1 } else { x1 }
}

/// Mọi khối chữ trên trang. `direction`: "auto" giữ thứ tự đọc của model
/// (manga Nhật: theo khung, trên xuống, phải sang trái); "ltr" / "rtl" sắp lại
/// theo vị trí box. `measure`: đo thêm cỡ chữ và hướng dòng của từng khối —
/// chỉ bước xoá chữ cần, và tốn thêm thời gian.
fn detect(
    models: &Models,
    img: &DynamicImage,
    skip_sfx: bool,
    direction: &str,
    measure: bool,
    text_threshold: f32,
) -> anyhow::Result<Vec<Found>> {
    let options = Options {
        text: Some(text_threshold),
        // Model giữ điểm cao hơn ngưỡng, và không điểm nào cao hơn 1.
        onomatopoeia: skip_sfx.then_some(1.0),
        ..Options::default()
    };
    let tiles = smart_tiles(img);
    let tiled = tiles.len() > 1;
    let mut found = Vec::new();
    for (y0, y1) in tiles {
        let owned;
        let tile: &DynamicImage = if tiled {
            owned = img.crop_imm(0, y0, img.width(), y1 - y0);
            &owned
        } else {
            img
        };
        let pixels = tile.to_rgb8();
        let Layout {
            lettering,
            bubbles,
            panels,
            ..
        } = models.layout.inference(tile, &options)?.layout(&pixels);
        // Mọi thứ của dải này lệch `y0` so với trang.
        let down = y0 as f32;
        for lettering in lettering {
            let sfx = lettering.kind == Kind::Onomatopoeia;
            if sfx && skip_sfx {
                continue;
            }
            let reach = match measure.then(|| lettering.typography(&pixels)).flatten() {
                Some(found) if found.vertical => [0.0, found.size],
                Some(found) => [found.size, 0.0],
                None => [0.0; 2],
            };
            // Như cây layer của koharu: chữ trong bong bóng thì thuộc khung của
            // bong bóng; chữ tự do thì thuộc khung của chính nó.
            let bubble = lettering.bubble.and_then(|at| bubbles.get(at));
            let panel = match bubble {
                Some(bubble) => bubble.panel,
                None => lettering.panel,
            };
            let balloon = bubble.map(|bubble| {
                let mut outline = bubble.outline.clone();
                outline.apply_affine(Affine::translate((0.0, f64::from(y0))));
                outline
            });
            let panel = panel
                .and_then(|at| panels.get(at))
                .map(|panel| shifted(panel.bbox, down));
            let room = lettering.room.map(|mut room| {
                room.apply_affine(Affine::translate((0.0, f64::from(y0))));
                room
            });
            let mut mask = lettering.mask;
            mask.y += y0;
            found.push(Found {
                bbox: shifted(lettering.bbox, down),
                score: lettering.score,
                sfx,
                mask,
                balloon,
                room,
                panel,
                reach,
            });
        }
    }
    if matches!(direction, "ltr" | "rtl") {
        let rtl = direction == "rtl";
        found.sort_by(|a, b| order_key(a.bbox, rtl).total_cmp(&order_key(b.bbox, rtl)));
    }
    Ok(found)
}

fn shifted([x1, top, x2, bottom]: [f32; 4], down: f32) -> [f32; 4] {
    [x1, top + down, x2, bottom + down]
}

/// Hình chữ nhật pixel (left, top, width, height) của `bbox` trong ảnh w × h,
/// không bao giờ rỗng.
fn pixel_rect(bbox: [f32; 4], w: u32, h: u32) -> (u32, u32, u32, u32) {
    let left = (bbox[0].max(0.0) as u32).min(w.saturating_sub(1));
    let top = (bbox[1].max(0.0) as u32).min(h.saturating_sub(1));
    let right = (bbox[2].ceil().max(0.0) as u32).clamp(left + 1, w.max(left + 1));
    let bottom = (bbox[3].ceil().max(0.0) as u32).clamp(top + 1, h.max(top + 1));
    (left, top, right - left, bottom - top)
}

/// Ảnh cắt của từng khối chữ để đưa vào OCR. Box của khối này có thể trùm lên
/// nét chữ của khối bên cạnh; các nét đó được tô bằng màu trung vị của ảnh cắt
/// (koharu làm vậy ở bước recognize), nếu không sẽ bị đọc lẫn vào.
fn crops(page: &RgbImage, found: &[Found]) -> Vec<DynamicImage> {
    found
        .iter()
        .enumerate()
        .map(|(at, own)| {
            let (left, top, width, height) = pixel_rect(own.bbox, page.width(), page.height());
            let mut crop = imageops::crop_imm(page, left, top, width, height).to_image();
            blank_others(&mut crop, left, top, at, found);
            DynamicImage::ImageRgb8(crop)
        })
        .collect()
}

fn blank_others(crop: &mut RgbImage, left: u32, top: u32, own: usize, found: &[Found]) {
    let (width, height) = crop.dimensions();
    let (right, bottom) = (left + width, top + height);
    let mut median: Option<[u8; 3]> = None;
    for (at, other) in found.iter().enumerate() {
        let mask = &other.mask;
        if at == own || mask.width == 0 || mask.height == 0 {
            continue;
        }
        let (x0, x1) = (mask.x.max(left), (mask.x + mask.width).min(right));
        let (y0, y1) = (mask.y.max(top), (mask.y + mask.height).min(bottom));
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        let fill = *median.get_or_insert_with(|| median_colour(crop));
        for y in y0..y1 {
            for x in x0..x1 {
                let index = ((y - mask.y) * mask.width + (x - mask.x)) as usize;
                if mask.pixels.get(index).is_some_and(|&v| v != 0) && !found[own].mask.contains(x, y)
                {
                    crop.put_pixel(x - left, y - top, Rgb(fill));
                }
            }
        }
    }
}

/// Giá trị ở giữa của từng kênh màu.
fn median_colour(image: &RgbImage) -> [u8; 3] {
    let middle = image.pixels().len() / 2;
    std::array::from_fn(|channel| {
        let mut counts = [0usize; 256];
        for pixel in image.pixels() {
            counts[usize::from(pixel[channel])] += 1;
        }
        let mut seen = 0;
        for (value, count) in counts.into_iter().enumerate() {
            seen += count;
            if seen > middle {
                return value as u8;
            }
        }
        u8::MAX
    })
}

// ---------------------------------------------------------------------------
// Đọc chữ
// ---------------------------------------------------------------------------

/// Chữ của từng ảnh cắt, bằng bộ đọc `kind` (nạp nếu chưa có).
fn read(
    models: &mut Models,
    state: &AppState,
    kind: OcrKind,
    crops: &[DynamicImage],
) -> anyhow::Result<Vec<String>> {
    if crops.is_empty() {
        return Ok(Vec::new());
    }
    macro_rules! engine {
        ($slot:ident, $model:ty) => {{
            if models.$slot.is_none() {
                let started = Instant::now();
                tracing::info!("nạp bộ đọc {} (lần đầu gồm cả tải về)…", kind.name());
                let model = state
                    .runtime
                    .block_on(<$model>::load(state.device))
                    .with_context(|| format!("không nạp được {}", kind.name()))?;
                tracing::info!("{} đã nạp sau {:.1}s", kind.name(), started.elapsed().as_secs_f32());
                models.$slot = Some(model);
            }
            models.$slot.as_ref().expect("vừa nạp").inference(crops)?
        }};
    }
    let texts = match kind {
        OcrKind::Hayai => engine!(hayai, HayaiOcr),
        OcrKind::MangaAr => engine!(manga, MangaOcrAr),
        OcrKind::Baberu => engine!(baberu, BaberuOcr),
    };
    Ok(texts.into_iter().map(|text| text.trim().to_owned()).collect())
}

// ---------------------------------------------------------------------------
// Xoá chữ
// ---------------------------------------------------------------------------

/// Các khối sẽ xoá, và mặt nạ của chữ có trên trang nhưng KHÔNG xoá lần này.
///
/// Không có `only`: mọi khối dò được. Có `only` (người dùng chọn vài box): chỉ
/// phần mặt nạ nằm trong các box đó, phần còn lại của trang giữ nguyên; box nào
/// model không thấy nét chữ thì xoá cả box, vì người dùng đã chỉ vào nó.
fn cleanup_blocks(
    width: u32,
    height: u32,
    found: &[Found],
    grow: u8,
    only: Option<&[[f32; 4]]>,
) -> (Vec<cleanup::Block>, GrayImage) {
    let mut blocks = Vec::new();
    let mut left = GrayImage::new(width, height);
    let mut hit = vec![false; only.map_or(0, <[_]>::len)];
    for (at, item) in found.iter().enumerate() {
        let others: Vec<[f32; 4]> = found
            .iter()
            .enumerate()
            .filter(|(other, _)| *other != at)
            .map(|(_, other)| other.bbox)
            .collect();
        let Some((rect, mask)) = cleanup::grown(
            &item.mask,
            item.bbox,
            item.reach,
            u32::from(grow),
            &others,
            width,
            height,
        ) else {
            continue;
        };
        let (rect, mask) = match only {
            None => (rect, mask),
            Some(boxes) => {
                // Tách mặt nạ: phần trong các box được chọn, và phần ngoài.
                let mut chosen = GrayImage::new(mask.width(), mask.height());
                let mut rest = GrayImage::new(mask.width(), mask.height());
                for (x, y, pixel) in mask.enumerate_pixels() {
                    if pixel.0[0] == 0 {
                        continue;
                    }
                    let centre = (
                        (rect.x as u32 + x) as f32 + 0.5,
                        (rect.y as u32 + y) as f32 + 0.5,
                    );
                    let holder = boxes.iter().position(|&[x1, y1, x2, y2]| {
                        (x1..=x2).contains(&centre.0) && (y1..=y2).contains(&centre.1)
                    });
                    match holder {
                        Some(holder) => {
                            hit[holder] = true;
                            chosen.put_pixel(x, y, *pixel);
                        }
                        None => rest.put_pixel(x, y, *pixel),
                    }
                }
                cleanup::stamp(&mut left, rect, &rest);
                match cleanup::tight(rect, &chosen) {
                    Some(kept) => kept,
                    None => continue,
                }
            }
        };
        blocks.push(cleanup::Block {
            rect,
            mask,
            balloon: item.balloon.clone(),
            panel: item
                .panel
                .and_then(|panel| cleanup::Rect::covering(panel, width, height)),
        });
    }
    for (bbox, _) in only
        .unwrap_or_default()
        .iter()
        .zip(&hit)
        .filter(|(_, hit)| !**hit)
    {
        if let Some(rect) = cleanup::Rect::covering(*bbox, width, height) {
            blocks.push(cleanup::Block {
                rect,
                mask: GrayImage::from_pixel(rect.width, rect.height, image::Luma([u8::MAX])),
                balloon: None,
                panel: None,
            });
        }
    }
    (blocks, left)
}

/// Mặt nạ cả trang (trắng = sẽ xoá) của `blocks`.
fn page_mask(width: u32, height: u32, blocks: &[cleanup::Block]) -> GrayImage {
    let mut mask = GrayImage::new(width, height);
    for block in blocks {
        cleanup::stamp(&mut mask, block.rect, &block.mask);
    }
    mask
}

/// Chữ của trang cho bước tô màu lấy lại từ trang gốc (`recolor::restore`): mặt nạ
/// nét chữ (nới 3 pixel) của chữ nằm ngay trên tranh, khung `[x, y, rộng, cao]` của
/// từng khối chữ trong bong bóng, và khung (nới gần một dòng chữ) của từng khối chữ
/// trên tranh — nơi tìm dòng chữ model vẽ lại lệch.
type TextRegions = (GrayImage, Vec<[u32; 4]>, Vec<[u32; 4]>);

fn text_regions(width: u32, height: u32, found: Vec<Found>) -> TextRegions {
    let (inside, free): (Vec<Found>, Vec<Found>) =
        found.into_iter().partition(|item| item.balloon.is_some());
    let (blocks, _) = cleanup_blocks(width, height, &free, 3, None);
    let around = free
        .iter()
        .filter_map(|item| {
            let [x0, y0, x1, y1] = item.bbox;
            let margin = (0.4 * (x1 - x0).min(y1 - y0)).clamp(6.0, 24.0);
            cleanup::Rect::covering([x0 - margin, y0 - margin, x1 + margin, y1 + margin], width, height)
        })
        .map(|rect| [rect.x as u32, rect.y as u32, rect.width, rect.height])
        .collect();
    let frames = inside
        .iter()
        .filter_map(|item| {
            // Model vẽ lại chữ lệch vài pixel: dấu của nó thò ra ngoài khung sát
            // nét chữ. Nới khung ra, nhưng không ra khỏi bong bóng.
            let [x0, y0, x1, y1] = item.bbox;
            let margin = (0.15 * (x1 - x0).min(y1 - y0)).clamp(4.0, 14.0);
            let mut bbox = [x0 - margin, y0 - margin, x1 + margin, y1 + margin];
            if let Some(balloon) = &item.balloon {
                let limit = kurbo::Shape::bounding_box(balloon);
                bbox = [
                    bbox[0].max(limit.x0 as f32 + 2.0),
                    bbox[1].max(limit.y0 as f32 + 2.0),
                    bbox[2].min(limit.x1 as f32 - 2.0),
                    bbox[3].min(limit.y1 as f32 - 2.0),
                ];
            }
            cleanup::Rect::covering(bbox, width, height)
        })
        .map(|rect| [rect.x as u32, rect.y as u32, rect.width, rect.height])
        .collect();
    (page_mask(width, height, &blocks), frames, around)
}

/// Mảnh trang đã tô màu, ở cỡ của `tile`: ảnh `generated` model vẽ, ghép với mảnh
/// gốc theo `merge` (`text` | `detail` | `none` — xem `colorize_handler`).
fn colored_tile(
    models: &Models,
    tile: &DynamicImage,
    generated: &RgbImage,
    merge: &str,
    text_threshold: f32,
) -> anyhow::Result<RgbImage> {
    let (width, height) = (tile.width(), tile.height());
    let original = tile.to_rgb8();
    Ok(match merge {
        "detail" => recolor::merge(&original, generated),
        "none" => imageops::resize(generated, width, height, imageops::FilterType::CatmullRom),
        _ => {
            // Tiếng động là nét vẽ, để model tô; chỉ lấy lại chữ.
            let mut found = detect(models, tile, false, "auto", false, text_threshold)?;
            found.retain(|found| !found.sfx);
            let (text, balloons, free) = text_regions(width, height, found);
            recolor::restore(&original, generated, &text, &balloons, &free)
        }
    })
}

/// Model xoá chữ `kind`, nạp nếu chưa có; model khác đang nạp thì bỏ đi trước.
fn inpainter<'m>(
    models: &'m mut Models,
    state: &AppState,
    kind: InpaintKind,
) -> anyhow::Result<&'m Inpainter> {
    if models.inpainter.as_ref().map(Inpainter::kind) != Some(kind) {
        // Trả VRAM của model cũ trước khi nạp model mới.
        models.inpainter = None;
        if kind.generative() && models.translator.take().is_some() {
            tracing::info!("bỏ model dịch để lấy chỗ cho {}", kind.label());
        }
        if kind.generative() && models.painter.take().is_some() {
            tracing::info!("bỏ model tô màu PanelPainter để lấy chỗ cho {}", kind.label());
        }
        let started = Instant::now();
        tracing::info!("nạp {} (lần đầu gồm cả tải về)…", kind.label());
        let model = state
            .runtime
            .block_on(Inpainter::load(kind, state.device))
            .with_context(|| format!("không nạp được {}", kind.label()))?;
        tracing::info!("{} đã nạp sau {:.1}s", kind.label(), started.elapsed().as_secs_f32());
        models.inpainter = Some(model);
    }
    Ok(models.inpainter.as_ref().expect("vừa nạp"))
}

/// Nạp model dịch `reference` (kèm bộ đọc ảnh khi `images`) nếu chưa có; trả về
/// thời gian nạp. Model dịch khác, hay cùng model mà khác chế độ ảnh, thì bỏ đi
/// trước; model xoá chữ sinh ảnh cũng vậy.
fn translator(
    models: &mut Models,
    state: &AppState,
    reference: &str,
    images: bool,
) -> anyhow::Result<u64> {
    let loaded = models
        .translator
        .as_ref()
        .is_some_and(|it| it.reference == reference && it.images == images);
    if loaded {
        return Ok(0);
    }
    models.translator = None;
    if models.inpainter.as_ref().is_some_and(|it| it.kind().generative()) {
        tracing::info!("bỏ model xoá chữ sinh ảnh để lấy chỗ cho model dịch");
        models.inpainter = None;
    }
    if models.painter.take().is_some() {
        tracing::info!("bỏ model tô màu PanelPainter để lấy chỗ cho model dịch");
    }
    let started = Instant::now();
    tracing::info!("nạp model dịch {reference} (lần đầu gồm cả tải về)…");
    let model = state
        .runtime
        .block_on(translate::Translator::load(reference, images))
        .with_context(|| format!("không nạp được model dịch {reference}"))?;
    tracing::info!(
        "model dịch {reference} đã nạp sau {:.1}s, cửa sổ {} token",
        started.elapsed().as_secs_f32(),
        model.context().map_or_else(|| "?".to_owned(), |it| it.to_string())
    );
    models.translator = Some(model);
    mark_ready(&ready_path(), reference);
    Ok(started.elapsed().as_millis() as u64)
}

/// Cách xoá chữ của một request.
#[derive(Clone)]
struct Erase {
    kind: InpaintKind,
    prompt: String,
    flat: bool,
    grow: u8,
}

/// Trang đã xoá chữ của `found` (hoặc chỉ trong các box `only`), và mỗi tầng đã
/// xử lý bao nhiêu khối. Không có gì để xoá thì trả lại trang gốc; model chỉ
/// được nạp khi còn khối mà các tầng tô không xử lý được.
fn erase(
    models: &mut Models,
    state: &AppState,
    img: &DynamicImage,
    found: &[Found],
    how: &Erase,
    only: Option<&[[f32; 4]]>,
) -> anyhow::Result<(DynamicImage, cleanup::Stats)> {
    let (blocks, left) = cleanup_blocks(img.width(), img.height(), found, how.grow, only);
    if blocks.is_empty() {
        return Ok((img.clone(), cleanup::Stats::default()));
    }
    let mut page = img.to_rgb8();
    let stats = cleanup::clean(&mut page, &blocks, left, how.kind.pass(), how.flat, |crop, cut| {
        let model = inpainter(models, state, how.kind)?;
        let started = Instant::now();
        let drawn = model.redraw(crop, cut, &how.prompt)?;
        tracing::info!(
            "{}: cửa sổ {}×{} trong {:.2}s",
            how.kind.label(),
            crop.width(),
            crop.height(),
            started.elapsed().as_secs_f32()
        );
        Ok(drawn)
    })?;
    tracing::info!(
        "xoá chữ: {} khối tô màu giấy, {} khối tô chuyển màu, {} khối qua {} ({} cửa sổ)",
        stats.color,
        stats.smooth,
        stats.model,
        how.kind.label(),
        stats.windows
    );
    Ok((DynamicImage::ImageRgb8(page), stats))
}

fn to_data_url_png(img: &DynamicImage) -> anyhow::Result<String> {
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)?;
    Ok(format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&buf)
    ))
}

// ---------------------------------------------------------------------------
// Định dạng trả về (giống helper cũ; các trường thêm MC-Trans bỏ qua)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct OcrBox {
    id: String,
    text: String,
    x: f32, // phân số [0,1] — khớp OCRBox của MC-Trans
    y: f32,
    width: f32,
    height: f32,
    confidence: f32,
    /// "text" | "sfx" — chỉ có ở box do model dò ra.
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<&'static str>,
    /// Chỗ đặt bản dịch khi khối chữ nằm trong bong bóng: hình chữ nhật lớn
    /// nhất nằm trọn trong phần bong bóng của nó, đã lùi lề (xem `room.rs`).
    #[serde(skip_serializing_if = "Option::is_none")]
    room: Option<Area>,
    /// Khung bao của phần bong bóng đó: `room` có nới ra cũng không quá đây.
    #[serde(skip_serializing_if = "Option::is_none")]
    balloon: Option<Area>,
}

/// Một hình chữ nhật, phân số [0,1] của trang như `OcrBox`.
#[derive(Serialize, Clone, Copy)]
struct Area {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

impl Area {
    fn of(rect: kurbo::Rect, iw: f32, ih: f32) -> Self {
        let rect = rect.intersect(kurbo::Rect::new(0.0, 0.0, f64::from(iw), f64::from(ih)));
        Self {
            x: rect.x0 as f32 / iw,
            y: rect.y0 as f32 / ih,
            width: rect.width() as f32 / iw,
            height: rect.height() as f32 / ih,
        }
    }
}

#[derive(Serialize, Default)]
#[serde(rename_all = "camelCase")]
struct Timings {
    detect_ms: u64,
    ocr_ms: u64,
    inpaint_ms: u64,
    total_ms: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct OcrResponse {
    boxes: Vec<OcrBox>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cleaned_image: Option<String>,
    engine: &'static str,
    /// Model xoá chữ đã dùng và mỗi tầng xử lý bao nhiêu khối.
    #[serde(skip_serializing_if = "Option::is_none")]
    inpainter: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cleanup: Option<cleanup::Stats>,
    timings: Timings,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DetectResponse {
    boxes: Vec<OcrBox>,
    /// PNG mặt nạ (trắng = nét chữ sẽ bị xoá).
    mask: String,
    timings: Timings,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BoxIn {
    #[serde(default)]
    id: Option<String>,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct InpaintResponse {
    cleaned_image: String,
    inpainter: &'static str,
    cleanup: cleanup::Stats,
    timings: Timings,
}

fn fraction_box(found: &Found, text: String, iw: f32, ih: f32) -> OcrBox {
    let [x1, y1, x2, y2] = found.bbox;
    let frame = found.room.as_ref().and_then(room::frame);
    OcrBox {
        id: nanoid::nanoid!(10),
        text,
        x: x1 / iw,
        y: y1 / ih,
        width: (x2 - x1) / iw,
        height: (y2 - y1) / ih,
        confidence: found.score,
        kind: Some(if found.sfx { "sfx" } else { "text" }),
        room: frame.map(|frame| Area::of(frame.inner, iw, ih)),
        balloon: frame.map(|frame| Area::of(frame.bounds, iw, ih)),
    }
}

// ---------------------------------------------------------------------------
// Đọc form
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Form {
    image: Option<DynamicImage>,
    inpaint: Option<bool>,
    direction: Option<String>,
    skip_sfx: bool,
    ocr: Option<String>,
    inpainter: Option<String>,
    prompt: Option<String>,
    flat: Option<bool>,
    grow: Option<u8>,
    text_threshold: Option<f32>,
    boxes: Option<String>,
    // /translate
    texts: Option<String>,
    history: Option<String>,
    translator: Option<String>,
    target: Option<String>,
    target_name: Option<String>,
    instructions: Option<String>,
    vision: Option<bool>,
    reasoning: Option<String>,
}

async fn read_form(mut form: Multipart) -> Result<Form, AppError> {
    let truthy = |value: &str| value == "true" || value == "1";
    let mut out = Form::default();
    while let Some(field) = form.next_field().await.map_err(AppError::bad)? {
        match field.name() {
            Some("file") => {
                let bytes = field.bytes().await.map_err(AppError::bad)?;
                // Đuôi file không phải lúc nào cũng đúng định dạng.
                out.image = Some(
                    image::ImageReader::new(Cursor::new(bytes))
                        .with_guessed_format()
                        .map_err(AppError::bad)?
                        .decode()
                        .map_err(AppError::bad)?,
                );
            }
            Some("inpaint") => {
                out.inpaint = Some(truthy(&field.text().await.map_err(AppError::bad)?))
            }
            Some("skipSfx") => out.skip_sfx = truthy(&field.text().await.map_err(AppError::bad)?),
            Some("direction") => out.direction = Some(field.text().await.map_err(AppError::bad)?),
            Some("ocr") => out.ocr = Some(field.text().await.map_err(AppError::bad)?),
            Some("inpainter") => out.inpainter = Some(field.text().await.map_err(AppError::bad)?),
            Some("prompt") => out.prompt = Some(field.text().await.map_err(AppError::bad)?),
            Some("flat") => out.flat = Some(truthy(&field.text().await.map_err(AppError::bad)?)),
            Some("grow") => out.grow = field.text().await.map_err(AppError::bad)?.trim().parse().ok(),
            Some("textThreshold") => {
                out.text_threshold = field.text().await.map_err(AppError::bad)?.trim().parse().ok()
            }
            Some("boxes") => out.boxes = Some(field.text().await.map_err(AppError::bad)?),
            Some("texts") => out.texts = Some(field.text().await.map_err(AppError::bad)?),
            Some("history") => out.history = Some(field.text().await.map_err(AppError::bad)?),
            Some("translator") => out.translator = Some(field.text().await.map_err(AppError::bad)?),
            Some("target") => out.target = Some(field.text().await.map_err(AppError::bad)?),
            Some("targetName") => out.target_name = Some(field.text().await.map_err(AppError::bad)?),
            Some("instructions") => {
                out.instructions = Some(field.text().await.map_err(AppError::bad)?)
            }
            Some("vision") => out.vision = Some(truthy(&field.text().await.map_err(AppError::bad)?)),
            Some("reasoning") => out.reasoning = Some(field.text().await.map_err(AppError::bad)?),
            _ => {}
        }
    }
    Ok(out)
}

impl Form {
    fn image(&mut self) -> Result<DynamicImage, AppError> {
        self.image
            .take()
            .ok_or_else(|| AppError::bad("thiếu trường 'file'"))
    }

    /// Ngưỡng dò chữ: của request (`textThreshold`), không có thì của cấu hình.
    fn text_threshold(&self, settings: &Settings) -> Result<f32, AppError> {
        let threshold = self.text_threshold.unwrap_or(settings.text_threshold);
        if TEXT_THRESHOLD_RANGE.contains(&threshold) {
            Ok(threshold)
        } else {
            Err(AppError::bad("textThreshold phải từ 0.05 tới 0.9"))
        }
    }

    fn ocr_kind(&self, settings: &Settings) -> Result<OcrKind, AppError> {
        let name = self.ocr.as_deref().unwrap_or(&settings.ocr);
        OcrKind::parse(name).ok_or_else(|| {
            AppError::bad(format!(
                "bộ đọc '{name}' không có (hayai | manga-ocr-ar | baberu)"
            ))
        })
    }

    /// Cách xoá chữ: của request, thiếu gì thì lấy ở cấu hình.
    ///
    /// Ở chế độ CPU (`cpu`) chỉ có LaMa: model sinh ảnh chạy trên
    /// stable-diffusion.cpp, thứ không được nạp ở đó.
    fn erase(&self, settings: &Settings, cpu: bool) -> Result<Erase, AppError> {
        let name = self.inpainter.as_deref().unwrap_or(&settings.inpainter);
        let kind = InpaintKind::parse(name)
            .ok_or_else(|| AppError::bad(format!("model xoá chữ '{name}' không có")))?;
        let kind = if cpu && kind.generative() {
            tracing::warn!("chế độ CPU không có {}: xoá chữ bằng LaMa", kind.label());
            InpaintKind::Lama
        } else {
            kind
        };
        Ok(Erase {
            kind,
            prompt: self.prompt.clone().unwrap_or_else(|| settings.prompt.clone()),
            flat: self.flat.unwrap_or(settings.flat),
            grow: self.grow.unwrap_or(settings.grow),
        })
    }

    fn pixel_boxes(&self, iw: f32, ih: f32) -> Result<Vec<(BoxIn, [f32; 4])>, AppError> {
        let json = self
            .boxes
            .as_deref()
            .ok_or_else(|| AppError::bad("thiếu trường 'boxes'"))?;
        let boxes: Vec<BoxIn> = serde_json::from_str(json).map_err(AppError::bad)?;
        Ok(boxes
            .into_iter()
            .map(|b| {
                let pixels = [b.x * iw, b.y * ih, (b.x + b.width) * iw, (b.y + b.height) * ih];
                (b, pixels)
            })
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Handler
// ---------------------------------------------------------------------------

async fn test_page() -> Html<&'static str> {
    Html(TEST_HTML)
}

async fn health(State(s): State<AppState>) -> Json<serde_json::Value> {
    let state = s.clone();
    // Đọc bộ nhớ GPU qua llama.cpp; không giữ khoá model. Ở chế độ CPU llama.cpp
    // không được nạp: không có gì để đọc.
    let memory = if s.cpu() {
        None
    } else {
        tokio::task::spawn_blocking(move || state.device.memory())
            .await
            .ok()
    };
    let settings = s.settings();
    let loaded: Vec<String> = match s.models.try_lock() {
        Ok(models) => [
            Some("layout"),
            models.hayai.is_some().then_some("hayai"),
            models.manga.is_some().then_some("manga-ocr-ar"),
            models.baberu.is_some().then_some("baberu"),
            models.inpainter.as_ref().map(|model| model.kind().name()),
            models.painter.as_ref().map(|model| model.preset().name()),
            models.cutout.is_some().then_some("toonout"),
            models.translator.as_ref().map(|model| model.reference.as_str()),
        ]
        .into_iter()
        .flatten()
        .map(str::to_owned)
        .collect(),
        // Đang có request chạy trên GPU.
        Err(_) => vec!["(đang bận)".to_owned()],
    };
    // Cửa sổ của model đang nạp khi nó nhận chat (model đa dụng); bên web dùng
    // số này để cắt việc cho vừa.
    let chat_context = s.models.try_lock().ok().and_then(|models| {
        let model = models.translator.as_ref()?;
        let choice = translate::find(&model.reference)?;
        (!choice.translation).then(|| model.context()).flatten()
    });
    Json(serde_json::json!({
        "ok": true,
        "name": "mctrans-ocr-helper",
        "version": env!("CARGO_PKG_VERSION"),
        "device": s.device.description,
        "backend": s.device.backend,
        "ocr": settings.ocr,
        "inpainter": if s.cpu() { InpaintKind::Lama.name() } else { settings.inpainter.as_str() },
        "flat": settings.flat,
        "grow": settings.grow,
        // Có /translate: MC-Trans dựa vào đây để mở lựa chọn "dịch bằng helper".
        // Chế độ CPU không có model dịch.
        "translate": !s.cpu(),
        // Có /v1/chat/completions (helper ≥ 0.2.6): MC-Trans chạy mọi việc AI của
        // nó qua đây khi người dùng bật "dùng model của helper".
        "chat": !s.cpu(),
        "chatContext": chat_context,
        "colorize": true,
        // Có /cutout (helper ≥ 0.2.7): tách nhân vật khỏi nền cho mẫu màu của MC-Trans.
        "cutout": true,
        "translator": settings.translator,
        "target": settings.target,
        "loaded": loaded,
        "store": store_status(&settings),
        "vram": memory.map(|m| serde_json::json!({ "free": m.free, "total": m.total })),
        // File đang tải về (model lần đầu dùng), để trang web báo tiến trình.
        "download": progress::current().map(|d| serde_json::json!({
            "name": d.name, "completed": d.completed, "total": d.total,
        })),
    }))
}

async fn get_config(State(s): State<AppState>) -> Json<Settings> {
    Json(s.settings())
}

async fn post_config(
    State(s): State<AppState>,
    Json(mut new): Json<Settings>,
) -> Result<Json<Settings>, AppError> {
    // Thư mục kho không đổi qua đây: POST /config thay cả cấu hình và nơi gọi nào
    // cũng gọi được (MC-Trans, extension, bản cũ chưa biết trường này) — chỉ
    // POST /store, từ trang cài đặt của helper, mới đổi nó.
    new.store = s.settings().store;
    if OcrKind::parse(&new.ocr).is_none() {
        return Err(AppError::bad(format!("bộ đọc '{}' không có", new.ocr)));
    }
    if InpaintKind::parse(&new.inpainter).is_none() {
        return Err(AppError::bad(format!("model xoá chữ '{}' không có", new.inpainter)));
    }
    if translate::find(&new.translator).is_none() {
        return Err(AppError::bad(format!("model dịch '{}' không có", new.translator)));
    }
    if translate::target(&new.target, None).is_none() {
        return Err(AppError::bad(format!("ngôn ngữ đích '{}' không có", new.target)));
    }
    translate::reasoning(&new.reasoning).map_err(AppError::bad)?;
    if !TEXT_THRESHOLD_RANGE.contains(&new.text_threshold) {
        return Err(AppError::bad("ngưỡng dò chữ phải từ 0.05 tới 0.9"));
    }
    if panel::Resolution::parse(&new.colorize_resolution).is_none() {
        return Err(AppError::bad(format!(
            "độ phân giải tô màu '{}' không có (standard | high)",
            new.colorize_resolution
        )));
    }
    *s.settings.lock().unwrap_or_else(|e| e.into_inner()) = new.clone();
    // Không lưu được thì cấu hình vẫn có hiệu lực tới khi tắt; báo trong log.
    if let Err(error) = new.save(&config_path()) {
        tracing::warn!("{error:#}");
    }
    Ok(Json(new))
}

#[derive(Deserialize)]
struct StoreRequest {
    /// Đường dẫn đầy đủ; rỗng là về chỗ mặc định.
    path: String,
}

/// POST /store — đặt thư mục kho cho các lần chạy sau. Không chuyển file nào: kho
/// đang dùng vẫn được dùng tới khi helper khởi động lại, và thứ đã tải ở đó phải
/// tự chép sang nếu không muốn tải lại.
async fn post_store(
    State(s): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<StoreRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    let text = |name| headers.get(name).and_then(|value: &HeaderValue| value.to_str().ok());
    if !own_page(text(header::ORIGIN), text(header::HOST)) {
        return Err(AppError(
            StatusCode::FORBIDDEN,
            "thư mục model chỉ đổi được từ trang cài đặt của helper".into(),
        ));
    }
    let folder = store_folder(&request.path).map_err(AppError::bad)?;
    if let Some(folder) = &folder {
        writable(folder).map_err(AppError::bad)?;
    }
    let mut new = s.settings();
    new.store = folder.map(|folder| folder.display().to_string()).unwrap_or_default();
    // Chỉ có tác dụng từ lần chạy sau, nên không ghi được file thì coi như chưa đổi.
    new.save(&config_path())
        .map_err(|error| AppError::internal(format!("{error:#}")))?;
    *s.settings.lock().unwrap_or_else(|e| e.into_inner()) = new.clone();
    tracing::info!(
        "thư mục model cho lần chạy sau: {}",
        if new.store.is_empty() { "(mặc định)" } else { &new.store }
    );
    Ok(Json(store_status(&new)))
}

/// GET /models — các model chọn được ở từng bước, như trang Settings của app
/// Koharu, kèm lời nhắc mặc định.
/// Máy đang chạy helper, cho việc gợi ý model tô màu. Blocking (đọc bộ nhớ card).
fn machine(state: &AppState) -> engines::Machine {
    let cpu = state.cpu();
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    engines::Machine {
        cpu,
        // Ở chế độ CPU llama.cpp không được nạp: không có gì để đọc.
        vram: if cpu { 0 } else { state.device.memory().total },
        ram: system.total_memory(),
    }
}

/// Độ dài tối đa của gợi ý màu, ký tự.
const HINT_MAX_CHARS: usize = 300;

/// Gợi ý màu đã làm sạch: một dòng, không NUL, không dấu chấm cuối (lời nhắc tự thêm),
/// tối đa `HINT_MAX_CHARS` ký tự. Rỗng = không có.
fn color_hint(text: &str) -> Option<String> {
    let line: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(HINT_MAX_CHARS)
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let line = line.trim_end_matches(['.', ',', ';', ' ']).to_owned();
    (!line.is_empty()).then_some(line)
}

/// Các model tô màu, mạnh trước, kèm cái hợp với máy này — `/models`.
fn colorize_engines(machine: &engines::Machine) -> serde_json::Value {
    let manga_v2_ready = [ORT_DLL_FILE, DIRECTML_DLL_FILE, COLORIZER_FILE]
        .iter()
        .all(|name| find_asset(name, &colorize_dir(), &exe_dir()).is_some());
    serde_json::json!({
        "engines": engines::Engine::ALL.map(|engine| serde_json::json!({
            "id": engine.name(),
            "label": engine.label(),
            "tier": engine.tier(),
            "generative": engine.generative(),
            "bytes": engine.bytes(),
            "missingBytes": engine.missing_bytes(manga_v2_ready),
            "minVram": engine.min_vram(),
            "minRam": engine.min_ram(),
            "fits": engine.fits(machine),
            // Engine nhận `resolution` (standard | high) ở `/colorize`: các bộ PanelPainter.
            "resolutions": engine.resolutions(),
        })),
        "recommended": engines::recommended(machine).name(),
        // `/colorize` nhận `hint` (gợi ý màu, ghép vào lời nhắc của model). Bản trước
        // không có khoá này và bỏ qua trường đó.
        "hint": true,
        // `POST /colorize/cancel` (từ 0.2.5): dừng lượt tô theo tên `job`. Bản trước không
        // có khoá này — app chỉ thôi chờ, GPU chạy nốt.
        "cancel": true,
        "vram": machine.vram,
        "ram": machine.ram,
    })
}

async fn models_handler(State(s): State<AppState>) -> Json<serde_json::Value> {
    // Danh sách model dịch nhìn vào kho trên đĩa (file nào đã tải).
    let translators =
        tokio::task::spawn_blocking(|| translate::listed(&ready_translators(&ready_path())))
            .await
            .unwrap_or_default();
    let colorize = tokio::task::spawn_blocking(move || colorize_engines(&machine(&s)))
        .await
        .unwrap_or_default();
    let ocr = [
        (OcrKind::Hayai, "Hayai OCR", "Nhật / Trung / Hàn / Anh"),
        (OcrKind::MangaAr, "Manga OCR AR", "Nhật"),
        (OcrKind::Baberu, "Baberu OCR", "Nhật"),
    ];
    Json(serde_json::json!({
        "ocr": ocr.map(|(kind, label, languages)| serde_json::json!({
            "id": kind.name(), "label": label, "languages": languages,
        })),
        "inpainter": InpaintKind::ALL.map(|kind| serde_json::json!({
            "id": kind.name(), "label": kind.label(), "generative": kind.generative(),
        })),
        "defaultPrompt": PROMPT,
        "translator": translators,
        "defaultTranslator": translate::DEFAULT,
        "colorize": colorize,
        "cutout": cutout_info(),
    }))
}

/// Model tách nền của `/cutout` — `/models`. `missingBytes` chỉ tính file model; hai
/// DLL của ONNX Runtime (vài chục MB) tải thêm nếu manga-v2 chưa từng dùng.
fn cutout_info() -> serde_json::Value {
    let ready = find_asset(cutout::MODEL_FILE, &colorize_dir(), &exe_dir()).is_some();
    serde_json::json!({
        "engine": "toonout",
        "label": "ToonOut (BiRefNet)",
        "bytes": cutout::MODEL_BYTES,
        "missingBytes": if ready { 0 } else { cutout::MODEL_BYTES },
    })
}

/// POST /ocr-page — dò + đọc (+ xoá chữ) cả trang trong một lần.
async fn ocr_page(
    State(s): State<AppState>,
    form: Multipart,
) -> Result<Json<OcrResponse>, AppError> {
    let mut form = read_form(form).await?;
    let img = form.image()?;
    let settings = s.settings();
    let kind = form.ocr_kind(&settings)?;
    let want_inpaint = form.inpaint.unwrap_or(false);
    let how = form.erase(&settings, s.cpu())?;
    let direction = form.direction.clone().unwrap_or_else(|| "auto".into());
    let skip_sfx = form.skip_sfx;
    let threshold = form.text_threshold(&settings)?;

    on_gpu(&s, move |models, state| {
        let total = Instant::now();
        let (iw, ih) = (img.width() as f32, img.height() as f32);

        let started = Instant::now();
        let found = detect(models, &img, skip_sfx, &direction, want_inpaint, threshold)?;
        let detect_ms = started.elapsed().as_millis() as u64;

        let started = Instant::now();
        let page = img.to_rgb8();
        let texts = read(models, state, kind, &crops(&page, &found))?;
        let ocr_ms = started.elapsed().as_millis() as u64;

        let started = Instant::now();
        let (cleaned_image, cleanup) = if want_inpaint {
            let (cleaned, stats) = erase(models, state, &img, &found, &how, None)?;
            (Some(to_data_url_png(&cleaned)?), Some(stats))
        } else {
            (None, None)
        };
        let inpaint_ms = started.elapsed().as_millis() as u64;

        let boxes = found
            .iter()
            .zip(texts)
            .filter(|(_, text)| !text.is_empty())
            .map(|(found, text)| fraction_box(found, text, iw, ih))
            .collect();
        Ok(Json(OcrResponse {
            boxes,
            cleaned_image,
            engine: kind.name(),
            inpainter: want_inpaint.then_some(how.kind.name()),
            cleanup,
            timings: Timings {
                detect_ms,
                ocr_ms,
                inpaint_ms,
                total_ms: total.elapsed().as_millis() as u64,
            },
        }))
    })
    .await
}

/// POST /detect — các box + mặt nạ nét chữ.
async fn detect_handler(
    State(s): State<AppState>,
    form: Multipart,
) -> Result<Json<DetectResponse>, AppError> {
    let mut form = read_form(form).await?;
    let img = form.image()?;
    let settings = s.settings();
    let grow = form.grow.unwrap_or(settings.grow);
    let direction = form.direction.clone().unwrap_or_else(|| "auto".into());
    let skip_sfx = form.skip_sfx;
    let threshold = form.text_threshold(&settings)?;

    on_gpu(&s, move |models, _| {
        let started = Instant::now();
        let (iw, ih) = (img.width() as f32, img.height() as f32);
        let found = detect(models, &img, skip_sfx, &direction, true, threshold)?;
        let (blocks, _) = cleanup_blocks(img.width(), img.height(), &found, grow, None);
        let mask = page_mask(img.width(), img.height(), &blocks);
        let detect_ms = started.elapsed().as_millis() as u64;
        Ok(Json(DetectResponse {
            boxes: found
                .iter()
                .map(|found| fraction_box(found, String::new(), iw, ih))
                .collect(),
            mask: to_data_url_png(&DynamicImage::ImageLuma8(mask))?,
            timings: Timings {
                detect_ms,
                total_ms: detect_ms,
                ..Timings::default()
            },
        }))
    })
    .await
}

/// POST /ocr — đọc đúng các box được đưa vào (người dùng có thể đã sửa).
async fn ocr_handler(
    State(s): State<AppState>,
    form: Multipart,
) -> Result<Json<OcrResponse>, AppError> {
    let mut form = read_form(form).await?;
    let img = form.image()?;
    let kind = form.ocr_kind(&s.settings())?;
    let boxes = form.pixel_boxes(img.width() as f32, img.height() as f32)?;

    on_gpu(&s, move |models, state| {
        let started = Instant::now();
        let page = img.to_rgb8();
        let crops: Vec<DynamicImage> = boxes
            .iter()
            .map(|(_, bbox)| {
                let (left, top, width, height) = pixel_rect(*bbox, page.width(), page.height());
                DynamicImage::ImageRgb8(
                    imageops::crop_imm(&page, left, top, width, height).to_image(),
                )
            })
            .collect();
        let texts = read(models, state, kind, &crops)?;
        let ocr_ms = started.elapsed().as_millis() as u64;
        Ok(Json(OcrResponse {
            boxes: boxes
                .into_iter()
                .zip(texts)
                .map(|((b, _), text)| OcrBox {
                    id: b.id.unwrap_or_else(|| nanoid::nanoid!(10)),
                    text,
                    x: b.x,
                    y: b.y,
                    width: b.width,
                    height: b.height,
                    confidence: 1.0,
                    kind: None,
                    room: None,
                    balloon: None,
                })
                .collect(),
            cleaned_image: None,
            engine: kind.name(),
            inpainter: None,
            cleanup: None,
            timings: Timings {
                ocr_ms,
                total_ms: ocr_ms,
                ..Timings::default()
            },
        }))
    })
    .await
}

/// POST /inpaint — xoá mọi chữ model dò được trên trang.
async fn inpaint_handler(
    State(s): State<AppState>,
    form: Multipart,
) -> Result<Json<InpaintResponse>, AppError> {
    let mut form = read_form(form).await?;
    let img = form.image()?;
    let settings = s.settings();
    let how = form.erase(&settings, s.cpu())?;
    let threshold = form.text_threshold(&settings)?;
    clean(&s, img, how, None, threshold).await
}

/// POST /inpaint-region — chỉ xoá chữ trong các box người dùng chọn.
async fn inpaint_region_handler(
    State(s): State<AppState>,
    form: Multipart,
) -> Result<Json<InpaintResponse>, AppError> {
    let mut form = read_form(form).await?;
    let img = form.image()?;
    let settings = s.settings();
    let how = form.erase(&settings, s.cpu())?;
    let threshold = form.text_threshold(&settings)?;
    let boxes = form
        .pixel_boxes(img.width() as f32, img.height() as f32)?
        .into_iter()
        .map(|(_, bbox)| bbox)
        .collect();
    clean(&s, img, how, Some(boxes), threshold).await
}

async fn clean(
    state: &AppState,
    img: DynamicImage,
    how: Erase,
    only: Option<Vec<[f32; 4]>>,
    text_threshold: f32,
) -> Result<Json<InpaintResponse>, AppError> {
    on_gpu(state, move |models, state| {
        let total = Instant::now();
        let found = detect(models, &img, false, "auto", true, text_threshold)?;
        let detect_ms = total.elapsed().as_millis() as u64;
        let started = Instant::now();
        let (cleaned, stats) = erase(models, state, &img, &found, &how, only.as_deref())?;
        let inpaint_ms = started.elapsed().as_millis() as u64;
        Ok(Json(InpaintResponse {
            cleaned_image: to_data_url_png(&cleaned)?,
            inpainter: how.kind.name(),
            cleanup: stats,
            timings: Timings {
                detect_ms,
                inpaint_ms,
                total_ms: total.elapsed().as_millis() as u64,
                ..Timings::default()
            },
        }))
    })
    .await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TranslateResponse {
    /// Một bản dịch cho mỗi phần tử của `texts`, cùng thứ tự; ô rỗng trả rỗng.
    translations: Vec<String>,
    translator: String,
    /// Tên ngôn ngữ đích đã viết vào lời nhắc.
    target: String,
    /// Model đã được đưa ảnh trang.
    vision: bool,
    /// Số trang lịch sử đã gửi kèm.
    history: usize,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    load_ms: u64,
    translate_ms: u64,
}

/// Ảnh trang thu về cạnh dài `translate::SIGHT`, JPEG base64 — như Koharu đưa
/// cho model đọc ảnh.
fn sight(image: &DynamicImage) -> anyhow::Result<String> {
    let page = image.thumbnail(translate::SIGHT, translate::SIGHT).to_rgb8();
    let mut bytes = Vec::new();
    page.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Jpeg)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

/// POST /translate — dịch chữ của MỘT trang bằng model tại máy.
///
/// Trường (multipart): `texts` = mảng JSON các ô chữ theo thứ tự đọc; tuỳ chọn
/// `target` (thẻ ngôn ngữ) + `targetName` (tên tiếng Anh cho thẻ helper chưa
/// biết), `instructions`, `history` = `[{ texts, translations }]` các trang
/// trước của cùng lượt dịch (gửi từ đầu lượt, helper tự chọn đoạn vừa cửa sổ),
/// `translator`, `vision`, `reasoning`, và `file` = ảnh trang khi dùng vision.
/// Thiếu gì thì lấy ở cấu hình.
/// Một mẩu từ lượt chat đang chạy trên GPU gửi về handler.
enum ChatPiece {
    Text(String),
    End(Result<chat::Finished, chat::ChatError>),
}

fn chat_error(error: chat::ChatError) -> Response {
    let (status, body) = error.openai_error();
    if status.is_server_error() {
        tracing::error!("chat: {body}");
    }
    (status, Json(body)).into_response()
}

/// `GET /v1/models` theo dạng OpenAI: chỉ model đa dụng — model chuyên dịch
/// không trả lời được lời nhắc tự do.
async fn chat_models_handler(State(s): State<AppState>) -> Json<serde_json::Value> {
    let data: Vec<serde_json::Value> = if s.cpu() {
        Vec::new()
    } else {
        translate::CHOICES
            .iter()
            .filter(|choice| !choice.translation)
            .map(|choice| {
                serde_json::json!({
                    "id": chat::chat_reference(choice.id),
                    "object": "model",
                    "owned_by": "mcai-helper",
                })
            })
            .collect()
    };
    Json(serde_json::json!({ "object": "list", "data": data }))
}

/// `POST /v1/chat/completions`: MC-Trans gọi như gọi một máy chủ OpenAI, để mọi
/// việc AI của nó (dịch truyện chữ, trích nhân vật, viết…) chạy trên model tại
/// máy. Chạy trong hàng đợi GPU như mọi việc khác; model chưa nạp thì nạp (lần
/// đầu gồm cả tải về), thay cho model dịch đang nạp.
async fn chat_handler(State(s): State<AppState>, body: axum::body::Bytes) -> Response {
    use chat::ChatError;
    use futures::StreamExt as _;
    if s.cpu() {
        return chat_error(ChatError::Bad(
            "the helper is running on the CPU: no language model (needs a GPU)".into(),
        ));
    }
    let request: chat::ChatRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => return chat_error(ChatError::Bad(format!("invalid JSON body: {error}"))),
    };
    let choice = match chat::general_model(&request.model) {
        Ok(choice) => choice,
        Err(error) => return chat_error(error),
    };
    let built = match chat::completion_request(&request) {
        Ok(built) => built,
        Err(error) => return chat_error(error),
    };
    let reference = chat::chat_reference(choice.id);
    let name = reference.clone();
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |it| it.as_secs());
    let id = format!(
        "chatcmpl-{:x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |it| it.as_nanos())
    );

    // Không chặn: `on_text` chạy bên trong `block_on`, nơi `blocking_send` sẽ
    // panic. Mẩu chữ nhỏ, hàng không giới hạn là đủ. Bên nhận bị drop (kết nối
    // đóng) thì `send` lỗi và lượt chat dừng ở mẩu kế tiếp.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ChatPiece>();
    let state = s.clone();
    tokio::spawn(async move {
        let end = tx.clone();
        let result = on_gpu(&state, move |models, state| {
            if tx.is_closed() {
                return Ok(Err(ChatError::Gone));
            }
            // Model đã nạp (kể cả kèm bộ đọc ảnh, cho comic) thì dùng luôn, khỏi nạp lại.
            let loaded = models.translator.as_ref().is_some_and(|it| it.reference == reference);
            if !loaded && let Err(error) = translator(models, state, &reference, false) {
                return Ok(Err(ChatError::Failed(error)));
            }
            let model = models.translator.as_ref().expect("vừa nạp").model();
            let started = Instant::now();
            let answer = state.runtime.block_on(chat::answer(model, built, |piece| {
                tx.send(ChatPiece::Text(piece.to_owned())).is_ok()
            }));
            if let Ok(finished) = &answer {
                tracing::info!(
                    "chat bằng {reference} trong {:.2}s ({:?} token vào, {:?} token ra, {})",
                    started.elapsed().as_secs_f32(),
                    finished.prompt_tokens,
                    finished.completion_tokens,
                    finished.finish_reason,
                );
            }
            Ok(answer)
        })
        .await;
        let result = result.unwrap_or_else(|AppError(_, message)| {
            Err(ChatError::Failed(anyhow::anyhow!(message)))
        });
        let _ = end.send(ChatPiece::End(result));
    });

    if !request.stream {
        loop {
            match rx.recv().await {
                Some(ChatPiece::Text(_)) => {}
                Some(ChatPiece::End(Ok(finished))) => {
                    return Json(chat::completion_body(&id, created, &name, &finished)).into_response();
                }
                Some(ChatPiece::End(Err(error))) => return chat_error(error),
                None => return chat_error(ChatError::Failed(anyhow::anyhow!("the chat task ended"))),
            }
        }
    }

    // Lỗi trước chữ đầu tiên (nạp model hỏng, quá cửa sổ…) vẫn trả được mã HTTP.
    let first = match rx.recv().await {
        Some(ChatPiece::End(Err(error))) => return chat_error(error),
        None => return chat_error(ChatError::Failed(anyhow::anyhow!("the chat task ended"))),
        Some(piece) => piece,
    };
    let mut head = chat::chunk_body(&id, created, &name, None, None);
    head["choices"][0]["delta"] = serde_json::json!({ "role": "assistant" });
    let event = |value: serde_json::Value| Event::default().data(value.to_string());
    let opening = futures::stream::iter([event(head)]);
    let rest = futures::stream::unfold((Some(first), Some(rx)), move |(pending, rx)| {
        let id = id.clone();
        let name = name.clone();
        async move {
            let mut rx = rx?;
            let piece = match pending {
                Some(piece) => Some(piece),
                None => rx.recv().await,
            };
            let events = match piece {
                Some(ChatPiece::Text(text)) => {
                    let chunk = chat::chunk_body(&id, created, &name, Some(&text), None);
                    return Some((vec![event(chunk)], (None, Some(rx))));
                }
                Some(ChatPiece::End(Ok(finished))) => vec![
                    event(chat::chunk_body(&id, created, &name, None, Some(finished.finish_reason))),
                    Event::default().data("[DONE]"),
                ],
                // Đã gửi chữ rồi: không đổi được mã HTTP, gửi lỗi dạng OpenAI rồi đóng.
                Some(ChatPiece::End(Err(error))) => vec![event(error.openai_error().1)],
                None => vec![event(
                    ChatError::Failed(anyhow::anyhow!("the chat task ended")).openai_error().1,
                )],
            };
            Some((events, (None, None)))
        }
    })
    .flat_map(futures::stream::iter);
    Sse::new(opening.chain(rest).map(Ok::<_, std::convert::Infallible>))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn translate_handler(
    State(s): State<AppState>,
    form: Multipart,
) -> Result<Json<TranslateResponse>, AppError> {
    if s.cpu() {
        return Err(AppError::bad(
            "helper đang chạy bằng CPU: không có model dịch (cần GPU)",
        ));
    }
    let form = read_form(form).await?;
    let settings = s.settings();
    let texts: Vec<String> = serde_json::from_str(
        form.texts
            .as_deref()
            .ok_or_else(|| AppError::bad("thiếu trường 'texts'"))?,
    )
    .map_err(|error| AppError::bad(format!("'texts' phải là mảng JSON các chuỗi: {error}")))?;
    let earlier: Vec<translate::Earlier> = match form.history.as_deref() {
        Some(json) => serde_json::from_str(json)
            .map_err(|error| AppError::bad(format!("'history' không đọc được: {error}")))?,
        None => Vec::new(),
    };

    let reference = form.translator.clone().unwrap_or_else(|| settings.translator.clone());
    let choice = translate::find(&reference)
        .ok_or_else(|| AppError::bad(format!("model dịch '{reference}' không có")))?;
    let tag = form.target.as_deref().unwrap_or(&settings.target);
    let target = translate::target(tag, form.target_name.as_deref()).ok_or_else(|| {
        AppError::bad(format!("ngôn ngữ đích '{tag}' chưa có tên — gửi kèm 'targetName'"))
    })?;
    let instructions = form.instructions.as_deref().unwrap_or(&settings.instructions);
    let reasoning =
        translate::reasoning(form.reasoning.as_deref().unwrap_or(&settings.reasoning))
            .map_err(AppError::bad)?;
    // Bộ đọc ảnh được nạp theo lựa chọn, không theo việc request này có ảnh
    // hay không — kẻo trang có ảnh và trang không ảnh làm model nạp đi nạp lại.
    let images = form.vision.unwrap_or(settings.vision) && choice.vision;
    let system = translate::system(&target.name, instructions);

    // Ô rỗng không gửi đi: schema đòi bản dịch không rỗng cho mọi khoá, model sẽ
    // phải bịa ra chữ.
    let asked: Vec<usize> = (0..texts.len())
        .filter(|&index| !texts[index].trim().is_empty())
        .collect();
    if asked.is_empty() {
        return Ok(Json(TranslateResponse {
            translations: vec![String::new(); texts.len()],
            translator: reference,
            target: target.name,
            vision: false,
            history: 0,
            input_tokens: None,
            output_tokens: None,
            load_ms: 0,
            translate_ms: 0,
        }));
    }

    on_gpu(&s, move |models, state| {
        let image = match (&form.image, images) {
            (Some(image), true) => Some(sight(image)?),
            _ => None,
        };
        let load_ms = translator(models, state, &reference, images)?;
        let model = models.translator.as_ref().expect("vừa nạp");
        let sent: Vec<String> = asked.iter().map(|&index| texts[index].clone()).collect();
        let history = translate::history(earlier);
        let page = translate::Page {
            system,
            target,
            texts: &sent,
            image: image.as_deref(),
            reasoning,
        };
        let started = Instant::now();
        let taken = match state.runtime.block_on(model.translate(&page, &history)) {
            Ok(taken) => taken,
            // Lỗi của riêng trang này (từ chối, bị cắt, thiếu ô): 422, để bên gọi
            // biết trang sau vẫn đáng gửi.
            Err(error) if error.is::<translate::Unusable>() => {
                return Ok(Err(AppError(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!("model không trả lời được trang này: {error:#}"),
                )));
            }
            Err(error) => return Err(error),
        };
        let translate_ms = started.elapsed().as_millis() as u64;
        tracing::info!(
            "dịch {} ô sang {} bằng {reference} trong {:.2}s ({} trang lịch sử, {:?} token vào, {:?} token ra)",
            sent.len(),
            page.target.name,
            started.elapsed().as_secs_f32(),
            taken.history,
            taken.usage.input_tokens,
            taken.usage.output_tokens,
        );
        let mut translations = vec![String::new(); texts.len()];
        for (index, translated) in asked.iter().zip(taken.translations) {
            translations[*index] = translated;
        }
        Ok(Ok(Json(TranslateResponse {
            translations,
            translator: reference,
            target: page.target.name,
            vision: image.is_some(),
            history: taken.history,
            input_tokens: taken.usage.input_tokens,
            output_tokens: taken.usage.output_tokens,
            load_ms,
            translate_ms,
        })))
    })
    .await?
}

// ---------------------------------------------------------------------------
// Tô màu (ONNX Runtime + DirectML, không liên quan tới koharu) — chép từ helper 0.1.x
// ---------------------------------------------------------------------------

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ColorizeResponse {
    colorized_image: String,
}

/// Thư mục `colorize` trong kho: nơi các file của manga-v2 được tải về. Nằm trong
/// kho để mọi thứ helper tải về đi theo một thư mục người dùng chọn (các engine
/// tạo ảnh vốn đã ở `huggingface\` của kho). Đến 0.2.2 nó nằm cạnh file exe;
/// `find_asset` còn tìm ở đó và `move_into_store` dời file sang.
fn colorize_dir() -> PathBuf {
    koharu_runtime::store().join("colorize")
}

/// Thư mục chứa file exe (cùng chỗ với `config.json`).
fn exe_dir() -> PathBuf {
    config_path().parent().map(Path::to_owned).unwrap_or_default()
}

/// Chỗ đang có file `name` của phần tô màu: trong kho (`home`), rồi các chỗ cũ
/// cạnh file exe — `colorize\` của bản ≤ 0.2.2, cạnh exe, `models\`.
fn find_asset(name: &str, home: &Path, exe_dir: &Path) -> Option<PathBuf> {
    [
        home.join(name),
        exe_dir.join("colorize").join(name),
        exe_dir.join(name),
        exe_dir.join("models").join(name),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
}

/// Dời file `old` của thư mục `colorize` cũ vào `home`. Cùng ổ là đổi tên; khác
/// ổ thì chép (vài trăm MB) rồi xoá bản cũ. Không dời được thì dùng tại chỗ —
/// tô màu vẫn chạy, lần sau thử lại. Thư mục cũ rỗng thì xoá.
fn move_into_store(old: &Path, home: &Path) -> PathBuf {
    let Some(name) = old.file_name() else {
        return old.to_owned();
    };
    if old.parent() == Some(home) {
        return old.to_owned();
    }
    let dest = home.join(name);
    let moved = std::fs::create_dir_all(home).is_ok()
        && (std::fs::rename(old, &dest).is_ok() || {
            // Ghi ra file tạm rồi đổi tên: file dở dang không bao giờ mang tên thật.
            let part = home.join(format!("{}.part", name.to_string_lossy()));
            let copied = std::fs::copy(old, &part).is_ok() && std::fs::rename(&part, &dest).is_ok();
            if copied {
                let _ = std::fs::remove_file(old);
            } else {
                let _ = std::fs::remove_file(&part);
            }
            copied
        });
    if !moved {
        tracing::warn!("không dời được {} vào {}; dùng tại chỗ", old.display(), home.display());
        return old.to_owned();
    }
    tracing::info!("dời {} → {}", old.display(), dest.display());
    if let Some(dir) = old.parent()
        && dir.file_name().is_some_and(|n| n == "colorize")
    {
        let _ = std::fs::remove_dir(dir); // chỉ xoá được khi đã rỗng
    }
    dest
}

/// Các thư mục dữ liệu helper 0.1.x có thể đã dùng trên máy này. Người cập nhật
/// từ bản đó đã có sẵn các file tô màu ở một trong các chỗ này.
fn legacy_data_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(root) = std::env::var("MCTRANS_HELPER_ROOT")
        && !root.trim().is_empty()
    {
        dirs.push(PathBuf::from(root.trim()));
    }
    if let Ok(pointer) = std::fs::read_to_string(config_path().with_file_name("data-dir.txt"))
        && !pointer.trim().is_empty()
    {
        dirs.push(PathBuf::from(pointer.trim()));
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        dirs.push(PathBuf::from(local).join("mctrans-ocr-helper"));
    }
    dirs
}

/// Đường dẫn tới file `name` của phần tô màu: bản có sẵn cạnh file exe, bản helper
/// 0.1.x đã tải (chép sang, để thư mục cũ xoá được), hoặc tải về một lần. Blocking.
fn ensure_asset(name: &str) -> anyhow::Result<PathBuf> {
    let home = colorize_dir();
    let exe_dir = exe_dir();
    if let Some(found) = find_asset(name, &home, &exe_dir) {
        // Chỉ file của thư mục `colorize` cũ được dời; file người dùng tự đặt
        // cạnh exe hay trong `models\` để nguyên.
        if found.parent() == Some(exe_dir.join("colorize").as_path()) {
            return Ok(move_into_store(&found, &home));
        }
        return Ok(found);
    }
    std::fs::create_dir_all(&home)
        .with_context(|| format!("không tạo được {}", home.display()))?;
    let dest = home.join(name);
    // Ghi ra file tạm rồi đổi tên: file dở dang không bao giờ mang tên thật.
    let part = home.join(format!("{name}.part"));

    for old in legacy_data_dirs().into_iter().map(|dir| dir.join(name)) {
        if old.is_file() && std::fs::copy(&old, &part).is_ok() {
            std::fs::rename(&part, &dest)?;
            tracing::info!("dùng lại {name} của helper cũ ({})", old.display());
            return Ok(dest);
        }
    }

    let url = format!("{COLORIZE_BASE}/{name}");
    tracing::info!("tải {name} → {}", dest.display());
    let response = ureq::get(&url)
        .call()
        .with_context(|| format!("không tải được {url}"))?;
    let expected: Option<u64> = response
        .header("content-length")
        .and_then(|length| length.parse().ok());
    let mut file = std::fs::File::create(&part)
        .with_context(|| format!("không ghi được {}", part.display()))?;
    let mut reader = progress::Counted::new(response.into_reader(), name, expected.unwrap_or(0));
    let written = std::io::copy(&mut reader, &mut file)
        .with_context(|| format!("tải {name} bị đứt giữa chừng"))?;
    drop(file);
    if let Some(expected) = expected
        && written != expected
    {
        let _ = std::fs::remove_file(&part);
        anyhow::bail!("tải {name} bị đứt giữa chừng ({written} / {expected} byte)");
    }
    std::fs::rename(&part, &dest)?;
    Ok(dest)
}

/// Nạp model tô màu ở lần dùng đầu. Blocking.
fn ensure_colorizer(models: &mut Models) -> anyhow::Result<()> {
    if models.colorizer.is_some() {
        return Ok(());
    }
    ensure_ort_runtime()?;
    let onnx = ensure_asset(COLORIZER_FILE)?;
    tracing::info!("nạp model tô màu {}", onnx.display());
    models.colorizer = Some(colorize::load(&onnx)?);
    Ok(())
}

/// ONNX Runtime bản DirectML cho `ort` (load-dynamic): tải hai DLL ở lần đầu và chỉ
/// cho `ort` đúng file onnxruntime.dll này. Dùng chung cho tô màu và tách nền. Blocking.
fn ensure_ort_runtime() -> anyhow::Result<()> {
    let ort_dll = ensure_asset(ORT_DLL_FILE)?;
    let directml = ensure_asset(DIRECTML_DLL_FILE)?; // onnxruntime tự nạp

    // Chỉ cho `ort` (load-dynamic) file onnxruntime.dll của mình, và thêm thư mục
    // của hai DLL vào PATH để DirectML.dll tải về được tìm thấy trước bản cũ hơn
    // trong System32.
    static RUNTIME: std::sync::Once = std::sync::Once::new();
    RUNTIME.call_once(|| {
        let mut path: Vec<PathBuf> = [&ort_dll, &directml]
            .into_iter()
            .filter_map(|dll| dll.parent().map(Path::to_owned))
            .collect();
        path.dedup();
        path.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()));
        // SAFETY: đổi biến môi trường khi các luồng khác đang chạy là lý do `set_var`
        // là unsafe. Helper 0.1.x làm đúng như vậy ở cùng thời điểm (lần /colorize
        // đầu tiên); ở đây nó chạy một lần, trong lúc giữ khoá model.
        unsafe {
            std::env::set_var("ORT_DYLIB_PATH", &ort_dll);
            if let Ok(joined) = std::env::join_paths(path) {
                std::env::set_var("PATH", joined);
            }
        }
    });
    Ok(())
}

/// File model ToonOut: bản đặt sẵn cạnh exe / trong thư mục tô màu, hoặc tải về một
/// lần — đối chiếu cỡ và sha256 trước khi đặt tên thật. Blocking.
fn ensure_cutout_file() -> anyhow::Result<PathBuf> {
    use sha2::{Digest, Sha256};
    let home = colorize_dir();
    if let Some(found) = find_asset(cutout::MODEL_FILE, &home, &exe_dir()) {
        return Ok(found);
    }
    std::fs::create_dir_all(&home).with_context(|| format!("không tạo được {}", home.display()))?;
    let name = cutout::MODEL_FILE;
    let dest = home.join(name);
    let part = home.join(format!("{name}.part"));
    tracing::info!("tải {name} → {}", dest.display());
    let response = ureq::get(cutout::MODEL_URL)
        .call()
        .with_context(|| format!("không tải được {}", cutout::MODEL_URL))?;
    let file = std::fs::File::create(&part).with_context(|| format!("không ghi được {}", part.display()))?;
    // Băm trong lúc ghi: khỏi đọc lại 492 MB sau khi tải.
    struct Tee<W> {
        file: W,
        hash: Sha256,
    }
    impl<W: std::io::Write> std::io::Write for Tee<W> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = self.file.write(buf)?;
            self.hash.update(&buf[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.file.flush()
        }
    }
    let mut out = Tee { file: std::io::BufWriter::new(file), hash: Sha256::new() };
    let mut reader = progress::Counted::new(response.into_reader(), name, cutout::MODEL_BYTES);
    let written = std::io::copy(&mut reader, &mut out).with_context(|| format!("tải {name} bị đứt giữa chừng"));
    let Tee { mut file, hash } = out;
    let flushed = std::io::Write::flush(&mut file);
    drop(file);
    let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let check = written.and_then(|written| {
        flushed.context("không ghi được file model")?;
        anyhow::ensure!(written == cutout::MODEL_BYTES, "tải {name} bị đứt giữa chừng ({written} / {} byte)", cutout::MODEL_BYTES);
        anyhow::ensure!(digest == cutout::MODEL_SHA256, "file {name} tải về bị hỏng (sha256 không khớp)");
        Ok(())
    });
    if let Err(error) = check {
        let _ = std::fs::remove_file(&part);
        return Err(error);
    }
    std::fs::rename(&part, &dest)?;
    Ok(dest)
}

/// Nạp model tách nền ở lần dùng đầu. Blocking.
fn ensure_cutout(models: &mut Models) -> anyhow::Result<()> {
    if models.cutout.is_some() {
        return Ok(());
    }
    ensure_ort_runtime()?;
    let onnx = ensure_cutout_file()?;
    tracing::info!("nạp model tách nền {}", onnx.display());
    models.cutout = Some(colorize::load(&onnx)?);
    Ok(())
}

#[derive(Serialize)]
struct CutoutResponse {
    /// Ảnh xám PNG cùng cỡ ảnh gửi lên, 255 = nhân vật.
    mask: String,
    width: u32,
    height: u32,
    engine: &'static str,
}

/// POST /cutout (file) → `{ mask, width, height, engine }`: mask nhân vật của ảnh, cùng
/// cỡ ảnh đó (ToonOut, `cutout.rs`). Lần đầu tải model (492 MB). Model sinh ảnh tô màu
/// chiếm gần hết VRAM: chạy không được khi nó đang nạp thì bỏ nó rồi thử lại một lần.
async fn cutout_handler(
    State(s): State<AppState>,
    mut form: Multipart,
) -> Result<Json<CutoutResponse>, AppError> {
    let mut img_bytes: Option<Vec<u8>> = None;
    while let Some(field) = form.next_field().await.map_err(AppError::bad)? {
        if field.name() == Some("file") {
            img_bytes = Some(field.bytes().await.map_err(AppError::bad)?.to_vec());
        }
    }
    let bytes = img_bytes.ok_or_else(|| AppError::bad("thiếu trường 'file'"))?;
    let img = image::load_from_memory(&bytes).map_err(AppError::bad)?;

    on_gpu(&s, move |models, state| {
        ensure_cutout(models)?;
        let session = models.cutout.as_mut().context("model tách nền chưa nạp")?;
        let mask = match cutout::mask(session, &img) {
            Ok(mask) => mask,
            Err(error) if models.painter.is_some() => {
                tracing::warn!("tách nền lỗi khi model tô màu đang nạp ({error:#}) — bỏ model tô màu, thử lại");
                models.painter = None;
                models.cutout = None;
                ensure_cutout(models)?;
                let session = models.cutout.as_mut().context("model tách nền chưa nạp")?;
                cutout::mask(session, &img)?
            }
            Err(error) => return Err(error),
        };
        *state.colorize_last.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
        Ok(CutoutResponse {
            width: mask.width(),
            height: mask.height(),
            mask: to_data_url_png(&DynamicImage::ImageLuma8(mask))?,
            engine: "toonout",
        })
    })
    .await
    .map(Json)
}

/// Nạp bộ lọc nhiễu FFDNet. `ensure_colorizer` đã chuẩn bị ONNX Runtime.
fn ensure_denoiser(models: &mut Models) -> anyhow::Result<()> {
    if models.denoiser.is_some() {
        return Ok(());
    }
    let onnx = ensure_asset(DENOISER_FILE)?;
    tracing::info!("nạp bộ lọc nhiễu {}", onnx.display());
    models.denoiser = Some(colorize::load(&onnx)?);
    Ok(())
}

/// POST /colorize (file[, size, denoise]) — tô màu một trang đen trắng.
/// `size` = cạnh ngắn của ảnh đưa vào model (lớn hơn = nét hơn và chậm hơn; mặc
/// định 768). `denoise=true` chạy FFDNet trước (sạch hơn với bản scan có tram).
/// Dải webtoon dài được cắt thành mảnh (`smart_tiles`) rồi ghép lại.
///
/// THỬ NGHIỆM — `engine=qwen-image` (hoặc `qwen-image-uncensored`) tô bằng model sửa
/// ảnh theo lời nhắc thay cho manga-colorization-v2 (xem recolor.rs):
///   prompt     lời nhắc; vắng thì dùng lời nhắc mặc định
///   reference  (file) ảnh mẫu màu — một trang đã tô, một ảnh nhân vật — đưa cho
///              model trước trang cần tô, để màu nhân vật giống nhau giữa các trang
///   size       cạnh của lưới model vẽ (512–1536, mặc định 1024)
///   merge      "none" (mặc định: ảnh model vẽ, chỉ đưa về cỡ gốc — app đè bản dịch
///              lên bằng ô có nền) | "text" (vùng chữ lấy lại từ trang gốc; model vẽ
///              lại chữ lệch chỗ nên có thể ra chữ đôi, mảng trắng) | "detail" (màu của
///              model, nét của trang gốc — hợp trang nét trơn, có quầng trên trang
///              screentone). Bản 0.2.2 trở về trước mặc định "text".
///   hint       gợi ý màu ("girl blue hair, purple cloth"), ghép vào lời nhắc mặc định
///              của model — PanelPainter cần từ khoá của nó trong lời nhắc, nên người
///              dùng chỉ gõ phần màu. Có `prompt` thì `hint` bị bỏ qua.
async fn colorize_handler(
    State(s): State<AppState>,
    mut form: Multipart,
) -> Result<Json<ColorizeResponse>, AppError> {
    let mut img_bytes: Option<Vec<u8>> = None;
    let mut reference_bytes: Option<Vec<u8>> = None;
    let mut size: Option<u32> = None;
    let mut denoise = false;
    let mut engine: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut merge = "none".to_owned();
    let mut seed: Option<i64> = None;
    let mut hint: Option<String> = None;
    // Tên lượt do người gọi đặt, để `POST /colorize/cancel?job=…` dừng đúng lượt này.
    let mut job_name: Option<String> = None;
    // Không gửi = cài đặt của helper (trang cài đặt); gửi thì request thắng.
    let mut resolution = s.settings().colorize_resolution;
    while let Some(field) = form.next_field().await.map_err(AppError::bad)? {
        match field.name() {
            Some("seed") => seed = field.text().await.map_err(AppError::bad)?.trim().parse().ok(),
            Some("file") => img_bytes = Some(field.bytes().await.map_err(AppError::bad)?.to_vec()),
            Some("reference") => {
                reference_bytes = Some(field.bytes().await.map_err(AppError::bad)?.to_vec())
            }
            Some("size") => size = field.text().await.map_err(AppError::bad)?.trim().parse().ok(),
            Some("denoise") => denoise = field.text().await.map_err(AppError::bad)?.trim() == "true",
            Some("engine") => engine = Some(field.text().await.map_err(AppError::bad)?.trim().to_owned()),
            Some("prompt") => {
                let text = field.text().await.map_err(AppError::bad)?;
                prompt = (!text.trim().is_empty()).then_some(text);
            }
            Some("merge") => merge = field.text().await.map_err(AppError::bad)?.trim().to_owned(),
            Some("hint") => hint = color_hint(&field.text().await.map_err(AppError::bad)?),
            Some("job") => job_name = Some(field.text().await.map_err(AppError::bad)?),
            Some("resolution") => {
                resolution = field.text().await.map_err(AppError::bad)?.trim().to_owned()
            }
            _ => {}
        }
    }
    let bytes = img_bytes.ok_or_else(|| AppError::bad("thiếu trường 'file'"))?;
    let img = image::load_from_memory(&bytes).map_err(AppError::bad)?;
    if !matches!(merge.as_str(), "text" | "detail" | "none") {
        return Err(AppError::bad(format!("merge '{merge}' không có (text | detail | none)")));
    }

    let resolution = panel::Resolution::parse(&resolution).ok_or_else(|| {
        AppError::bad(format!("resolution '{resolution}' không có (standard | high)"))
    })?;
    // Ghi vào sổ trước khi chờ khoá model: lượt đang xếp hàng cũng huỷ được.
    let job = s.colorize_jobs.start(job_name);

    if let Some(preset) = engine.as_deref().and_then(panel::Preset::parse) {
        if s.cpu() {
            return Err(AppError::bad("helper đang chạy bằng CPU: tô màu bằng model sinh ảnh cần GPU"));
        }
        let reference = reference_bytes
            .map(|bytes| image::load_from_memory(&bytes).map_err(AppError::bad))
            .transpose()?
            .map(|image| image.to_rgb8());
        let prompt = prompt.unwrap_or_else(|| panel::prompt(reference.is_some(), hint.as_deref()));
        let side = size.unwrap_or(panel::SIDE).clamp(512, 2048);
        let seed = seed.unwrap_or(panel::SEED);
        let threshold = s.settings().text_threshold;
        return on_gpu(&s, move |models, state| {
            job.check()?;
            let started = Instant::now();
            if models.painter.as_ref().map(panel::Painter::preset) != Some(preset) {
                // Trả VRAM của bộ đang nạp và của các model lớn khác trước.
                models.painter = None;
                if models.inpainter.as_ref().is_some_and(|it| it.kind().generative()) {
                    models.inpainter = None;
                }
                models.translator = None;
                tracing::info!("nạp {} (lần đầu gồm cả tải về)…", preset.label());
                let painter = state.runtime.block_on(panel::Painter::load(preset, state.device))?;
                models.painter = Some(painter);
                tracing::info!("{} đã nạp sau {:.1}s", preset.label(), started.elapsed().as_secs_f32());
            }
            let (w, h) = (img.width(), img.height());
            let mut out = RgbImage::new(w, h);
            let tiles = smart_tiles(&img);
            // Lệnh huỷ tới lúc đang vẽ dừng sd.cpp ngay (bỏ dở các bước còn lại).
            let canceller = models.painter.as_ref().context("model tô màu chưa nạp")?.canceller();
            let _running = job.running(Arc::new(move || canceller.cancel()))?;
            for &(y0, y1) in &tiles {
                job.check()?;
                let tile = img.crop_imm(0, y0, w, y1 - y0);
                // Model chỉ được thấy đen trắng, như lúc nó được huấn luyện.
                let page = DynamicImage::ImageLuma8(tile.to_luma8()).to_rgb8();
                let painter = models.painter.as_ref().context("model tô màu chưa nạp")?;
                let generated = painter
                    .paint(&prompt, &page, reference.as_ref(), side, seed, resolution)
                    .map_err(|error| job.or_cancelled(error))?;
                let colored = colored_tile(models, &tile, &generated, &merge, threshold)?;
                imageops::overlay(&mut out, &colored, 0, y0 as i64);
            }
            job.check()?;
            tracing::info!(
                "tô màu bằng {}: {w}×{h}, {} mảnh, cạnh dài {side}, {}, seed {seed}, {:.1}s",
                preset.name(),
                tiles.len(),
                resolution.name(),
                started.elapsed().as_secs_f32()
            );
            Ok(ColorizeResponse {
                colorized_image: to_data_url_png(&DynamicImage::ImageRgb8(out))?,
            })
        })
        .await
        .map(Json);
    }

    if let Some(name) = engine.as_deref().filter(|name| *name != "manga-v2") {
        let kind = InpaintKind::parse(name)
            .filter(|kind| matches!(kind, InpaintKind::QwenImage | InpaintKind::QwenImageUncensored))
            .ok_or_else(|| AppError::bad(format!("'{name}' không tô màu được (manga-v2 | qwen-image | qwen-image-uncensored | panelpainter | panelpainter-aio)")))?;
        if s.cpu() {
            return Err(AppError::bad("helper đang chạy bằng CPU: tô màu bằng model sinh ảnh cần GPU"));
        }
        let reference = reference_bytes
            .map(|bytes| image::load_from_memory(&bytes).map_err(AppError::bad))
            .transpose()?;
        let prompt = prompt.unwrap_or_else(|| recolor::prompt(reference.is_some(), hint.as_deref()));
        let side = size.unwrap_or(1024).clamp(512, 1536);
        let threshold = s.settings().text_threshold;
        return on_gpu(&s, move |models, state| {
            // Model của koharu-ml không có lệnh dừng giữa chừng: huỷ có hiệu lực trước khi
            // chạy và giữa các mảnh.
            job.check()?;
            let started = Instant::now();
            let (w, h) = (img.width(), img.height());
            let mut out = RgbImage::new(w, h);
            let tiles = smart_tiles(&img);
            for &(y0, y1) in &tiles {
                job.check()?;
                let tile = img.crop_imm(0, y0, w, y1 - y0);
                // Lưới không lớn hơn chính mảnh ảnh.
                let area = (f64::from(w) * f64::from(y1 - y0)).sqrt();
                let side = side.min(area.round() as u32);
                let mut images: Vec<DynamicImage> = reference.iter().cloned().collect();
                // Model chỉ được thấy đen trắng: trang còn sót chút màu (bản scan ngả
                // vàng, trang đã có màu) thì nó giữ màu đó thay vì tô.
                images.push(DynamicImage::ImageLuma8(tile.to_luma8()));
                let model = inpainter(models, state, kind)?;
                let generated = model.edit(&prompt, &images, side)?;
                let colored = colored_tile(models, &tile, &generated, &merge, threshold)?;
                imageops::overlay(&mut out, &colored, 0, y0 as i64);
            }
            job.check()?;
            tracing::info!(
                "tô màu bằng {}: {w}×{h}, {} mảnh, lưới {side}, {:.1}s",
                kind.label(),
                tiles.len(),
                started.elapsed().as_secs_f32()
            );
            Ok(ColorizeResponse {
                colorized_image: to_data_url_png(&DynamicImage::ImageRgb8(out))?,
            })
        })
        .await
        .map(Json);
    }
    // `fit32` trong colorize.rs làm tròn lên bội số của 32.
    let short = size.unwrap_or(768).clamp(384, 1536);

    on_gpu(&s, move |models, state| {
        job.check()?;
        ensure_colorizer(models)?;
        if denoise {
            ensure_denoiser(models)?;
        }
        let Models { colorizer, denoiser, .. } = models;
        let colorizer = colorizer.as_mut().context("model tô màu chưa nạp")?;
        let mut denoiser = if denoise { denoiser.as_mut() } else { None };

        let (w, h) = (img.width(), img.height());
        let mut out = RgbImage::new(w, h);
        for (y0, y1) in smart_tiles(&img) {
            job.check()?;
            let tile = img.crop_imm(0, y0, w, y1 - y0);
            let colored = colorize::colorize_tile(colorizer, denoiser.as_deref_mut(), &tile, short)?;
            imageops::overlay(&mut out, &colored, 0, y0 as i64);
        }
        // Giữ model qua các trang liên tiếp; bộ đếm không dùng tính từ đây.
        *state.colorize_last.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
        Ok(ColorizeResponse {
            colorized_image: to_data_url_png(&DynamicImage::ImageRgb8(out))?,
        })
    })
    .await
    .map(Json)
}

/// `POST /colorize/cancel[?job=…]` → `{ cancelled }`: dừng lượt /colorize mang tên `job`
/// (trường `job` của nó), hoặc mọi lượt khi không có `job`. Lượt đang chờ khoá model không
/// chạy nữa; lượt đang vẽ bằng PanelPainter dừng sd.cpp ngay, các model khác dừng ở mảnh
/// ảnh kế tiếp. Lượt bị dừng trả 409 `{ "error": "cancelled" }`. `cancelled` là số lượt
/// vừa bị đánh dấu (0: không còn lượt nào như thế — đã xong, hoặc tên sai).
async fn colorize_cancel_handler(
    State(s): State<AppState>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Json<serde_json::Value> {
    let name = query.get("job").map(String::as_str);
    let cancelled = s.colorize_jobs.cancel(name);
    if cancelled > 0 {
        tracing::info!("huỷ {cancelled} lượt tô màu{}", name.map(|n| format!(" ({n})")).unwrap_or_default());
        // sd.cpp quên lệnh dừng khi một lần vẽ bắt đầu: gọi lại vài lần cho lượt còn chạy.
        let jobs = s.colorize_jobs.clone();
        tokio::spawn(async move {
            for _ in 0..10 {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                if !jobs.poke() {
                    break;
                }
            }
        });
    }
    Json(serde_json::json!({ "cancelled": cancelled }))
}

// ---------------------------------------------------------------------------
// Cập nhật, khởi động lại
// ---------------------------------------------------------------------------

async fn update_check() -> Result<Json<serde_json::Value>, AppError> {
    let (current, latest) = tokio::task::spawn_blocking(update::check_latest)
        .await
        .map_err(AppError::internal)?
        .map_err(|error| AppError::internal(format!("{error:#}")))?;
    let available = update::newer(&current, &latest);
    Ok(Json(serde_json::json!({ "current": current, "latest": latest, "available": available })))
}

/// POST /update — tải bản mới nhất, thay file exe rồi tự khởi động lại.
async fn update_apply() -> Result<Json<serde_json::Value>, AppError> {
    // Được quản lý: app đã ghi hash của file exe và sẽ từ chối chạy một file khác,
    // nên chỉ app được thay nó.
    if update::managed() {
        return Err(AppError::managed());
    }
    let version = tokio::task::spawn_blocking(update::run_self_update)
        .await
        .map_err(AppError::internal)?
        .map_err(|error| AppError::internal(format!("{error:#}")))?;
    tokio::spawn(async {
        // Để câu trả lời HTTP đi hết đã.
        tokio::time::sleep(std::time::Duration::from_millis(800)).await;
        tracing::info!("đã cài bản mới — khởi động lại");
        update::relaunch_and_exit();
    });
    Ok(Json(serde_json::json!({ "ok": true, "version": version, "restarting": true })))
}

/// POST /restart — chạy lại helper. Chờ request đang dùng GPU xong đã.
async fn restart_handler(State(s): State<AppState>) -> Json<serde_json::Value> {
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        let _ = tokio::task::spawn_blocking(move || {
            let _busy = s.models.lock().unwrap_or_else(|e| e.into_inner());
            tracing::info!("khởi động lại theo yêu cầu từ trang cài đặt");
            update::relaunch_and_exit();
        })
        .await;
    });
    Json(serde_json::json!({ "ok": true, "restarting": true }))
}

// ---------------------------------------------------------------------------
// Lỗi
// ---------------------------------------------------------------------------

struct AppError(StatusCode, String);

impl AppError {
    fn bad(e: impl ToString) -> Self {
        AppError(StatusCode::BAD_REQUEST, e.to_string())
    }

    fn internal(e: impl ToString) -> Self {
        AppError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
    }

    /// 409 `{ "error": "cancelled" }`: lượt /colorize đã bị `POST /colorize/cancel` dừng.
    fn cancelled() -> Self {
        AppError(StatusCode::CONFLICT, jobs::Cancelled.to_string())
    }

    /// 409 cho `POST /update` khi helper do ứng dụng MCAI quản lý.
    fn managed() -> Self {
        AppError(StatusCode::CONFLICT, MANAGED_ERROR.to_string())
    }
}

/// Mã lỗi (trường `error`) của 409 khi được quản lý; lời giải thích ở trường `message`.
const MANAGED_ERROR: &str = "managed";

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        if self.0.is_server_error() {
            tracing::error!("{} -> {}", self.0, self.1);
        }
        if self.0 == StatusCode::CONFLICT && self.1 == MANAGED_ERROR {
            let body = serde_json::json!({ "error": MANAGED_ERROR, "message": update::MANAGED_UPDATE_MESSAGE });
            return (self.0, Json(body)).into_response();
        }
        (self.0, Json(serde_json::json!({ "error": self.1 }))).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(bbox: [f32; 4], mask: Mask) -> Found {
        Found {
            bbox,
            score: 0.9,
            sfx: false,
            mask,
            balloon: None,
            room: None,
            panel: None,
            reach: [0.0; 2],
        }
    }

    fn filled(x: u32, y: u32, width: u32, height: u32) -> Mask {
        Mask {
            x,
            y,
            width,
            height,
            pixels: vec![255; (width * height) as usize],
        }
    }

    #[test]
    fn a_normal_page_is_one_tile_and_a_strip_is_cut_into_page_like_tiles() {
        let page = DynamicImage::new_rgb8(1000, 1500);
        assert_eq!(smart_tiles(&page), vec![(0, 1500)]);

        let strip = DynamicImage::new_rgb8(720, 14940);
        let tiles = smart_tiles(&strip);
        assert!(tiles.len() > 5);
        assert_eq!(tiles.first().unwrap().0, 0);
        assert_eq!(tiles.last().unwrap().1, 14940);
        for pair in tiles.windows(2) {
            assert_eq!(pair[0].1, pair[1].0, "các dải phải nối liền nhau");
        }
        for (y0, y1) in tiles {
            assert!(y1 - y0 <= 720 * 2, "dải {y0}..{y1} quá cao");
        }
    }

    #[test]
    fn pixel_rect_stays_inside_the_page_and_is_never_empty() {
        assert_eq!(pixel_rect([10.2, 20.7, 30.1, 40.0], 100, 100), (10, 20, 21, 20));
        assert_eq!(pixel_rect([-5.0, -5.0, 500.0, 500.0], 100, 80), (0, 0, 100, 80));
        let (left, top, width, height) = pixel_rect([300.0, 300.0, 300.0, 300.0], 100, 80);
        assert!(left < 100 && top < 80 && width >= 1 && height >= 1);
    }

    #[test]
    fn a_neighbours_glyphs_inside_the_crop_are_blanked_but_its_own_are_kept() {
        // Trang trắng; khối 0 có nét đen ở (2..4, 2..4), khối 1 có nét đen ở
        // (6..8, 2..4) nằm trong box của khối 0.
        let mut page = RgbImage::from_pixel(10, 6, Rgb([255, 255, 255]));
        for (x0, x1) in [(2, 4), (6, 8)] {
            for y in 2..4 {
                for x in x0..x1 {
                    page.put_pixel(x, y, Rgb([0, 0, 0]));
                }
            }
        }
        let found = vec![
            found([0.0, 0.0, 10.0, 6.0], filled(2, 2, 2, 2)),
            found([6.0, 2.0, 8.0, 4.0], filled(6, 2, 2, 2)),
        ];
        let crop = crops(&page, &found).remove(0).to_rgb8();
        assert_eq!(crop.get_pixel(2, 2), &Rgb([0, 0, 0]), "nét của chính nó giữ nguyên");
        assert_eq!(crop.get_pixel(6, 2), &Rgb([255, 255, 255]), "nét của khối bên cạnh bị tô");
    }

    #[test]
    fn the_mask_is_the_glyphs_grown_and_a_box_without_glyphs_is_filled_whole() {
        let found = vec![found([10.0, 10.0, 14.0, 14.0], filled(10, 10, 4, 4))];
        let (blocks, left) = cleanup_blocks(40, 40, &found, 2, None);
        let whole = page_mask(40, 40, &blocks);
        assert_eq!(whole.get_pixel(8, 8)[0], 255, "nới 2 px");
        assert_eq!(whole.get_pixel(7, 7)[0], 0);
        assert!(left.pixels().all(|pixel| pixel[0] == 0), "không chọn box thì xoá hết");

        // Box đầu trùm nửa trái của khối chữ; box thứ hai không có nét nào.
        let only = [[9.0, 9.0, 12.0, 15.0], [25.0, 25.0, 30.0, 30.0]];
        let (blocks, left) = cleanup_blocks(40, 40, &found, 0, Some(&only));
        let region = page_mask(40, 40, &blocks);
        assert_eq!(region.get_pixel(11, 11)[0], 255, "nét chữ trong box");
        assert_eq!(region.get_pixel(9, 9)[0], 0, "phần box không có nét");
        assert_eq!(region.get_pixel(13, 11)[0], 0, "nét chữ ngoài box không bị xoá");
        assert_eq!(left.get_pixel(13, 11)[0], 255, "…nhưng được ghi là chữ còn lại trên trang");
        assert_eq!(region.get_pixel(27, 27)[0], 255, "box không có nét nào thì xoá cả box");
        assert_eq!(blocks[0].rect, cleanup::Rect { x: 10, y: 10, width: 2, height: 4 });
    }

    #[test]
    fn a_color_hint_is_one_clean_line() {
        assert_eq!(color_hint("  girl blue hair,\npurple cloth. "), Some("girl blue hair, purple cloth".to_owned()));
        assert_eq!(color_hint("a\0b"), Some("a b".to_owned()));
        assert_eq!(color_hint(" . "), None);
        assert_eq!(color_hint(&"x".repeat(1000)).map(|hint| hint.chars().count()), Some(HINT_MAX_CHARS));
    }

    #[test]
    fn a_store_folder_is_a_full_path_or_nothing() {
        assert_eq!(store_folder(""), Ok(None));
        assert_eq!(store_folder("  \t"), Ok(None), "chỉ khoảng trắng: mặc định");
        assert_eq!(store_folder("\"\""), Ok(None));
        let full = if cfg!(windows) { "D:\\mctrans models" } else { "/srv/mctrans models" };
        assert_eq!(store_folder(full), Ok(Some(PathBuf::from(full))));
        // "Copy as path" của Explorer kèm dấu nháy; ô nhập hay dính khoảng trắng.
        assert_eq!(store_folder(&format!("  \"{full}\" ")), Ok(Some(PathBuf::from(full))));
        // Đường dẫn tương đối tính từ thư mục helper đang đứng: không nhận.
        assert!(store_folder("models").is_err());
        assert!(store_folder("..\\models").is_err());
        #[cfg(windows)]
        assert!(store_folder("\\models").is_err(), "thiếu tên ổ");
    }

    #[test]
    fn a_folder_that_can_be_written_is_created_and_left_empty() {
        let root = std::env::temp_dir().join(format!("mctrans-store-{}", nanoid::nanoid!(8)));
        let folder = root.join("a").join("b");
        assert_eq!(writable(&folder), Ok(()));
        assert!(folder.is_dir());
        assert_eq!(std::fs::read_dir(&folder).expect("đọc được").count(), 0, "file thử đã xoá");
        // Một FILE đứng ở chỗ thư mục: không tạo được.
        let file = root.join("file");
        std::fs::write(&file, b"").expect("ghi được");
        assert!(writable(&file.join("store")).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_colour_file_from_beside_the_exe_moves_into_the_store() {
        let root = std::env::temp_dir().join(format!("mctrans-colorize-{}", nanoid::nanoid!(8)));
        let exe = root.join("helper");
        let home = exe.join("store").join("colorize");
        let old_dir = exe.join("colorize");
        std::fs::create_dir_all(&old_dir).expect("tạo được");
        std::fs::write(old_dir.join("colorizer.onnx"), b"onnx").expect("ghi được");

        let found = find_asset("colorizer.onnx", &home, &exe).expect("thấy file ở chỗ cũ");
        assert_eq!(found, old_dir.join("colorizer.onnx"));
        let used = move_into_store(&found, &home);
        assert_eq!(used, home.join("colorizer.onnx"));
        assert_eq!(std::fs::read(&used).expect("đọc được"), b"onnx");
        assert!(!old_dir.exists(), "thư mục cũ đã rỗng thì xoá");
        // Lần sau thấy ngay trong kho.
        assert_eq!(find_asset("colorizer.onnx", &home, &exe), Some(home.join("colorizer.onnx")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_colour_file_that_cannot_move_is_used_where_it_is() {
        let root = std::env::temp_dir().join(format!("mctrans-colorize-{}", nanoid::nanoid!(8)));
        let exe = root.join("helper");
        let old_dir = exe.join("colorize");
        std::fs::create_dir_all(&old_dir).expect("tạo được");
        std::fs::write(old_dir.join("DirectML.dll"), b"dll").expect("ghi được");
        // Một FILE đứng ở chỗ thư mục kho: không tạo được thư mục đích.
        std::fs::write(exe.join("store"), b"").expect("ghi được");
        let home = exe.join("store").join("colorize");

        let old = old_dir.join("DirectML.dll");
        assert_eq!(move_into_store(&old, &home), old);
        assert_eq!(std::fs::read(&old).expect("vẫn còn"), b"dll");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn colour_files_are_looked_for_in_the_store_first_then_beside_the_exe() {
        let root = std::env::temp_dir().join(format!("mctrans-colorize-{}", nanoid::nanoid!(8)));
        let exe = root.join("helper");
        let home = root.join("D").join("store").join("colorize");
        assert_eq!(find_asset("onnxruntime.dll", &home, &exe), None);
        std::fs::create_dir_all(exe.join("models")).expect("tạo được");
        std::fs::write(exe.join("models").join("onnxruntime.dll"), b"").expect("ghi được");
        assert_eq!(find_asset("onnxruntime.dll", &home, &exe), Some(exe.join("models").join("onnxruntime.dll")));
        std::fs::write(exe.join("onnxruntime.dll"), b"").expect("ghi được");
        assert_eq!(find_asset("onnxruntime.dll", &home, &exe), Some(exe.join("onnxruntime.dll")));
        std::fs::create_dir_all(&home).expect("tạo được");
        std::fs::write(home.join("onnxruntime.dll"), b"").expect("ghi được");
        assert_eq!(find_asset("onnxruntime.dll", &home, &exe), Some(home.join("onnxruntime.dll")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn only_the_helpers_own_page_may_move_the_store() {
        // Chương trình trên máy (curl, script): không có Origin.
        assert!(own_page(None, Some("127.0.0.1:7842")));
        assert!(own_page(None, None));
        // Trang cài đặt của helper, ở mọi cách gọi địa chỉ loopback.
        assert!(own_page(Some("http://127.0.0.1:7842"), Some("127.0.0.1:7842")));
        assert!(own_page(Some("http://localhost:7843"), Some("localhost:7843")));
        assert!(own_page(Some("http://[::1]:7842"), Some("[::1]:7842")));
        // MC-Trans, extension, một trang bất kỳ: origin khác.
        assert!(!own_page(Some("https://mcai.onl"), Some("127.0.0.1:7842")));
        assert!(!own_page(Some("http://localhost:3000"), Some("127.0.0.1:7842")));
        assert!(!own_page(Some("chrome-extension://abcdef"), Some("127.0.0.1:7842")));
        assert!(!own_page(Some("null"), Some("127.0.0.1:7842")));
        assert!(!own_page(Some("http://127.0.0.1:7842"), None));
        // DNS rebinding: tên miền lạ trỏ về 127.0.0.1 — Origin khớp Host nhưng
        // không phải loopback.
        assert!(!own_page(Some("http://evil.example:7842"), Some("evil.example:7842")));
        assert!(!own_page(Some("http://127.0.0.1.evil.example:7842"), Some("127.0.0.1.evil.example:7842")));
    }

    #[test]
    fn settings_survive_a_restart_and_a_bad_file_falls_back_to_the_defaults() {
        let path = std::env::temp_dir().join(format!("mctrans-next-{}.json", nanoid::nanoid!(8)));
        assert_eq!(Settings::load(&path).inpainter, "lama", "chưa có file: mặc định");

        let chosen = Settings {
            ocr: "baberu".into(),
            inpainter: "flux3-klein".into(),
            prompt: "xoá hết chữ".into(),
            flat: false,
            grow: 5,
            text_threshold: 0.15,
            translator: "koharu/hy-mt3-7b".into(),
            target: "zh-TW".into(),
            instructions: "Giữ nguyên tên riêng.".into(),
            vision: true,
            reasoning: "off".into(),
            colorize_resolution: "high".into(),
            store: "D:\\mctrans-models".into(),
        };
        chosen.save(&path).expect("ghi được");
        assert_eq!(Settings::load(&path).store, "D:\\mctrans-models");
        let loaded = Settings::load(&path);
        assert_eq!(
            (loaded.translator.as_str(), loaded.target.as_str(), loaded.vision, loaded.reasoning.as_str()),
            ("koharu/hy-mt3-7b", "zh-TW", true, "off")
        );
        assert_eq!(loaded.instructions, "Giữ nguyên tên riêng.");
        assert_eq!(loaded.colorize_resolution, "high");
        assert_eq!(
            (loaded.ocr.as_str(), loaded.inpainter.as_str(), loaded.prompt.as_str(), loaded.flat, loaded.grow),
            ("baberu", "flux3-klein", "xoá hết chữ", false, 5)
        );

        // Tên model lạ về mặc định; trường thiếu lấy mặc định; phần còn lại giữ.
        std::fs::write(&path, r#"{"ocr":"paddle","inpainter":"aot","grow":7}"#).expect("ghi được");
        let loaded = Settings::load(&path);
        assert_eq!((loaded.ocr.as_str(), loaded.inpainter.as_str(), loaded.grow), ("hayai", "lama", 7));
        assert_eq!(loaded.text_threshold, TEXT_THRESHOLD, "file cũ chưa có ngưỡng: mặc định");
        assert_eq!(loaded.colorize_resolution, "standard", "file cũ chưa có độ phân giải tô màu");

        // Ngưỡng ngoài khoảng (sửa tay) về mặc định.
        std::fs::write(&path, r#"{"textThreshold":0}"#).expect("ghi được");
        assert_eq!(Settings::load(&path).text_threshold, TEXT_THRESHOLD);
        assert!(loaded.flat && loaded.prompt == PROMPT);
        assert_eq!(loaded.translator, translate::DEFAULT, "file cũ chưa có model dịch");
        assert_eq!(loaded.target, "vi");

        // Model dịch của nhà cung cấp khác, thẻ ngôn ngữ lạ, mức suy luận lạ: về mặc định.
        std::fs::write(
            &path,
            r#"{"translator":"openai/gpt-5.5","target":"tlh","reasoning":"rất nhiều","vision":true}"#,
        )
        .expect("ghi được");
        let loaded = Settings::load(&path);
        assert_eq!(
            (loaded.translator.as_str(), loaded.target.as_str(), loaded.reasoning.as_str(), loaded.vision),
            (translate::DEFAULT, "vi", "", true)
        );

        std::fs::write(&path, "không phải JSON").expect("ghi được");
        assert_eq!(Settings::load(&path).grow, 3);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_translator_that_loaded_once_is_remembered_without_its_quantization() {
        let path = std::env::temp_dir().join(format!("mctrans-ready-{}.json", nanoid::nanoid!(8)));
        assert!(ready_translators(&path).is_empty());
        mark_ready(&path, "koharu/index-translate-9b:Q8_0");
        mark_ready(&path, "koharu/index-translate-9b");
        mark_ready(&path, "koharu/hy-mt3-7b");
        assert_eq!(ready_translators(&path), ["koharu/index-translate-9b", "koharu/hy-mt3-7b"]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn every_inpainter_has_an_id_that_parses_back() {
        for kind in InpaintKind::ALL {
            assert_eq!(InpaintKind::parse(kind.name()), Some(kind));
        }
        assert_eq!(InpaintKind::parse("lama"), Some(InpaintKind::Lama));
        assert_eq!(InpaintKind::parse("khong-co"), None);
        assert!(!InpaintKind::Lama.generative() && InpaintKind::Flux3Klein.generative());
    }
}
