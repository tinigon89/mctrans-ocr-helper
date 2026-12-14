//! Bản THỬ NGHIỆM của MC-Trans OCR helper trên koharu mới (libtorch).
//!
//! Mục đích duy nhất: so với helper đang phát hành (Candle, cổng 7842) trên cùng
//! một trang — chất lượng dò / đọc chữ / xoá chữ, tốc độ, VRAM, dung lượng tải.
//! Không có cấu hình lưu đĩa, tự cập nhật, tô màu.
//!
//! Cùng định dạng trả về với helper cũ, nên MC-Trans dùng được ngay khi trỏ
//! "helper URL" sang cổng này:
//!   GET  /                -> trang test (so hai bản cạnh nhau)
//!   GET  /health          -> { ok, name, version, device, … }
//!   GET  /config, POST /config -> { ocr, grow } (chỉ giữ trong bộ nhớ)
//!   POST /ocr-page        (file[, inpaint, direction, skipSfx, ocr, grow]) -> { boxes, cleanedImage? }
//!   POST /detect          (file[, direction, skipSfx])                    -> { boxes, mask }
//!   POST /ocr             (file, boxes[, ocr])                            -> { boxes }
//!   POST /inpaint         (file[, grow])                                  -> { cleanedImage }
//!   POST /inpaint-region  (file, boxes[, grow])                           -> { cleanedImage }
//!
//! Model: Koharu Layout HighRes (dò chữ + tiếng động + mặt nạ glyph, một model),
//! OCR chọn trong Hayai (ja/zh/ko/en) / manga-ocr-ar (ja) / Baberu (ja), LaMa.

use std::{
    io::Cursor,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::Context;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State},
    http::{HeaderValue, Request, StatusCode},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use base64::Engine as _;
use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage, imageops};
use imageproc::{distance_transform::Norm, morphology::dilate};
use koharu_ml::{
    baberu_ocr::BaberuOcr,
    hayai_ocr::HayaiOcr,
    koharu_layout_highres::{Kind, KoharuLayoutHighres, Mask, Options},
    lama::Lama,
    manga_ocr_ar::MangaOcrAr,
};
use koharu_runtime::Device;
use serde::{Deserialize, Serialize};
use tower_http::cors::CorsLayer;

/// Cổng khác helper cũ (7842) để hai bản chạy song song.
const BIND: &str = "127.0.0.1:7843";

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

/// Model dò luôn có sẵn; các model còn lại nạp ở lần dùng đầu tiên (lần đó
/// gồm cả thời gian tải trọng số về).
struct Models {
    layout: KoharuLayoutHighres,
    hayai: Option<HayaiOcr>,
    manga: Option<MangaOcrAr>,
    baberu: Option<BaberuOcr>,
    lama: Option<Lama>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct Settings {
    /// "hayai" | "manga-ocr-ar" | "baberu" — dùng khi request không gửi `ocr`
    /// (MC-Trans không gửi).
    ocr: String,
    /// Mặt nạ xoá chữ nới ra bao nhiêu pixel quanh nét chữ. 3 là mặc định
    /// của koharu.
    grow: u8,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ocr: OcrKind::Hayai.name().into(),
            grow: 3,
        }
    }
}

#[derive(Clone)]
struct AppState {
    device: &'static Device,
    models: Arc<Mutex<Models>>,
    settings: Arc<Mutex<Settings>>,
    runtime: tokio::runtime::Handle,
}

impl AppState {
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
    .map_err(|error| AppError::internal(format!("{error:#}")))
}

// ---------------------------------------------------------------------------
// Khởi động
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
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

    // Giữ cổng trước khi tải / nạp bất cứ thứ gì: nếu cổng bận thì báo ngay.
    let bind = std::env::var("MCTRANS_HELPER_BIND").unwrap_or_else(|_| BIND.to_string());
    let listener = tokio::net::TcpListener::bind(&bind)
        .await
        .with_context(|| format!("không mở được {bind} (đã có bản khác đang chạy?)"))?;

    // Lần chạy đầu: tải CUDA 13.3, libtorch, llama.cpp, stable-diffusion.cpp
    // vào kho của koharu (thư mục cache của người dùng) — vài GB.
    tracing::info!("chuẩn bị GPU (lần đầu sẽ tải các thư viện native, có thể lâu)…");
    let started = Instant::now();
    let device = koharu_runtime::device().await.context("không dùng được GPU")?;
    tracing::info!(
        "GPU: {} ({:?}) — sẵn sàng sau {:.1}s",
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
            lama: None,
        })),
        settings: Arc::new(Mutex::new(Settings::default())),
        runtime: tokio::runtime::Handle::current(),
    };

    let app = Router::new()
        .route("/", get(test_page))
        .route("/health", get(health))
        .route("/config", get(get_config).post(post_config))
        .route("/ocr-page", post(ocr_page))
        .route("/detect", post(detect_handler))
        .route("/ocr", post(ocr_handler))
        .route("/inpaint", post(inpaint_handler))
        .route("/inpaint-region", post(inpaint_region_handler))
        .route("/colorize", post(colorize_handler))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .layer(CorsLayer::very_permissive())
        .layer(middleware::from_fn(add_pna_header))
        .with_state(state);

    tracing::info!("bản thử koharu mới: http://{bind}  (mở trong trình duyệt để test)");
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
/// theo vị trí box.
fn detect(
    models: &Models,
    img: &DynamicImage,
    skip_sfx: bool,
    direction: &str,
) -> anyhow::Result<Vec<Found>> {
    let options = Options {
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
        let layout = models
            .layout
            .inference(tile, &options)?
            .layout(&tile.to_rgb8());
        for lettering in layout.lettering {
            let sfx = lettering.kind == Kind::Onomatopoeia;
            if sfx && skip_sfx {
                continue;
            }
            let [x1, top, x2, bottom] = lettering.bbox;
            let mut mask = lettering.mask;
            mask.y += y0;
            found.push(Found {
                bbox: [x1, top + y0 as f32, x2, bottom + y0 as f32],
                score: lettering.score,
                sfx,
                mask,
            });
        }
    }
    if matches!(direction, "ltr" | "rtl") {
        let rtl = direction == "rtl";
        found.sort_by(|a, b| order_key(a.bbox, rtl).total_cmp(&order_key(b.bbox, rtl)));
    }
    Ok(found)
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

/// Mặt nạ cả trang (trắng = xoá): nét chữ của mọi khối, nới thêm `grow` pixel.
/// `only`, nếu có, giới hạn trong các box đó; box nào model không thấy nét chữ
/// thì xoá cả box (người dùng đã chỉ vào nó).
fn text_mask(
    width: u32,
    height: u32,
    found: &[Found],
    grow: u8,
    only: Option<&[[f32; 4]]>,
) -> GrayImage {
    let mut mask = GrayImage::new(width, height);
    for item in found {
        let glyphs = &item.mask;
        if glyphs.width == 0 {
            continue;
        }
        for (index, _) in glyphs.pixels.iter().enumerate().filter(|(_, v)| **v != 0) {
            let x = glyphs.x + index as u32 % glyphs.width;
            let y = glyphs.y + index as u32 / glyphs.width;
            if x < width && y < height {
                mask.put_pixel(x, y, Luma([u8::MAX]));
            }
        }
    }
    if let Some(boxes) = only {
        let mut kept = GrayImage::new(width, height);
        for &bbox in boxes {
            let (left, top, w, h) = pixel_rect(bbox, width, height);
            let mut any = false;
            for y in top..top + h {
                for x in left..left + w {
                    if mask.get_pixel(x, y)[0] != 0 {
                        kept.put_pixel(x, y, Luma([u8::MAX]));
                        any = true;
                    }
                }
            }
            if !any {
                for y in top..top + h {
                    for x in left..left + w {
                        kept.put_pixel(x, y, Luma([u8::MAX]));
                    }
                }
            }
        }
        mask = kept;
    }
    if grow > 0 {
        mask = dilate(&mask, Norm::LInf, grow);
    }
    mask
}

/// Trang đã xoá chữ dưới `mask`. Mặt nạ rỗng thì trả lại trang gốc, không nạp model.
fn inpaint(
    models: &mut Models,
    state: &AppState,
    img: &DynamicImage,
    mask: &GrayImage,
) -> anyhow::Result<DynamicImage> {
    if mask.pixels().all(|pixel| pixel[0] == 0) {
        return Ok(img.clone());
    }
    if models.lama.is_none() {
        let started = Instant::now();
        tracing::info!("nạp LaMa (lần đầu gồm cả tải về)…");
        let lama = state
            .runtime
            .block_on(Lama::load(state.device))
            .context("không nạp được LaMa")?;
        tracing::info!("LaMa đã nạp sau {:.1}s", started.elapsed().as_secs_f32());
        models.lama = Some(lama);
    }
    let cleaned = models.lama.as_ref().expect("vừa nạp").inference(img, mask)?;
    Ok(DynamicImage::ImageRgb8(cleaned))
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
    timings: Timings,
}

fn fraction_box(found: &Found, text: String, iw: f32, ih: f32) -> OcrBox {
    let [x1, y1, x2, y2] = found.bbox;
    OcrBox {
        id: nanoid::nanoid!(10),
        text,
        x: x1 / iw,
        y: y1 / ih,
        width: (x2 - x1) / iw,
        height: (y2 - y1) / ih,
        confidence: found.score,
        kind: Some(if found.sfx { "sfx" } else { "text" }),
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
    grow: Option<u8>,
    boxes: Option<String>,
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
            Some("grow") => out.grow = field.text().await.map_err(AppError::bad)?.trim().parse().ok(),
            Some("boxes") => out.boxes = Some(field.text().await.map_err(AppError::bad)?),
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

    fn ocr_kind(&self, settings: &Settings) -> Result<OcrKind, AppError> {
        let name = self.ocr.as_deref().unwrap_or(&settings.ocr);
        OcrKind::parse(name).ok_or_else(|| {
            AppError::bad(format!(
                "bộ đọc '{name}' không có (hayai | manga-ocr-ar | baberu)"
            ))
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
    // Đọc bộ nhớ GPU qua llama.cpp; không giữ khoá model.
    let memory = tokio::task::spawn_blocking(move || state.device.memory())
        .await
        .ok();
    let settings = s.settings();
    let loaded: Vec<&str> = match s.models.try_lock() {
        Ok(models) => [
            Some("layout"),
            models.hayai.is_some().then_some("hayai"),
            models.manga.is_some().then_some("manga-ocr-ar"),
            models.baberu.is_some().then_some("baberu"),
            models.lama.is_some().then_some("lama"),
        ]
        .into_iter()
        .flatten()
        .collect(),
        // Đang có request chạy trên GPU.
        Err(_) => vec!["(đang bận)"],
    };
    Json(serde_json::json!({
        "ok": true,
        "name": "mctrans-ocr-helper",
        "version": concat!(env!("CARGO_PKG_VERSION"), "-koharu-next"),
        "device": s.device.description,
        "spike": true,
        "backend": s.device.backend,
        "ocr": settings.ocr,
        "grow": settings.grow,
        "loaded": loaded,
        "vram": memory.map(|m| serde_json::json!({ "free": m.free, "total": m.total })),
    }))
}

async fn get_config(State(s): State<AppState>) -> Json<Settings> {
    Json(s.settings())
}

async fn post_config(
    State(s): State<AppState>,
    Json(new): Json<Settings>,
) -> Result<Json<Settings>, AppError> {
    if OcrKind::parse(&new.ocr).is_none() {
        return Err(AppError::bad(format!("bộ đọc '{}' không có", new.ocr)));
    }
    *s.settings.lock().unwrap_or_else(|e| e.into_inner()) = new.clone();
    Ok(Json(new))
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
    let grow = form.grow.unwrap_or(settings.grow);
    let direction = form.direction.clone().unwrap_or_else(|| "auto".into());
    let skip_sfx = form.skip_sfx;

    on_gpu(&s, move |models, state| {
        let total = Instant::now();
        let (iw, ih) = (img.width() as f32, img.height() as f32);

        let started = Instant::now();
        let found = detect(models, &img, skip_sfx, &direction)?;
        let detect_ms = started.elapsed().as_millis() as u64;

        let started = Instant::now();
        let page = img.to_rgb8();
        let texts = read(models, state, kind, &crops(&page, &found))?;
        let ocr_ms = started.elapsed().as_millis() as u64;

        let started = Instant::now();
        let cleaned_image = if want_inpaint {
            let mask = text_mask(img.width(), img.height(), &found, grow, None);
            Some(to_data_url_png(&inpaint(models, state, &img, &mask)?)?)
        } else {
            None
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
    let grow = form.grow.unwrap_or(s.settings().grow);
    let direction = form.direction.clone().unwrap_or_else(|| "auto".into());
    let skip_sfx = form.skip_sfx;

    on_gpu(&s, move |models, _| {
        let started = Instant::now();
        let (iw, ih) = (img.width() as f32, img.height() as f32);
        let found = detect(models, &img, skip_sfx, &direction)?;
        let mask = text_mask(img.width(), img.height(), &found, grow, None);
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
                })
                .collect(),
            cleaned_image: None,
            engine: kind.name(),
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
    let grow = form.grow.unwrap_or(s.settings().grow);
    clean(&s, img, grow, None).await
}

/// POST /inpaint-region — chỉ xoá chữ trong các box người dùng chọn.
async fn inpaint_region_handler(
    State(s): State<AppState>,
    form: Multipart,
) -> Result<Json<InpaintResponse>, AppError> {
    let mut form = read_form(form).await?;
    let img = form.image()?;
    let grow = form.grow.unwrap_or(s.settings().grow);
    let boxes = form
        .pixel_boxes(img.width() as f32, img.height() as f32)?
        .into_iter()
        .map(|(_, bbox)| bbox)
        .collect();
    clean(&s, img, grow, Some(boxes)).await
}

async fn clean(
    state: &AppState,
    img: DynamicImage,
    grow: u8,
    only: Option<Vec<[f32; 4]>>,
) -> Result<Json<InpaintResponse>, AppError> {
    on_gpu(state, move |models, state| {
        let total = Instant::now();
        let found = detect(models, &img, false, "auto")?;
        let mask = text_mask(img.width(), img.height(), &found, grow, only.as_deref());
        let detect_ms = total.elapsed().as_millis() as u64;
        let started = Instant::now();
        let cleaned = inpaint(models, state, &img, &mask)?;
        let inpaint_ms = started.elapsed().as_millis() as u64;
        Ok(Json(InpaintResponse {
            cleaned_image: to_data_url_png(&cleaned)?,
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

/// Tô màu chạy bằng ONNX Runtime, không liên quan tới koharu — bản thử không có.
async fn colorize_handler() -> AppError {
    AppError(
        StatusCode::NOT_IMPLEMENTED,
        "bản thử koharu mới không có /colorize — dùng helper ở cổng 7842".into(),
    )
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
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        if self.0.is_server_error() {
            tracing::error!("{} -> {}", self.0, self.1);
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
        let whole = text_mask(40, 40, &found, 2, None);
        assert_eq!(whole.get_pixel(8, 8)[0], 255, "nới 2 px");
        assert_eq!(whole.get_pixel(7, 7)[0], 0);

        let only = [[9.0, 9.0, 15.0, 15.0], [25.0, 25.0, 30.0, 30.0]];
        let region = text_mask(40, 40, &found, 0, Some(&only));
        assert_eq!(region.get_pixel(11, 11)[0], 255, "nét chữ trong box");
        assert_eq!(region.get_pixel(9, 9)[0], 0, "phần box không có nét");
        assert_eq!(region.get_pixel(27, 27)[0], 255, "box không có nét nào thì xoá cả box");
    }
}
