//! Tô màu bằng Qwen-Image-Edit 2511 + LoRA PanelPainter v3.
//!
//! PanelPainter (Kokoboyaw/PanelPainter-Project, Apache-2.0) là LoRA huấn luyện
//! riêng cho việc tô màu trang manga đen trắng, trên Qwen-Image-Edit 2511. Nó KHÔNG
//! gắn được vào Qwen-Image 2.1 mà helper dùng để xoá chữ: 2511 có 60 khối hai luồng
//! rộng 3072, 2.1 có 32 khối một luồng rộng 4096. Vì vậy đây là một model riêng, chạy
//! qua stable-diffusion.cpp như các model sinh ảnh khác của koharu.
//!
//! Công thức là của workflow ComfyUI đi kèm LoRA (PanelPainter_V3_QIE_2511_AIO):
//! 4 bước Euler, không guidance (cfg 1), flow shift 3, cạnh dài 1536, lời nhắc bắt
//! đầu bằng từ khoá `Color this panelpainter`. Ảnh 1 là trang cần tô; ảnh 2, nếu có,
//! là ảnh màu để model lấy màu tóc / quần áo theo — MỘT nhân vật hay một bảng màu,
//! không phải cả một trang truyện: đưa trang 8 đã tô làm mẫu cho trang 28 thì model
//! vẽ luôn các khung của trang 8 vào nửa dưới trang 28. Ảnh mẫu cắt riêng một nhân
//! vật thì đúng: nhân vật đó giữ màu tóc ở mọi khung, người khác không bị lây màu.
//!
//! Hai bộ file (`Preset`), tải từ Hugging Face ở lần dùng đầu như mọi model khác:
//!
//! - `Q3` — Rapid AIO v20 nén 3-bit (GGUF, 10 GB, đã gộp sẵn Lightning) + PanelPainter.
//!   Đến 0.2.3 bộ này là 2511 gốc Q3_K_M (9,9 GB) + PanelPainter + LoRA Lightning 4 bước
//!   (model gốc cần 20–40 bước; Lightning cho phép vẽ trong 4): 18–20 giây một trang
//!   900×1277 trên RTX 4090 đang bị ứng dụng khác giữ 4,4 GB. Bản AIO chưa đo.
//! - `Aio` — checkpoint "Rapid AIO" v17 (fp8, 19,5 GB phần model vẽ, đã gộp sẵn
//!   Lightning) + PanelPainter: bộ mà workflow gốc dùng. sd.cpp không đọc được bộ mã
//!   hoá chữ nằm trong checkpoint đó, nên bộ mã hoá chữ và VAE vẫn là file riêng.
//!   Trên card 24 GB nó KHÔNG nhanh như trong ComfyUI (17 giây): sd.cpp phải nạp
//!   model từng đoạn, 74–92 giây một trang. Chỉ đáng dùng khi card còn trống hơn
//!   cả model (từ 32 GB).
//!
//! Request không chỉ được tới file trên đĩa: nó chỉ chọn một `Preset`.

use std::path::PathBuf;

use anyhow::{Context as _, Result, ensure};
use image::{DynamicImage, RgbImage, imageops};
use koharu_diffusion::{Context, ContextParams, ImageParams, SampleMethod};
use koharu_runtime::Repository;

/// Lời nhắc mặc định: từ khoá của LoRA.
pub const PROMPT: &str = "Color this panelpainter";
/// Lời nhắc khi có ảnh màu đi kèm — câu của workflow gốc.
pub const PROMPT_WITH_REFERENCE: &str = "Color this panelpainter, refer hair color to image2";

/// Lời nhắc cho một lượt tô: câu của workflow gốc, thêm gợi ý màu `hint` của người
/// dùng theo đúng cách viết đã chạy tốt trong ComfyUI ("Color this panelpainter on
/// image1 with girl blue hair, purple cloth."). Trang là image1, ảnh mẫu là image2.
pub fn prompt(reference: bool, hint: Option<&str>) -> String {
    match (hint, reference) {
        (None, false) => PROMPT.to_owned(),
        (None, true) => PROMPT_WITH_REFERENCE.to_owned(),
        (Some(hint), false) => format!("Color this panelpainter on image1 with {hint}."),
        (Some(hint), true) => {
            format!("Color this panelpainter on image1 with {hint}, refer hair color to image2")
        }
    }
}

/// Cạnh dài tối đa của ảnh sinh. Thường không chạm tới: ảnh sinh còn bị giới hạn ở cỡ
/// sd.cpp thu trang về (khoảng 1 MP, xem `edit_size`); chỉ dải dài mới bị cạnh này chặn.
pub const SIDE: u32 = 1536;
/// Hạt giống mặc định, như workflow gốc: cùng trang, cùng hạt giống thì cùng màu.
pub const SEED: i64 = 1000;
/// Cạnh dài tối đa của ảnh mẫu khi đưa cho model.
const REFERENCE_SIDE: u32 = 768;
const STEPS: u32 = 4;
const FLOW_SHIFT: f32 = 3.0;
/// VAE thu 8 lần, model chia ô 2×2: cạnh là bội số của 16.
const MULTIPLE: u32 = 16;
/// 2511 cần tham số này; thiếu thì chất lượng sửa ảnh giảm hẳn (hướng dẫn của sd.cpp).
const MODEL_ARGS: &str = "qwen_image_zero_cond_t=true";
/// Bộ mã hoá chữ và VAE nằm ở RAM, chỉ lên card lúc chạy: để chúng trên card cùng
/// model vẽ và hai LoRA thì card 24 GB tràn sang bộ nhớ dùng chung, một trang mất
/// 45–140 giây. Đổi bằng `MCTRANS_PAINT_PARAMS_BACKEND` / `MCTRANS_PAINT_MAX_VRAM`.
const PARAMS_BACKEND: &str = "te=cpu,vae=cpu";
/// Rapid AIO không vừa card 24 GB: sd.cpp chạy từng đoạn. Để TOÀN BỘ trọng số ở RAM
/// (`*=cpu`, như `--offload-to-cpu` trong hướng dẫn hiệu năng của sd.cpp) thì mỗi đoạn
/// chép từ RAM lên card thay vì đọc lại file. Đo trên 4090 + 64 GB, trang 900×1277,
/// seed cố định: 82–96 s → 35 s (lượt đầu sau khi nạp 66 s), ảnh ra giống từng byte.
/// Tắt mmap thì chậm hơn (72–99 s; cùng `*=cpu`: 80–114 s), nên mmap giữ nguyên.
const PARAMS_BACKEND_OFFLOAD: &str = "*=cpu";
/// Trần VRAM: phần đang trống lúc nạp, chừa 1 GiB. Có trần thì sd.cpp mới dọn model
/// đang không chạy khỏi card. Đã thử trần cứng 16 GiB: hết tràn nhưng sd.cpp phải
/// nạp model vẽ từng đoạn, không nhanh hơn. KHÔNG đặt `lora_apply_mode=immediately`
/// (gộp LoRA vào trọng số lúc nạp) với model GGUF: ggml dừng cả tiến trình
/// ("pre-allocated tensor … cannot run the operation (CPY)").
const MAX_VRAM: &str = "-1";

/// Một file trong kho Hugging Face, và cỡ của nó (để báo trước dung lượng tải).
#[derive(Debug, Clone, Copy)]
struct Part {
    repository: Repository,
    name: &'static str,
    bytes: u64,
}

impl Part {
    async fn path(&self) -> Result<PathBuf> {
        let [path] = self.repository.resolve([self.name]).await?;
        Ok(path)
    }
}

/// Bộ mã hoá chữ Qwen2.5-VL 7B, bản GGUF mà hướng dẫn của sd.cpp chỉ tới.
const TEXT_ENCODER_REPOSITORY: Repository = Repository::model(
    "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF",
    "cfa2baa09946b211c107e6e104948987a64dd2c1",
);
const TEXT_ENCODER: Part = Part {
    repository: TEXT_ENCODER_REPOSITORY,
    name: "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf",
    bytes: 4_683_072_512,
};
/// Phần đọc ảnh của bộ mã hoá chữ: model nhìn trang (và ảnh mẫu) qua nó.
const VISION: Part = Part {
    repository: TEXT_ENCODER_REPOSITORY,
    name: "Qwen2.5-VL-7B-Instruct.mmproj-f16.gguf",
    bytes: 1_354_162_912,
};
const VAE: Part = Part {
    repository: Repository::model("Comfy-Org/Qwen-Image", "1f12b17be14c89b026c51a91d67c32f84bb047bc"),
    name: "split_files/vae/qwen_image_vae.safetensors",
    bytes: 253_806_246,
};
const PANEL_PAINTER: Part = Part {
    repository: Repository::model(
        "Kokoboyaw/PanelPainter-Project",
        "89ca5963c6924dae442445e6685443acf02b85e2",
    ),
    name: "loras/v3/PanelPainter_v3_Qwen2511.safetensors",
    bytes: 2_359_631_960,
};
const RAPID_AIO: Part = Part {
    repository: Repository::model(
        "Phr00t/Qwen-Image-Edit-Rapid-AIO",
        "691024f438640508f8aa86414863fc15edfb8a84",
    ),
    name: "v17/Qwen-Rapid-AIO-NSFW-v17.safetensors",
    bytes: 28_431_830_519,
};

/// Rapid AIO v20 (100 % Qwen-Edit 2511 — bản tác giả khuyên cho tranh 2D phẳng, v21–v23
/// thêm LoRA "anime2real" / da thật) ở Q6_K, bản GGUF của Novice25. 17 GB: model vẽ nằm
/// trọn trên card 24 GB, sd.cpp không phải chạy từng đoạn hay giữ 24 GB trọng số ở RAM
/// như bản fp8 28 GB.
const RAPID_AIO_V20_Q6: Part = Part {
    repository: Repository::model(
        "Novice25/Qwen-Image-Edit-Rapid-AIO-GGUF",
        "4b9da2a6a8274398839821c8bad52ce70e974085",
    ),
    name: "v20/Qwen-Rapid-NSFW-v20_Q6_K.gguf",
    bytes: 16_994_385_376,
};

/// Cùng Rapid AIO v20 ở Q4_K: 13,3 GB, chừa thêm 3,7 GB VRAM cho các ứng dụng khác trên card
/// 24 GB (Q6 ở sát mép). Để so chất lượng với Q6.
/// Rapid AIO v20 ở Q2_K: 7,4 GB, cho card nhỏ. Cộng LoRA PanelPainter (2,4 GB) và phần
/// tính toán (khoảng 2,5 GB) thì vẫn quá 8 GB: card 8 GB phải chạy từng đoạn. Chưa đo.
const RAPID_AIO_V20_Q2: Part = Part {
    repository: Repository::model(
        "Novice25/Qwen-Image-Edit-Rapid-AIO-GGUF",
        "4b9da2a6a8274398839821c8bad52ce70e974085",
    ),
    name: "v20/Qwen-Rapid-NSFW-v20_Q2_K.gguf",
    bytes: 7_439_605_216,
};

/// Rapid AIO v20 ở Q3_K: 10 GB. Thay cho 2511 Q3_K_M gốc + LoRA Lightning (đến 0.2.3):
/// cùng cỡ, Lightning đã gộp sẵn nên bớt một LoRA, và cùng checkpoint với các bộ AIO khác.
const RAPID_AIO_V20_Q3: Part = Part {
    repository: Repository::model(
        "Novice25/Qwen-Image-Edit-Rapid-AIO-GGUF",
        "4b9da2a6a8274398839821c8bad52ce70e974085",
    ),
    name: "v20/Qwen-Rapid-NSFW-v20_Q3_K.gguf",
    bytes: 10_049_945_056,
};

const RAPID_AIO_V20_Q4: Part = Part {
    repository: Repository::model(
        "Novice25/Qwen-Image-Edit-Rapid-AIO-GGUF",
        "4b9da2a6a8274398839821c8bad52ce70e974085",
    ),
    name: "v20/Qwen-Rapid-NSFW-v20_Q4_k.gguf",
    bytes: 13_342_416_352,
};

/// Bộ file của model tô màu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// Checkpoint Rapid AIO (fp8) + PanelPainter.
    Aio,
    /// Rapid AIO v20 Q6_K (GGUF) + PanelPainter.
    AioQ6,
    /// Rapid AIO v20 Q4_K (GGUF) + PanelPainter.
    AioQ4,
    /// Rapid AIO v20 Q2_K (GGUF) + PanelPainter.
    AioQ2,
    /// Rapid AIO v20 Q3_K (GGUF) + PanelPainter. Giữ tên engine `panelpainter` của bộ
    /// 2511 Q3_K_M + Lightning trước đây, để lựa chọn đã lưu ở MC-Trans vẫn dùng được.
    Q3,
}

impl Preset {
    pub const ALL: [Self; 5] = [Self::Aio, Self::AioQ6, Self::AioQ4, Self::Q3, Self::AioQ2];

    /// Tên trong trường `engine` của `/colorize`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Aio => "panelpainter-aio",
            Self::AioQ6 => "panelpainter-aio-q6",
            Self::AioQ4 => "panelpainter-aio-q4",
            Self::AioQ2 => "panelpainter-aio-q2",
            Self::Q3 => "panelpainter",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|preset| preset.name() == name)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Aio => "PanelPainter v3 + Qwen-Image-Edit Rapid AIO",
            Self::AioQ6 => "PanelPainter v3 + Qwen-Image-Edit Rapid AIO v20 (Q6_K)",
            Self::AioQ4 => "PanelPainter v3 + Qwen-Image-Edit Rapid AIO v20 (Q4_K)",
            Self::AioQ2 => "PanelPainter v3 + Qwen-Image-Edit Rapid AIO v20 (Q2_K)",
            Self::Q3 => "PanelPainter v3 + Qwen-Image-Edit Rapid AIO v20 (Q3_K)",
        }
    }

    fn diffusion(self) -> Part {
        match self {
            Self::Aio => RAPID_AIO,
            Self::AioQ6 => RAPID_AIO_V20_Q6,
            Self::AioQ4 => RAPID_AIO_V20_Q4,
            Self::AioQ2 => RAPID_AIO_V20_Q2,
            Self::Q3 => RAPID_AIO_V20_Q3,
        }
    }

    /// Trọng số nào nằm ở RAM. Q3 và AIO Q6 vừa card: chỉ bộ mã hoá chữ và VAE (chưa đo
    /// `*=cpu` với chúng). Rapid AIO fp8 không vừa: tất cả.
    fn params_backend(self) -> &'static str {
        match self {
            Self::Aio => PARAMS_BACKEND_OFFLOAD,
            Self::AioQ6 | Self::AioQ4 | Self::AioQ2 | Self::Q3 => PARAMS_BACKEND,
        }
    }

    /// LoRA và độ mạnh. Rapid AIO đã gộp sẵn Lightning.
    fn loras(self) -> &'static [(Part, f32)] {
        match self {
            Self::Aio | Self::AioQ6 | Self::AioQ4 | Self::AioQ2 | Self::Q3 => &[(PANEL_PAINTER, 1.0)],
        }
    }

    fn parts(self) -> Vec<Part> {
        let mut parts = vec![self.diffusion(), TEXT_ENCODER, VISION, VAE];
        parts.extend(self.loras().iter().map(|(part, _)| *part));
        parts
    }

    /// Tổng cỡ các file của bộ này.
    pub fn bytes(self) -> u64 {
        self.parts().iter().map(|part| part.bytes).sum()
    }

    /// Phần còn phải tải về (0 khi đã đủ file). Không ra mạng.
    pub fn missing_bytes(self) -> u64 {
        self.parts()
            .iter()
            .filter(|part| !part.repository.exists(part.name))
            .map(|part| part.bytes)
            .sum()
    }

    /// Đường dẫn các file, tải file nào chưa có.
    async fn files(self) -> Result<Files> {
        let mut loras = Vec::new();
        for (part, strength) in self.loras() {
            loras.push((part.path().await?, *strength));
        }
        Ok(Files {
            diffusion: self.diffusion().path().await?,
            llm: TEXT_ENCODER.path().await?,
            llm_vision: VISION.path().await?,
            vae: VAE.path().await?,
            loras,
        })
    }
}

struct Files {
    diffusion: PathBuf,
    llm: PathBuf,
    llm_vision: PathBuf,
    vae: PathBuf,
    loras: Vec<(PathBuf, f32)>,
}

pub struct Painter {
    preset: Preset,
    context: Context,
    loras: Vec<(PathBuf, f32)>,
    /// Chương trình DGL mẫu cho độ phân giải cao, theo số ảnh tham chiếu (1: chỉ trang,
    /// 2: trang + ảnh mẫu màu). Lấy từ một lượt vẽ cực nhỏ ở lần dùng đầu (`template`).
    templates: std::sync::Mutex<[Option<String>; 2]>,
}

impl Painter {
    pub fn preset(&self) -> Preset {
        self.preset
    }

    /// Dừng lần vẽ đang chạy (hoặc sắp chạy) của bộ này, từ luồng khác — `POST /colorize/cancel`.
    pub fn canceller(&self) -> koharu_diffusion::Canceller {
        self.context.canceller()
    }

    /// Nạp bộ `preset`; lần đầu gồm cả tải file về.
    pub async fn load(preset: Preset, device: &koharu_runtime::Device) -> Result<Self> {
        let files = preset
            .files()
            .await
            .with_context(|| format!("không tải được file của {}", preset.label()))?;
        let var = |name: &str, default: &str| {
            std::env::var(name)
                .ok()
                .filter(|value| !value.trim().is_empty())
                .unwrap_or_else(|| default.to_owned())
        };
        let params = ContextParams::new(&files.diffusion)
            .llm(&files.llm)
            .llm_vision(&files.llm_vision)
            .vae(&files.vae)
            .model_args(MODEL_ARGS)
            .params_backend(var("MCTRANS_PAINT_PARAMS_BACKEND", preset.params_backend()))
            .max_vram(var("MCTRANS_PAINT_MAX_VRAM", MAX_VRAM))
            .device(&device.name)
            // `MCTRANS_PAINT_MMAP=0`: đọc hẳn trọng số vào RAM thay vì ánh xạ file.
            // Đã đo với Rapid AIO: chậm hơn để mmap (xem PARAMS_BACKEND_OFFLOAD).
            .mmap(var("MCTRANS_PAINT_MMAP", "1") != "0");
        // `MCTRANS_PAINT_ATTN=flash|sage|int8|off`: kiểu attention của model vẽ. Không đặt =
        // để sd.cpp tự chọn (`auto`), như trước.
        let params = match std::env::var("MCTRANS_PAINT_ATTN").ok().filter(|v| !v.trim().is_empty()) {
            Some(attn) => params.attn_type(attn.trim()),
            None => params,
        };
        let context = Context::load(&params)
            .with_context(|| format!("không nạp được {}", preset.label()))?;
        Ok(Self { preset, context, loras: files.loras, templates: Default::default() })
    }

    /// `page` tô màu, ở cỡ model vẽ (cạnh dài tối đa `side`; `resolution` chọn lưới).
    /// `reference`: ảnh màu để model lấy màu theo — nó là "image2" trong lời nhắc.
    pub fn paint(
        &self,
        prompt: &str,
        page: &RgbImage,
        reference: Option<&RgbImage>,
        side: u32,
        seed: i64,
        resolution: Resolution,
    ) -> Result<RgbImage> {
        ensure!(!prompt.contains('\0'), "lời nhắc có byte NUL");
        // Ảnh mẫu chỉ cho màu: thu nó lại. Để nguyên cỡ thì số ô model phải tính
        // tăng gấp đôi, card 24 GB tràn bộ nhớ (trang 28: 104 giây thay vì 25).
        let reference = reference.map(|image| {
            if image.width().max(image.height()) <= REFERENCE_SIDE {
                return image.clone();
            }
            let (width, height) = fitted(image.width(), image.height(), REFERENCE_SIDE);
            imageops::resize(image, width, height, imageops::FilterType::Lanczos3)
        });
        if resolution == Resolution::High {
            return self.paint_high(prompt, page, reference.as_ref(), side, seed);
        }
        let (width, height) = edit_size(page.width(), page.height(), side);
        tracing::debug!("PanelPainter vẽ ở {width}×{height}");
        let mut images = vec![imageops::resize(page, width, height, imageops::FilterType::Lanczos3)];
        images.extend(reference);
        let mut params = ImageParams::new(prompt)
            .size(width, height)
            .references(images)
            .cfg(1.0)
            .flow_shift(FLOW_SHIFT)
            .sample_method(SampleMethod::Euler)
            .steps(STEPS)
            .sigmas(&simple_sigmas(STEPS, FLOW_SHIFT))
            .seed(seed)
            .count(1);
        for (path, strength) in &self.loras {
            params = params.lora(path, *strength);
        }
        let image = self
            .context
            .generate(&params)
            .context("model tô màu không chạy được")?
            .into_iter()
            .next()
            .context("model tô màu không trả về ảnh nào")?;
        Ok(DynamicImage::into_rgb8(image))
    }

    /// Lượt vẽ ở cạnh dài `side`, ảnh tham chiếu cùng cỡ ảnh ra (xem `Resolution::High`).
    fn paint_high(
        &self,
        prompt: &str,
        page: &RgbImage,
        reference: Option<&RgbImage>,
        side: u32,
        seed: i64,
    ) -> Result<RgbImage> {
        let (width, height) = high_size(page.width(), page.height(), side);
        tracing::debug!("PanelPainter vẽ ở {width}×{height} (độ phân giải cao)");
        let template = self.template(reference.is_some())?;
        let script = high_script(
            &template,
            &HighArgs {
                width,
                height,
                prompt,
                seed,
                sigmas: &simple_sigmas(STEPS, FLOW_SHIFT),
                // Ảnh mẫu đi theo đúng phép thu sd.cpp dùng ở độ phân giải chuẩn: tỉ lệ của
                // nó, diện tích min(1 MP, diện tích ảnh ra) — ảnh mẫu 566×768 thành 864×1184.
                reference: reference.map(|image| {
                    let area = EDIT_AREA.min(f64::from(width) * f64::from(height));
                    fit_area(image.width(), image.height(), area)
                }),
            },
        )?;
        let page = imageops::resize(page, width, height, imageops::FilterType::Lanczos3);
        let mut inputs = vec![("reference_0", &page)];
        inputs.extend(reference.map(|image| ("reference_1", image)));
        let image = self
            .context
            .run_script(&script, &inputs)
            .context("model tô màu không chạy được (độ phân giải cao)")?;
        Ok(DynamicImage::into_rgb8(image))
    }

    /// Chương trình mẫu cho `with_reference`: lượt đầu chạy một lần vẽ 64×64, một bước,
    /// để sd.cpp sinh chương trình đúng cho model đang nạp (cùng lệnh nạp model, cùng LoRA:
    /// chạy lại nó không nạp thêm gì).
    fn template(&self, with_reference: bool) -> Result<String> {
        let slot = usize::from(with_reference);
        if let Some(template) = self.templates.lock().unwrap_or_else(|it| it.into_inner())[slot].clone() {
            return Ok(template);
        }
        let started = std::time::Instant::now();
        let tiny = RgbImage::from_pixel(64, 64, image::Rgb([255, 255, 255]));
        let mut images = vec![tiny.clone()];
        if with_reference {
            images.push(tiny);
        }
        let mut params = ImageParams::new(PROMPT)
            .size(64, 64)
            .references(images)
            .cfg(1.0)
            .flow_shift(FLOW_SHIFT)
            .sample_method(SampleMethod::Euler)
            .steps(1)
            .sigmas(&[1.0, 0.0])
            .seed(SEED)
            .count(1);
        for (path, strength) in &self.loras {
            params = params.lora(path, *strength);
        }
        self.context.generate(&params).context("không lấy được chương trình mẫu của sd.cpp")?;
        let template = self.context.last_program().context("sd.cpp không trả chương trình đã chạy")?;
        tracing::info!("chương trình mẫu cho độ phân giải cao: {:.1}s", started.elapsed().as_secs_f32());
        self.templates.lock().unwrap_or_else(|it| it.into_inner())[slot] = Some(template.clone());
        Ok(template)
    }
}

/// Diện tích và bội số sd.cpp thu ảnh tham chiếu về trước khi đưa cho Qwen-Image-Edit
/// 2511 (`fit_reference_area(…, min(1048576, w·h), 32)` trong
/// `dgl-templates/qwen_image_edit/qwen-image-edit-2511.dgl`, commit da52b0f).
const EDIT_AREA: f64 = 1_048_576.0;
const EDIT_FACTOR: u32 = 32;

/// Cỡ sd.cpp đưa một ảnh tham chiếu `width`×`height` về: diện tích tối đa `EDIT_AREA`,
/// mỗi cạnh làm tròn tới bội số của `EDIT_FACTOR`. Chép đúng phép tính của template.
fn reference_grid(width: u32, height: u32) -> (u32, u32) {
    fit_area(width, height, EDIT_AREA.min(f64::from(width.max(1)) * f64::from(height.max(1))))
}

/// Ảnh `width`×`height` đưa về diện tích `area`, giữ tỉ lệ, mỗi cạnh làm tròn tới bội số của
/// `EDIT_FACTOR` (`fit_reference_area` của template).
fn fit_area(width: u32, height: u32, area: f64) -> (u32, u32) {
    let (w, h) = (f64::from(width.max(1)), f64::from(height.max(1)));
    let side = (area * w / h).sqrt();
    let factor = f64::from(EDIT_FACTOR);
    let round = |value: f64| ((value / factor).round() as u32).max(1) * EDIT_FACTOR;
    (round(side), round(side * h / w))
}

/// Cỡ ảnh sinh cho trang `width`×`height`: chính là cỡ sd.cpp thu trang (ảnh tham chiếu
/// thứ nhất) về, cạnh dài không quá `side`.
///
/// Model vẽ lên lưới của ảnh ra nhưng nhìn trang qua lưới của ảnh tham chiếu. Hai lưới
/// khác nhau thì nó vẽ lại cả trang co giãn: ở 1088×1536 (cỡ cũ, cạnh dài 1536) trang
/// 900×1277 ra nhỏ đi 3,6 % theo chiều dọc, 1,4 % theo chiều ngang — chữ ở mép trên
/// lệch 19 px, mép dưới 23 px, nên dán chữ gốc lại thì ra chữ đôi — và màu nhạt hơn,
/// chữ model vẽ méo đi. Ở 864×1216 (lưới trùng nhau) lệch đo được là 0 ở mọi chỗ, màu
/// đậm hơn, nhanh hơn (Q3: 18 s thay vì 41 s).
fn edit_size(width: u32, height: u32, side: u32) -> (u32, u32) {
    let (w, h) = (f64::from(width.max(1)), f64::from(height.max(1)));
    let scale = (EDIT_AREA / (w * h)).sqrt().min(f64::from(side) / w.max(h));
    let factor = f64::from(EDIT_FACTOR);
    let round = |value: f64| ((value * scale / factor).round() as u32).max(1) * EDIT_FACTOR;
    let mut size = (round(w), round(h));
    // Làm tròn có thể đẩy diện tích quá EDIT_AREA một chút; khi đó sd.cpp tính lại từ
    // diện tích tối đa. Đi theo phép tính của nó tới khi cỡ đứng yên.
    for _ in 0..4 {
        let next = reference_grid(size.0, size.1);
        if next == size {
            break;
        }
        size = next;
    }
    size
}

/// Độ phân giải của ảnh sinh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    /// Lưới sd.cpp thu trang về (khoảng 1 MP): ảnh tham chiếu và ảnh ra trùng nhau mà không
    /// cần gì thêm. Nhanh hơn, ít VRAM hơn.
    Standard,
    /// Cạnh dài `side` (1536), như workflow ComfyUI: chi tiết hơn. sd.cpp không cho đổi cỡ
    /// nó thu ảnh tham chiếu về, nên lượt này chạy chương trình DGL của chính sd.cpp với
    /// ảnh tham chiếu cùng cỡ ảnh ra (`high_script`) — hai lưới vẫn trùng nhau.
    High,
}

impl Resolution {
    pub const ALL: [Self; 2] = [Self::Standard, Self::High];

    pub fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::High => "high",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|it| it.name() == name)
    }
}

/// Cỡ ảnh sinh ở độ phân giải cao: cạnh dài `side`, mỗi cạnh làm tròn tới bội số của
/// `EDIT_FACTOR` (trang 900×1277 → 1088×1536, đúng cỡ workflow ComfyUI dùng).
fn high_size(width: u32, height: u32, side: u32) -> (u32, u32) {
    let (w, h) = (f64::from(width.max(1)), f64::from(height.max(1)));
    let scale = f64::from(side) / w.max(h);
    let factor = f64::from(EDIT_FACTOR);
    let round = |value: f64| ((value * scale / factor).round() as u32).max(1) * EDIT_FACTOR;
    (round(w), round(h))
}

/// Chuỗi DGL: trong ngoặc kép, `\` và `"` được thoát.
fn dgl_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            ch if ch.is_control() => out.push(' '),
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Những gì một lượt vẽ cao đổi trong chương trình mẫu.
struct HighArgs<'a> {
    width: u32,
    height: u32,
    prompt: &'a str,
    seed: i64,
    sigmas: &'a [f32],
    /// Cỡ đưa ảnh mẫu màu (image2) về, nếu có.
    reference: Option<(u32, u32)>,
}

/// Chương trình cho một lượt vẽ cao, từ `template` — chương trình sd.cpp tự sinh cho cùng
/// model, cùng số ảnh tham chiếu (`Context::last_program`). Đổi các biến của khối `var`
/// và cỡ thu từng ảnh tham chiếu; trang (reference_0) được thu về ĐÚNG cỡ ảnh ra. Mỗi chỗ
/// phải có đúng một lần, không thì trả lỗi (sd.cpp đổi cách viết chương trình) thay vì
/// chạy một chương trình sai.
fn high_script(template: &str, args: &HighArgs) -> Result<String> {
    let sigmas = args
        .sigmas
        .iter()
        .map(|sigma| format!("{sigma:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    let vars: [(&str, String); 6] = [
        ("width", args.width.to_string()),
        ("height", args.height.to_string()),
        ("prompt", dgl_string(args.prompt)),
        ("seed", args.seed.to_string()),
        ("steps", (args.sigmas.len().max(1) - 1).to_string()),
        ("custom_sigmas", format!("[{sigmas}]")),
    ];
    let mut lines: Vec<String> = template.lines().map(str::to_owned).collect();
    // Chỉ trong khối `var { … }`: thân hàm cũng có dòng như `steps = …`.
    let open = lines.iter().position(|line| line.trim() == "var {").context("chương trình mẫu không có khối var")?;
    let close = open
        + lines[open..].iter().position(|line| line.trim() == "}").context("khối var không đóng")?;
    for (name, value) in &vars {
        let prefix = format!("    {name} = ");
        let found: Vec<usize> = (open..close).filter(|&i| lines[i].starts_with(&prefix)).collect();
        ensure!(found.len() == 1, "chương trình mẫu có {} dòng `{name} = `", found.len());
        lines[found[0]] = format!("{prefix}{value}");
    }
    let mut sizes = vec![(0, (args.width, args.height))];
    sizes.extend(args.reference.map(|size| (1, size)));
    for (index, (width, height)) in sizes {
        let head = format!(
            "reference_{index}_pixels = tensor::interpolate(reference_{index}_original, size = ["
        );
        let found: Vec<usize> = (0..lines.len()).filter(|&i| lines[i].trim_start().starts_with(&head)).collect();
        ensure!(found.len() == 1, "chương trình mẫu có {} chỗ thu reference_{index}", found.len());
        let line = &lines[found[0]];
        let start = line.find(&head).expect("vừa tìm thấy") + head.len();
        let end = start + line[start..].find(']').context("chỗ thu ảnh tham chiếu thiếu `]`")?;
        lines[found[0]] = format!("{}{width}, {height}{}", &line[..start], &line[end..]);
    }
    let reference_count = template.matches("_original = image::to_f32(").count();
    ensure!(
        reference_count == 1 + usize::from(args.reference.is_some()),
        "chương trình mẫu có {reference_count} ảnh tham chiếu"
    );
    Ok(lines.join("\n") + "\n")
}

/// Lịch nhiễu "simple" của ComfyUI cho model flow với `shift`: `steps` mức cách đều
/// trên 1000 bước thời gian, mỗi mức qua `shift·t / (1 + (shift − 1)·t)`, rồi 0.
/// Với 4 bước, shift 3: 1, 0,9, 0,75, 0,5, 0 — lịch mà Lightning / Rapid AIO được
/// chưng cất theo. Scheduler "discrete" mặc định của sd.cpp cho 0,9997, 0,857, 0,6,
/// 0, 0: bước cuối đi từ 0 tới 0, nên thực ra chỉ khử nhiễu ba bước, bước cuối quá
/// lớn — ảnh ra lấm tấm hạt, màu nhạt.
fn simple_sigmas(steps: u32, shift: f32) -> Vec<f32> {
    let shifted = |t: f32| shift * t / (1.0 + (shift - 1.0) * t);
    let stride = 1000.0 / steps.max(1) as f32;
    let mut sigmas: Vec<f32> = (0..steps)
        .map(|step| shifted((1000.0 - (step as f32 * stride).floor()) / 1000.0))
        .collect();
    sigmas.push(0.0);
    sigmas
}

/// Cỡ ảnh: cạnh dài bằng `side`, giữ tỉ lệ, mỗi cạnh là bội số của 16.
fn fitted(width: u32, height: u32, side: u32) -> (u32, u32) {
    let scale = f64::from(side) / f64::from(width.max(height).max(1));
    let round = |value: u32| {
        (((f64::from(value) * scale) / f64::from(MULTIPLE)).round() as u32).max(1) * MULTIPLE
    };
    (round(width), round(height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_long_side_is_the_grid_and_both_sides_are_multiples_of_16() {
        // Trang của workflow gốc: 900×1277 → 1088×1536.
        assert_eq!(fitted(900, 1277, 1536), (1088, 1536));
        assert_eq!(fitted(1920, 1080, 1536), (1536, 864));
        assert_eq!(fitted(8, 4000, 1024), (16, 1024));
    }

    #[test]
    fn the_page_is_drawn_on_the_grid_sd_cpp_gives_the_reference() {
        // Trang thử: lệch đo được là 0 ở cỡ này.
        assert_eq!(edit_size(900, 1277, 1536), (864, 1216));
        // Mọi tỉ lệ: cỡ chọn ra là cỡ sd.cpp giữ nguyên, không quá cạnh dài.
        for (width, height) in [(900, 1277), (1920, 1080), (800, 3000), (2480, 3508), (600, 400), (8, 4000), (1000, 1000)] {
            for side in [512, 1024, 1536, 2048] {
                let size = edit_size(width, height, side);
                assert_eq!(reference_grid(size.0, size.1), size, "{width}×{height}, cạnh {side}");
                assert!(size.0.max(size.1) <= side.max(EDIT_FACTOR), "{width}×{height}, cạnh {side}: {size:?}");
                assert_eq!((size.0 % EDIT_FACTOR, size.1 % EDIT_FACTOR), (0, 0));
            }
        }
        // Dải dài: bị cạnh dài chặn trước diện tích.
        assert_eq!(edit_size(800, 3000, 1536), (416, 1536));
    }

    #[test]
    fn a_color_hint_goes_into_the_workflows_own_sentence() {
        assert_eq!(prompt(false, None), PROMPT);
        assert_eq!(prompt(true, None), PROMPT_WITH_REFERENCE);
        assert_eq!(
            prompt(false, Some("girl blue hair, purple cloth")),
            "Color this panelpainter on image1 with girl blue hair, purple cloth."
        );
        assert!(prompt(true, Some("girl blue hair")).ends_with("refer hair color to image2"));
    }

    #[test]
    fn the_noise_schedule_is_comfyuis_simple_one() {
        let sigmas = simple_sigmas(4, 3.0);
        let expected = [1.0, 0.9, 0.75, 0.5, 0.0];
        assert_eq!(sigmas.len(), expected.len());
        for (got, want) in sigmas.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{sigmas:?}");
        }
    }

    #[test]
    fn the_reference_grid_is_the_templates_arithmetic() {
        // 1088×1536 (cỡ cũ) bị thu về 864×1216: lưới khác ảnh ra, nên trang co lại.
        assert_eq!(reference_grid(1088, 1536), (864, 1216));
        // Ảnh nhỏ hơn 1 MP chỉ bị làm tròn tới bội số của 32.
        assert_eq!(reference_grid(700, 1000), (704, 992));
        assert_eq!(reference_grid(640, 960), (640, 960));
    }

    #[test]
    fn a_preset_is_named_by_its_engine_and_knows_its_size() {
        for preset in Preset::ALL {
            assert_eq!(Preset::parse(preset.name()), Some(preset));
        }
        assert_eq!(Preset::parse("manga-v2"), None);
        // Q3: Rapid AIO v20 Q3_K 10,05 + 2,36 (PanelPainter) + 4,68 + 1,35 + 0,25. Một LoRA.
        assert_eq!(Preset::Q3.bytes(), 25_645_059_006 - 16_994_385_376 + 10_049_945_056);
        assert_eq!(Preset::Q3.loras().len(), 1);
        // Rapid AIO mang sẵn Lightning: chỉ một LoRA.
        assert_eq!(Preset::Aio.bytes(), 37_082_504_149);
        assert_eq!(Preset::Aio.loras().len(), 1);
        // AIO Q6: 16,99 (GGUF) + 4,68 + 1,35 + 0,25 + 2,36 (PanelPainter).
        assert_eq!(Preset::AioQ6.bytes(), 25_645_059_006);
        assert_eq!(Preset::AioQ6.loras().len(), 1);
        assert_eq!(Preset::AioQ4.bytes(), 25_645_059_006 - 16_994_385_376 + 13_342_416_352);
        assert_eq!(Preset::AioQ2.bytes(), 25_645_059_006 - 16_994_385_376 + 7_439_605_216);
    }

    #[test]
    fn high_resolution_is_the_comfyui_size() {
        assert_eq!(high_size(900, 1277, 1536), (1088, 1536));
        assert_eq!(high_size(1277, 900, 1536), (1536, 1088));
        assert_eq!(high_size(800, 3000, 1536), (416, 1536));
        assert_eq!(Resolution::parse("high"), Some(Resolution::High));
        assert_eq!(Resolution::parse("standard"), Some(Resolution::Standard));
        assert_eq!(Resolution::parse("4k"), None);
    }

    #[test]
    fn the_colour_reference_is_fitted_the_way_sd_cpp_fits_it() {
        // Chương trình sd.cpp sinh cho trang 900×1277 (ảnh ra 864×1216) + ảnh mẫu 560×760:
        // `reference_1_pixels = tensor::interpolate(…, size = [864, 1184], …)`.
        let (w, h) = fitted(560, 760, REFERENCE_SIDE);
        assert_eq!(fit_area(w, h, EDIT_AREA.min(864.0 * 1216.0)), (864, 1184));
        // Ở độ phân giải cao diện tích ảnh ra lớn hơn 1 MP: ảnh mẫu vẫn 1 MP.
        assert_eq!(fit_area(w, h, EDIT_AREA.min(1088.0 * 1536.0)), (864, 1184));
    }

    #[test]
    fn a_dgl_string_escapes_quotes_and_backslashes() {
        assert_eq!(dgl_string(r#"girl "blue" hair \ x"#), r#""girl \"blue\" hair \\ x""#);
        assert_eq!(dgl_string("a\nb"), "\"a b\"");
    }

    /// Chương trình sd.cpp (commit da52b0f) sinh cho Rapid AIO v20 Q4 + PanelPainter, một ảnh
    /// tham chiếu, trang 900×1277 — đường dẫn đã thay bằng tên file.
    const ONE_REFERENCE: &str = include_str!("testdata/edit-2511-one-reference.dgl");

    #[test]
    fn the_high_script_draws_the_page_on_the_output_grid() {
        let script = high_script(
            ONE_REFERENCE,
            &HighArgs {
                width: 1088,
                height: 1536,
                prompt: r#"Color this panelpainter on image1 with "blue" hair."#,
                seed: 77,
                sigmas: &simple_sigmas(STEPS, FLOW_SHIFT),
                reference: None,
            },
        )
        .unwrap();
        assert!(script.contains("\n    width = 1088\n"));
        assert!(script.contains("\n    height = 1536\n"));
        assert!(script.contains("\n    seed = 77\n"));
        assert!(script.contains("\n    steps = 4\n"));
        assert!(script.contains("\n    custom_sigmas = [1.0, 0.9, 0.75, 0.5, 0.0]\n"));
        assert!(script.contains(r#"    prompt = "Color this panelpainter on image1 with \"blue\" hair.""#));
        assert!(script.contains(
            r#"reference_0_pixels = tensor::interpolate(reference_0_original, size = [1088, 1536], mode = "bilinear")"#
        ));
        // Phần còn lại giữ nguyên: lệnh nạp model, LoRA, lấy mẫu.
        for line in ONE_REFERENCE.lines().filter(|line| line.contains("load_") || line.contains("sample(")) {
            assert!(script.contains(line), "mất dòng {line}");
        }
    }

    #[test]
    fn a_template_that_does_not_match_is_an_error_not_a_wrong_script() {
        let args = HighArgs {
            width: 1088,
            height: 1536,
            prompt: PROMPT,
            seed: SEED,
            sigmas: &simple_sigmas(STEPS, FLOW_SHIFT),
            reference: None,
        };
        assert!(high_script(&ONE_REFERENCE.replace("    seed = ", "    seed2 = "), &args).is_err());
        // Một ảnh tham chiếu trong mẫu mà lượt vẽ có ảnh mẫu màu: không chạy.
        let with_reference = HighArgs { reference: Some((512, 768)), ..args };
        assert!(high_script(ONE_REFERENCE, &with_reference).is_err());
    }
}
