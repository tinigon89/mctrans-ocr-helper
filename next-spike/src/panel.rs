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
//! - `Q3` — 2511 nén 3-bit (GGUF, 9,9 GB) + PanelPainter + LoRA Lightning 4 bước.
//!   Model gốc cần 20–40 bước; Lightning là thứ cho phép vẽ trong 4 bước. Đo trên
//!   RTX 4090 đang bị ứng dụng khác giữ 4,4 GB: 18–20 giây một trang 900×1277, ổn
//!   định. Bản 4-bit (12,8 GB) cùng hai LoRA thì không vừa: tràn sang bộ nhớ dùng
//!   chung từ lần chạy thứ hai, 24–128 giây.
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

/// Cạnh dài mặc định của ảnh sinh, như workflow gốc.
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
const LIGHTNING: Part = Part {
    repository: Repository::model(
        "lightx2v/Qwen-Image-Edit-2511-Lightning",
        "107d238d68b8387e32843d0b4a2e24ceb0d3ad86",
    ),
    name: "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    bytes: 849_608_296,
};
const EDIT_Q3: Part = Part {
    repository: Repository::model(
        "unsloth/Qwen-Image-Edit-2511-GGUF",
        "52838251db242ddd8e8d0118de36c71006d7c397",
    ),
    name: "qwen-image-edit-2511-Q3_K_M.gguf",
    bytes: 9_920_805_472,
};
const RAPID_AIO: Part = Part {
    repository: Repository::model(
        "Phr00t/Qwen-Image-Edit-Rapid-AIO",
        "691024f438640508f8aa86414863fc15edfb8a84",
    ),
    name: "v17/Qwen-Rapid-AIO-NSFW-v17.safetensors",
    bytes: 28_431_830_519,
};

/// Bộ file của model tô màu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// Checkpoint Rapid AIO (fp8) + PanelPainter.
    Aio,
    /// 2511 Q3_K_M + PanelPainter + Lightning 4 bước.
    Q3,
}

impl Preset {
    pub const ALL: [Self; 2] = [Self::Aio, Self::Q3];

    /// Tên trong trường `engine` của `/colorize`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Aio => "panelpainter-aio",
            Self::Q3 => "panelpainter",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|preset| preset.name() == name)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Aio => "PanelPainter v3 + Qwen-Image-Edit Rapid AIO",
            Self::Q3 => "PanelPainter v3 + Qwen-Image-Edit 2511 (Q3)",
        }
    }

    fn diffusion(self) -> Part {
        match self {
            Self::Aio => RAPID_AIO,
            Self::Q3 => EDIT_Q3,
        }
    }

    /// LoRA và độ mạnh. Rapid AIO đã gộp sẵn Lightning.
    fn loras(self) -> &'static [(Part, f32)] {
        match self {
            Self::Aio => &[(PANEL_PAINTER, 1.0)],
            Self::Q3 => &[(PANEL_PAINTER, 1.0), (LIGHTNING, 1.0)],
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
}

impl Painter {
    pub fn preset(&self) -> Preset {
        self.preset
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
            .params_backend(var("MCTRANS_PAINT_PARAMS_BACKEND", PARAMS_BACKEND))
            .max_vram(var("MCTRANS_PAINT_MAX_VRAM", MAX_VRAM))
            .device(&device.name)
            .mmap(true);
        let context = Context::load(&params)
            .with_context(|| format!("không nạp được {}", preset.label()))?;
        Ok(Self { preset, context, loras: files.loras })
    }

    /// `page` tô màu, ở cỡ model vẽ (cạnh dài `side`). `reference`: ảnh màu để
    /// model lấy màu theo — nó là "image2" trong lời nhắc.
    pub fn paint(
        &self,
        prompt: &str,
        page: &RgbImage,
        reference: Option<&RgbImage>,
        side: u32,
        seed: i64,
    ) -> Result<RgbImage> {
        ensure!(!prompt.contains('\0'), "lời nhắc có byte NUL");
        let (width, height) = fitted(page.width(), page.height(), side);
        let mut images = vec![imageops::resize(page, width, height, imageops::FilterType::Lanczos3)];
        // Ảnh mẫu chỉ cho màu: thu nó lại. Để nguyên cỡ thì số ô model phải tính
        // tăng gấp đôi, card 24 GB tràn bộ nhớ (trang 28: 104 giây thay vì 25).
        images.extend(reference.map(|image| {
            if image.width().max(image.height()) <= REFERENCE_SIDE {
                return image.clone();
            }
            let (width, height) = fitted(image.width(), image.height(), REFERENCE_SIDE);
            imageops::resize(image, width, height, imageops::FilterType::Lanczos3)
        }));
        let mut params = ImageParams::new(prompt)
            .size(width, height)
            .references(images)
            .cfg(1.0)
            .flow_shift(FLOW_SHIFT)
            .sample_method(SampleMethod::Euler)
            .steps(STEPS)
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
}

/// Cỡ ảnh sinh: cạnh dài bằng `side`, giữ tỉ lệ, mỗi cạnh là bội số của 16.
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
    fn a_preset_is_named_by_its_engine_and_knows_its_size() {
        for preset in Preset::ALL {
            assert_eq!(Preset::parse(preset.name()), Some(preset));
        }
        assert_eq!(Preset::parse("manga-v2"), None);
        // Q3: 9,92 + 2,36 + 0,85 (LoRA) + 4,68 + 1,35 (bộ mã hoá chữ) + 0,25 (VAE).
        assert_eq!(Preset::Q3.bytes(), 19_421_087_398);
        // Rapid AIO mang sẵn Lightning: chỉ một LoRA.
        assert_eq!(Preset::Aio.bytes(), 37_082_504_149);
        assert_eq!(Preset::Aio.loras().len(), 1);
    }
}
