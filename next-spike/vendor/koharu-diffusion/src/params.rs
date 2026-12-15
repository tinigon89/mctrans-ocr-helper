use std::path::PathBuf;

use image::RgbImage;

/// How the VAE lays out its latents; unset, sd.cpp reads it from the model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VaeFormat {
    Flux2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SampleMethod {
    Euler,
}

/// A model's files and Koharu's settings for it, set one by one as
/// `OpenOptions` is. Whatever is left unset keeps sd.cpp's own default.
#[derive(Clone, Debug)]
pub struct ContextParams {
    // MC-Trans: không bắt buộc — một checkpoint gộp (`model`) mang sẵn nó.
    pub(crate) diffusion_model: Option<PathBuf>,
    /// MC-Trans: checkpoint gộp (model khử nhiễu + bộ mã hoá chữ + VAE trong một
    /// file, như các bản "AIO" của ComfyUI) — `model_path` của sd.cpp.
    pub(crate) model: Option<PathBuf>,
    /// MC-Trans: `model_args` của sd.cpp, ví dụ `qwen_image_zero_cond_t=true`.
    pub(crate) model_args: Option<String>,
    /// MC-Trans: ba tuỳ chọn bộ nhớ của sd.cpp (`docs/guides/performance.md`).
    pub(crate) params_backend: Option<String>,
    pub(crate) max_vram: Option<String>,
    pub(crate) lora_apply_mode: Option<String>,
    pub(crate) attn_type: Option<String>,
    pub(crate) llm: Option<PathBuf>,
    pub(crate) llm_vision: Option<PathBuf>,
    pub(crate) vae: Option<PathBuf>,
    pub(crate) vae_format: Option<VaeFormat>,
    pub(crate) device: Option<String>,
    pub(crate) mmap: bool,
    pub(crate) int8: bool,
}

impl ContextParams {
    /// The model whose denoiser is `diffusion_model`.
    pub fn new(diffusion_model: impl Into<PathBuf>) -> Self {
        Self {
            diffusion_model: Some(diffusion_model.into()),
            model: None,
            model_args: None,
            params_backend: None,
            max_vram: None,
            lora_apply_mode: None,
            attn_type: None,
            llm: None,
            llm_vision: None,
            vae: None,
            vae_format: None,
            device: None,
            mmap: false,
            int8: false,
        }
    }

    /// MC-Trans: model nằm trọn trong một checkpoint gộp.
    pub fn checkpoint(model: impl Into<PathBuf>) -> Self {
        Self {
            diffusion_model: None,
            model: Some(model.into()),
            model_args: None,
            params_backend: None,
            max_vram: None,
            lora_apply_mode: None,
            attn_type: None,
            llm: None,
            llm_vision: None,
            vae: None,
            vae_format: None,
            device: None,
            mmap: false,
            int8: false,
        }
    }

    /// MC-Trans: tham số riêng của model, dạng `khoá=giá trị` cách nhau bằng dấu phẩy.
    pub fn model_args(mut self, args: impl Into<String>) -> Self {
        self.model_args = Some(args.into());
        self
    }

    /// MC-Trans: nơi giữ trọng số khi chưa chạy, ví dụ `te=cpu,vae=cpu` hay `*=cpu`.
    pub fn params_backend(mut self, value: impl Into<String>) -> Self {
        self.params_backend = Some(value.into());
        self
    }

    /// MC-Trans: trần VRAM tính bằng GiB; số âm = chừa lại ngần ấy GiB của phần
    /// đang trống lúc nạp. Có trần thì sd.cpp mới dọn model không dùng khỏi card.
    pub fn max_vram(mut self, value: impl Into<String>) -> Self {
        self.max_vram = Some(value.into());
        self
    }

    /// MC-Trans: attention của model vẽ: `auto` | `flash` | `off` | `sage` | `int8`.
    /// `sage` / `int8` cần nhân CUDA biên dịch sẵn cho card; thiếu thì nạp model thất bại.
    pub fn attn_type(mut self, value: impl Into<String>) -> Self {
        self.attn_type = Some(value.into());
        self
    }

    /// MC-Trans: `auto` | `immediately` | `at_runtime`.
    pub fn lora_apply_mode(mut self, value: impl Into<String>) -> Self {
        self.lora_apply_mode = Some(value.into());
        self
    }

    /// The language model that encodes the prompt.
    pub fn llm(mut self, path: impl Into<PathBuf>) -> Self {
        self.llm = Some(path.into());
        self
    }

    /// The text encoder's vision projector, for a model whose text encoder
    /// reads its condition images, such as Qwen-Image 2.1's Qwen3-VL.
    pub fn llm_vision(mut self, path: impl Into<PathBuf>) -> Self {
        self.llm_vision = Some(path.into());
        self
    }

    pub fn vae(mut self, path: impl Into<PathBuf>) -> Self {
        self.vae = Some(path.into());
        self
    }

    pub fn vae_format(mut self, format: VaeFormat) -> Self {
        self.vae_format = Some(format);
        self
    }

    /// The device to run on, by its ggml name, such as `CUDA0`.
    pub fn device(mut self, name: impl Into<String>) -> Self {
        self.device = Some(name.into());
        self
    }

    /// Memory-maps the weight files instead of reading them in.
    pub fn mmap(mut self, mmap: bool) -> Self {
        self.mmap = mmap;
        self
    }

    /// Runs the denoiser's linear layers in INT8: sd.cpp requantizes the
    /// weights it can, with one scale per output channel, on CUDA, HIP, MUSA,
    /// and Vulkan. Elsewhere, and for a layer it can't, they run as stored.
    pub fn int8(mut self, int8: bool) -> Self {
        self.int8 = int8;
        self
    }
}

/// One generation, set one by one as `OpenOptions` is. Whatever is left unset
/// keeps sd.cpp's own default.
#[derive(Clone, Debug)]
pub struct ImageParams {
    pub(crate) prompt: String,
    pub(crate) negative_prompt: String,
    pub(crate) size: Option<(u32, u32)>,
    pub(crate) references: Vec<RgbImage>,
    pub(crate) cfg: Option<f32>,
    pub(crate) flow_shift: Option<f32>,
    pub(crate) sample_method: Option<SampleMethod>,
    pub(crate) steps: Option<u32>,
    pub(crate) sigmas: Vec<f32>,
    pub(crate) loras: Vec<(PathBuf, f32)>,
    pub(crate) vae_tile: Option<u32>,
    pub(crate) seed: Option<i64>,
    pub(crate) count: Option<u32>,
}

impl ImageParams {
    /// Images of `prompt`.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: String::new(),
            size: None,
            references: Vec::new(),
            cfg: None,
            flow_shift: None,
            sample_method: None,
            steps: None,
            sigmas: Vec::new(),
            loras: Vec::new(),
            vae_tile: None,
            seed: None,
            count: None,
        }
    }

    /// What to steer away from, with classifier-free guidance.
    pub fn negative_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.negative_prompt = prompt.into();
        self
    }

    pub fn size(mut self, width: u32, height: u32) -> Self {
        self.size = Some((width, height));
        self
    }

    /// The images the model edits or draws from.
    pub fn references(mut self, images: Vec<RgbImage>) -> Self {
        self.references = images;
        self
    }

    /// Classifier-free guidance on the text.
    pub fn cfg(mut self, scale: f32) -> Self {
        self.cfg = Some(scale);
        self
    }

    /// The flow-matching time shift; unset keeps the model's own.
    pub fn flow_shift(mut self, shift: f32) -> Self {
        self.flow_shift = Some(shift);
        self
    }

    pub fn sample_method(mut self, method: SampleMethod) -> Self {
        self.sample_method = Some(method);
        self
    }

    pub fn steps(mut self, steps: u32) -> Self {
        self.steps = Some(steps);
        self
    }

    /// The noise levels to step through, ending in zero, in place of the
    /// scheduler's own.
    pub fn sigmas(mut self, sigmas: &[f32]) -> Self {
        self.sigmas = sigmas.to_vec();
        self
    }

    /// Adds the LoRA at `path` at `multiplier` strength. sd.cpp runs it beside
    /// quantized or offloaded weights and merges it into the rest.
    pub fn lora(mut self, path: impl Into<PathBuf>, multiplier: f32) -> Self {
        self.loras.push((path.into(), multiplier));
        self
    }

    /// Encodes and decodes in square tiles this many pixels a side, which
    /// takes less memory; unset runs the VAE whole.
    pub fn vae_tile(mut self, side: u32) -> Self {
        self.vae_tile = Some(side);
        self
    }

    /// sd.cpp's seed; -1 picks one at random.
    pub fn seed(mut self, seed: i64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// How many images to generate.
    pub fn count(mut self, count: u32) -> Self {
        self.count = Some(count);
        self
    }
}
