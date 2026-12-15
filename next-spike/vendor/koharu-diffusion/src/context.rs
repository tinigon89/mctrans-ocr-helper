use std::{
    cell::RefCell,
    ffi::{CStr, c_char, c_void},
    ptr::{self, NonNull},
    slice,
    sync::{
        Arc, Once,
        atomic::{AtomicBool, Ordering},
    },
};

use image::{DynamicImage, RgbImage, RgbaImage};
use koharu_diffusion_sys as sys;
use koharu_runtime::{Library, Turn};

use crate::{ContextParams, GenerateError, ImageParams, LoadError, StatusError, options::Options};

/// sd.cpp's log goes to `tracing` from the first model loaded on: sd.cpp
/// keeps one log callback for the process.
static LOG: Once = Once::new();

thread_local! {
    /// What sd.cpp warned of or failed on during this thread's generation.
    static LOGGED: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

/// A loaded model. sd.cpp keeps its last few prompt encodings
/// (`conditioning_cache_size`, 4 by default), so the same prompt for every
/// crop is encoded once.
#[derive(Debug)]
pub struct Context {
    context: Arc<Raw>,
}

/// Stops the generation its model is running or waiting to run, from any
/// thread.
#[derive(Clone, Debug)]
pub struct Canceller(Arc<Raw>);

/// sd.cpp's context, freed once neither its model nor a canceller holds it.
#[derive(Debug)]
struct Raw {
    pointer: NonNull<sys::sd_ctx_t>,
    /// A stop, which sd.cpp forgets as a generation starts.
    stopped: AtomicBool,
    /// MC-Trans: chương trình DGL của lần `generate` gần nhất.
    program: std::sync::Mutex<Option<String>>,
}

// sd.cpp runs one call at a time on a context, refusing another as busy
// (`GenerationRun` takes the context's mutex with `try_to_lock`), and a
// canceller only sets its atomic cancel flag, so the context may be shared
// between threads.
unsafe impl Send for Raw {}
unsafe impl Sync for Raw {}

impl Drop for Raw {
    fn drop(&mut self) {
        let _turn = Turn::take(Library::Ggml);
        unsafe { sys::sd_ctx_free(self.pointer.as_ptr()) };
    }
}

impl Canceller {
    /// Stops the model's generation as soon as sd.cpp can, or before it starts
    /// when its turn hasn't come, which then fails as cancelled.
    pub fn cancel(&self) {
        self.0.stopped.store(true, Ordering::Relaxed);
        unsafe { sys::sd_cancel_generation(self.0.pointer.as_ptr(), sys::SD_CANCEL_ALL) };
        // MC-Trans: và chương trình DGL đang chạy trên context này, nếu có.
        let script = unsafe { sys::sd_ctx_get_dgl_ctx(self.0.pointer.as_ptr()) };
        if !script.is_null() {
            unsafe { sys::sd_dgl_ctx_cancel(script) };
        }
    }
}

impl Context {
    pub fn canceller(&self) -> Canceller {
        Canceller(Arc::clone(&self.context))
    }

    /// The model `params` names. sd.cpp reads its files' metadata now and
    /// its weights when a generation first needs them.
    pub fn load(params: &ContextParams) -> Result<Self, LoadError> {
        // On the thread that logs, not sd.cpp's output thread: `LOGGED` keeps
        // what the generating thread logged.
        LOG.call_once(|| unsafe { sys::sd_set_log_callback(Some(log), ptr::null_mut(), false) });
        let options = Options::context().ok_or(LoadError::NullResult)?;
        // MC-Trans: sáu dòng dưới.
        options.set("diffusion_model_path", params.diffusion_model.as_deref())?;
        options.set("model_path", params.model.as_deref())?;
        options.set("model_args", params.model_args.as_deref())?;
        options.set("params_backend", params.params_backend.as_deref())?;
        options.set("max_vram", params.max_vram.as_deref())?;
        options.set("lora_apply_mode", params.lora_apply_mode.as_deref())?;
        options.set("attn_type", params.attn_type.as_deref())?;
        options.set("vae_path", params.vae.as_deref())?;
        options.set("llm_path", params.llm.as_deref())?;
        options.set("llm_vision_path", params.llm_vision.as_deref())?;
        options.set("vae_format", params.vae_format)?;
        options.set("backend", params.device.as_deref())?;
        options.set("enable_mmap", params.mmap)?;
        options.set("linear_type", params.int8.then_some("diffusion=i8"))?;
        // A model's weights are read in when a generation first needs it, as
        // far as free memory holds, rather than as each step needs them.
        options.set("eager_load", true)?;

        let mut context = ptr::null_mut();
        let status = {
            let _turn = Turn::take(Library::Ggml);
            unsafe { sys::sd_ctx_create(options.as_ptr(), &mut context) }
        };
        if status != sys::SD_STATUS_OK {
            return Err(StatusError::last(status).into());
        }
        let context = Self {
            context: Arc::new(Raw {
                pointer: NonNull::new(context).ok_or(LoadError::NullResult)?,
                stopped: AtomicBool::new(false),
                program: std::sync::Mutex::new(None),
            }),
        };
        if !unsafe { sys::sd_ctx_supports_image_generation(context.context.pointer.as_ptr()) } {
            return Err(LoadError::NoImages);
        }
        Ok(context)
    }

    /// The images generated, RGB or RGBA as the model makes them. sd.cpp
    /// runs one generation at a time on a model, and fails another started
    /// meanwhile as busy.
    pub fn generate(&self, params: &ImageParams) -> Result<Vec<DynamicImage>, GenerateError> {
        self.context.stopped.store(false, Ordering::Relaxed);
        let options = Options::image().ok_or(GenerateError::NullResult)?;
        options.set("prompt", params.prompt.as_str())?;
        options.set("negative_prompt", params.negative_prompt.as_str())?;
        options.set("width", params.size.map(|(width, _)| width))?;
        options.set("height", params.size.map(|(_, height)| height))?;
        options.set("ref_images", params.references.as_slice())?;
        options.set("sample.guidance.txt_cfg", params.cfg)?;
        options.set("sample.flow_shift", params.flow_shift)?;
        options.set("sample.method", params.sample_method)?;
        options.set("sample.steps", params.steps)?;
        options.set("sample.sigmas", params.sigmas.as_slice())?;
        options.set("loras", params.loras.as_slice())?;
        options.set("seed", params.seed)?;
        options.set("batch_count", params.count)?;
        options.set("vae_tiling.enabled", params.vae_tile.map(|_| true))?;
        options.set("vae_tiling.tile_size_w", params.vae_tile)?;
        options.set("vae_tiling.tile_size_h", params.vae_tile)?;

        let _turn = Turn::take(Library::Ggml);
        if self.context.stopped.load(Ordering::Relaxed) {
            return Err(StatusError::Cancelled("stopped before its turn".to_owned()).into());
        }
        let mut result = ptr::null_mut();
        LOGGED.set(Some(Vec::new()));
        let status = unsafe {
            sys::sd_generate_image(self.context.pointer.as_ptr(), options.as_ptr(), &mut result)
        };
        let logged = LOGGED.take().unwrap_or_default();
        match status {
            sys::SD_STATUS_OK => {}
            // sd.cpp's own reason for a generation that failed partway names
            // only the step that failed, such as encoding the prompt, so what
            // it logged as the call ran is the reason, such as the memory the
            // step needed.
            sys::SD_STATUS_GENERATION_FAILED if !logged.is_empty() => {
                return Err(StatusError::GenerationFailed(logged.join("; ")).into());
            }
            status => return Err(StatusError::last(status).into()),
        }
        let generated = Generated(NonNull::new(result).ok_or(GenerateError::NullResult)?);
        let images = generated.images()?;
        let program = generated.program();
        if let (Ok(path), Some(program)) = (std::env::var("MCTRANS_DUMP_DGL"), &program) {
            let _ = std::fs::write(path, program);
        }
        *self.program_slot() = program;
        Ok(images)
    }

    /// MC-Trans: chương trình DGL mà lần `generate` gần nhất đã chạy (sd.cpp tự sinh nó từ
    /// các tuỳ chọn). Dùng làm khuôn cho `run_script`.
    pub fn last_program(&self) -> Option<String> {
        self.program_slot().clone()
    }

    fn program_slot(&self) -> std::sync::MutexGuard<'_, Option<String>> {
        self.context.program.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// MC-Trans: chạy một chương trình DGL trên chính context này — cùng bộ đệm model với
    /// `generate`, nên các lệnh `load_*` giống hệt chương trình sd.cpp sinh ra không nạp
    /// lại gì. `images` là các tham số của `fn main(...)`, theo thứ tự tên. Trả về ảnh
    /// trường `image` của kết quả.
    pub fn run_script(
        &self,
        source: &str,
        images: &[(&str, &RgbImage)],
    ) -> Result<DynamicImage, GenerateError> {
        use std::ffi::CString;
        self.context.stopped.store(false, Ordering::Relaxed);
        let script = unsafe { sys::sd_ctx_get_dgl_ctx(self.context.pointer.as_ptr()) };
        if script.is_null() {
            return Err(GenerateError::NullResult);
        }
        let source = CString::new(source).map_err(|_| GenerateError::NullResult)?;
        let names: Vec<CString> = images
            .iter()
            .map(|(name, _)| CString::new(*name).map_err(|_| GenerateError::NullResult))
            .collect::<Result<_, _>>()?;
        let tensors: Vec<crate::options::Tensor> = images
            .iter()
            .map(|(_, image)| crate::options::Tensor::new(image).ok_or(GenerateError::NullResult))
            .collect::<Result<_, _>>()?;
        let inputs: Vec<sys::sd_dgl_input_t> = names
            .iter()
            .zip(&tensors)
            .map(|(name, tensor)| sys::sd_dgl_input_t {
                name: name.as_ptr(),
                kind: sys::SD_DGL_INPUT_TENSOR,
                value: sys::sd_dgl_input_t__bindgen_ty_1 { tensor: tensor.as_ptr() },
            })
            .collect();

        let _turn = Turn::take(Library::Ggml);
        if self.context.stopped.load(Ordering::Relaxed) {
            return Err(StatusError::Cancelled("stopped before its turn".to_owned()).into());
        }
        let mut result = ptr::null_mut();
        LOGGED.set(Some(Vec::new()));
        let status = unsafe {
            sys::sd_dgl_run(script, source.as_ptr(), inputs.as_ptr(), inputs.len(), &mut result)
        };
        let logged = LOGGED.take().unwrap_or_default();
        match status {
            sys::SD_STATUS_OK => {}
            sys::SD_STATUS_GENERATION_FAILED if !logged.is_empty() => {
                return Err(StatusError::GenerationFailed(logged.join("; ")).into());
            }
            status => return Err(StatusError::last(status).into()),
        }
        let result = ScriptResult(NonNull::new(result).ok_or(GenerateError::NullResult)?);
        let tensor = unsafe { sys::sd_dgl_result_tensor(result.0.as_ptr(), c"image".as_ptr()) };
        copied(tensor).ok_or(GenerateError::Output)
    }
}

/// A generation's result, which owns its images until it's freed.
struct Generated(NonNull<sys::sd_result_t>);

impl Generated {
    /// Its images, copied out.
    fn images(&self) -> Result<Vec<DynamicImage>, GenerateError> {
        let count = unsafe { sys::sd_result_get_image_count(self.0.as_ptr()) };
        if count == 0 {
            return Err(GenerateError::Output);
        }
        (0..count)
            .map(|index| {
                copied(unsafe { sys::sd_result_get_image(self.0.as_ptr(), index) })
                    .ok_or(GenerateError::Output)
            })
            .collect()
    }
}

impl Generated {
    /// Chương trình DGL của ảnh đầu.
    fn program(&self) -> Option<String> {
        let info = unsafe { sys::sd_result_get_generation_info(self.0.as_ptr(), 0) };
        (!info.is_null()).then(|| unsafe { CStr::from_ptr(info) }.to_string_lossy().into_owned())
    }
}

impl Drop for Generated {
    fn drop(&mut self) {
        unsafe { sys::sd_result_free(self.0.as_ptr()) };
    }
}

/// Kết quả của một chương trình DGL, giữ các tensor của nó tới khi được giải phóng.
struct ScriptResult(NonNull<sys::sd_dgl_result_t>);

impl Drop for ScriptResult {
    fn drop(&mut self) {
        unsafe { sys::sd_dgl_result_free(self.0.as_ptr()) };
    }
}

/// A result's image, copied out; `None` when it isn't the `[channels, width,
/// height]` RGB or RGBA image sd.cpp makes.
fn copied(tensor: *const sys::sd_tensor_t) -> Option<DynamicImage> {
    if tensor.is_null() {
        return None;
    }
    // MC-Trans: chương trình DGL trả ảnh F32 0..1, có khi kèm chiều thứ tư (khung) bằng 1.
    let rank = unsafe { sys::sd_tensor_rank(tensor) };
    if rank != 3 && !(rank == 4 && unsafe { sys::sd_tensor_dim(tensor, 3) } == 1) {
        return None;
    }
    let kind = unsafe { sys::sd_tensor_type(tensor) };
    let [channels, width, height] =
        [0, 1, 2].map(|axis| u32::try_from(unsafe { sys::sd_tensor_dim(tensor, axis) }).ok());
    let (channels, width, height) = (channels?, width?, height?);
    let count = (channels * width * height) as usize;
    let data = unsafe { sys::sd_tensor_data(tensor) };
    if data.is_null() {
        return None;
    }
    let length = unsafe { sys::sd_tensor_byte_size(tensor) };
    let pixels = if kind == sys::SD_TENSOR_U8 as sys::sd_tensor_type_t && length >= count {
        unsafe { slice::from_raw_parts(data.cast::<u8>(), count) }.to_vec()
    } else if kind == sys::SD_TENSOR_F32 as sys::sd_tensor_type_t && length >= count * 4 {
        unsafe { slice::from_raw_parts(data.cast::<f32>(), count) }
            .iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    } else {
        return None;
    };
    match channels {
        3 => RgbImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgb8),
        4 => RgbaImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgba8),
        _ => None,
    }
}

unsafe extern "C" fn log(level: sys::sd_log_level_t, text: *const c_char, _: *mut c_void) {
    // A panic never unwinds into C.
    let _ = std::panic::catch_unwind(|| {
        if text.is_null() {
            return;
        }
        let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        let text = text.trim_end();
        if matches!(level, sys::SD_LOG_ERROR | sys::SD_LOG_WARN) {
            LOGGED.with_borrow_mut(|logged| {
                if let Some(logged) = logged {
                    logged.push(text.to_owned());
                }
            });
        }
        match level {
            sys::SD_LOG_ERROR => tracing::error!(target: "stable-diffusion.cpp", "{text}"),
            sys::SD_LOG_WARN => tracing::warn!(target: "stable-diffusion.cpp", "{text}"),
            sys::SD_LOG_INFO => tracing::info!(target: "stable-diffusion.cpp", "{text}"),
            _ => tracing::debug!(target: "stable-diffusion.cpp", "{text}"),
        }
    });
}
