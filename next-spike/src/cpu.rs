//! Chế độ CPU: máy không có GPU nào koharu dùng được thì helper vẫn dò chữ, đọc chữ
//! và xoá chữ (LaMa), bằng libtorch bản CPU.
//!
//! `koharu_runtime::device()` chỉ biết GPU: không có thì trả lỗi "GPU is not
//! available", và hàm nạp thư viện của nó là hàm nội bộ. Nhưng koharu vẫn phát hành
//! libtorch bản CPU (chế độ Vulkan của nó chạy các model libtorch trên CPU), và
//! `koharu-ml` nhận `Backend::Cpu` như mọi backend khác. Nên ở đây helper tự làm
//! phần `koharu-runtime` làm cho libtorch — tải, nạp theo đúng thứ tự, gắn binding —
//! rồi đưa cho các model một `Device` CPU. Bố cục thư mục trong kho giống hệt của
//! koharu, để chế độ Vulkan (cùng dùng libtorch CPU) không tải lại.
//!
//! Không có ở chế độ này: dịch bằng helper và các model xoá chữ sinh ảnh. Cả hai
//! chạy trên llama.cpp / stable-diffusion.cpp, mà koharu không phát hành bản CPU
//! của hai thư viện đó; binding của chúng không được nạp, gọi vào là panic.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use koharu_runtime::{Backend, Device, Gpu, Status};

/// Đặt `MCTRANS_HELPER_CPU=1` để chạy CPU dù máy có GPU dùng được.
pub fn forced() -> bool {
    std::env::var("MCTRANS_HELPER_CPU")
        .is_ok_and(|value| !matches!(value.trim(), "" | "0" | "false"))
}

/// Sau khi `koharu_runtime::device()` lỗi, `gpus` là thứ `koharu_runtime::hardware()`
/// thấy: có nên chạy CPU thay không. Có, khi máy không có GPU nào koharu dùng được,
/// hoặc thứ duy nhất nó thử là Vulkan (có file loader nhưng không có thiết bị thật —
/// máy ảo, Remote Desktop). Một GPU CUDA / ROCm dùng được mà khởi động hỏng (mất mạng
/// khi tải, driver lỗi) thì KHÔNG: người dùng cần thấy lỗi đó, chứ không phải một
/// helper lặng lẽ chạy chậm đi hàng chục lần.
pub fn falls_back(gpus: &[Gpu]) -> bool {
    // koharu xếp GPU dùng được lên trước: cái đầu không dùng được thì không cái nào được.
    match gpus.first() {
        None => true,
        Some(gpu) => match gpu.status {
            Status::Unusable { .. } => true,
            Status::Failed { .. } => gpu.device.backend == Backend::Vulkan,
            Status::Usable | Status::Running { .. } => false,
        },
    }
}

/// Thư viện của libtorch bản CPU, theo thứ tự nạp: runtime OpenMP trước
/// (như `libraries()` trong `koharu-runtime/src/packages/torch.rs`).
const LIBTORCH: &[&str] = &[
    "libiomp5md.dll",
    "c10.dll",
    "torch_global_deps.dll",
    "torch_cpu.dll",
    "torch.dll",
];

/// Shim C của koharu tới libtorch.
const SHIM: &str = "koharu-torch.dll";

/// Tên file nén của koharu cho nền tảng này.
const ARCHIVE: &str = "x86_64-pc-windows-msvc-cpu";

/// Kho của koharu: `store` cạnh file exe ở bản release trên Windows, còn lại là thư
/// mục cache của người dùng (như `store::root()` của koharu-runtime).
fn store() -> PathBuf {
    match koharu_runtime::root() {
        Some(folder) => folder.join("store"),
        None => dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("koharu")
            .join("store"),
    }
}

/// Tải `url` (một file `.tar.gz` của koharu) và giải các file `.dll` vào `target`,
/// trừ khi `complete(target)` đã đúng. Giải vào thư mục tạm rồi đổi tên: thư mục
/// dở dang không bao giờ mang tên thật.
fn fetch(url: &str, target: &Path, complete: impl Fn(&Path) -> bool) -> Result<()> {
    if complete(target) {
        return Ok(());
    }
    let parent = target.parent().context("thư mục đích không có thư mục cha")?;
    let name = target
        .file_name()
        .context("thư mục đích không có tên")?
        .to_string_lossy()
        .into_owned();
    std::fs::create_dir_all(parent)
        .with_context(|| format!("không tạo được {}", parent.display()))?;
    let stage = parent.join(format!("{name}.part"));
    let _ = std::fs::remove_dir_all(&stage);
    std::fs::create_dir_all(&stage)
        .with_context(|| format!("không tạo được {}", stage.display()))?;

    tracing::info!("tải {url}");
    let response = ureq::get(url)
        .call()
        .with_context(|| format!("không tải được {url}"))?;
    let total: u64 = response
        .header("content-length")
        .and_then(|length| length.parse().ok())
        .unwrap_or(0);
    let label = url.rsplit('/').nth(1).map_or(name.clone(), |tag| format!("{tag}/{name}"));
    let reader = crate::progress::Counted::new(response.into_reader(), label, total);
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(reader));
    let unpacked: Result<()> = (|| {
        for entry in archive.entries()? {
            let mut entry = entry?;
            let library = entry
                .path()?
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("dll"));
            if library {
                entry.unpack_in(&stage)?;
            }
        }
        Ok(())
    })();
    if let Err(error) = unpacked {
        let _ = std::fs::remove_dir_all(&stage);
        return Err(error).with_context(|| format!("tải {url} bị đứt giữa chừng"));
    }
    if !complete(&stage) {
        let _ = std::fs::remove_dir_all(&stage);
        anyhow::bail!("{url} không có đủ thư viện cần dùng");
    }
    let _ = std::fs::remove_dir_all(target);
    std::fs::rename(&stage, target)
        .with_context(|| format!("không đặt được {}", target.display()))?;
    Ok(())
}

/// Nạp một thư viện cho tới hết đời tiến trình; các thư viện nạp sau tìm thấy nó
/// đã có sẵn (như `preload` của koharu-runtime).
#[cfg(windows)]
fn preload(path: &Path) -> Result<()> {
    use libloading::os::windows::{
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library,
    };
    // Loader chỉ tìm thư mục của thư viện (nơi có các thư viện nó cần) khi đường
    // dẫn dùng dấu gạch ngược.
    let path: PathBuf = path.components().collect();
    let library = unsafe {
        Library::load_with_flags(
            &path,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    }
    .with_context(|| format!("không nạp được {}", path.display()))?;
    std::mem::forget(library);
    Ok(())
}

/// Tải (lần đầu, khoảng 70 MB) và nạp libtorch bản CPU cùng shim của koharu.
#[cfg(all(windows, target_arch = "x86_64"))]
fn prepare() -> Result<()> {
    let root = store();
    let libtorch = root.join("torch").join(koharu_torch_sys::LIBTORCH).join(ARCHIVE);
    let shim = root.join("koharu-torch").join(koharu_torch_sys::SHIM).join(ARCHIVE);
    let release = "https://github.com/koharu-rs/torch/releases/download";
    fetch(
        &format!("{release}/{}/{ARCHIVE}.tar.gz", koharu_torch_sys::LIBTORCH),
        &libtorch,
        |folder| LIBTORCH.iter().all(|library| folder.join(library).is_file()),
    )?;
    fetch(
        &format!("{release}/{}/{ARCHIVE}.tar.gz", koharu_torch_sys::SHIM),
        &shim,
        |folder| folder.join(SHIM).is_file(),
    )?;

    for library in LIBTORCH {
        preload(&libtorch.join(library))?;
    }
    // Các hàm C của chính libtorch mà shim dùng nằm trong torch_cpu.
    match koharu_torch_sys::load(&[&shim.join(SHIM), &libtorch.join("torch_cpu.dll")]) {
        Ok(()) => {}
        // Lần thử Vulkan của koharu (hỏng ở llama.cpp, sau libtorch) đã gắn binding
        // vào chính bản CPU này rồi.
        Err(error) if error.to_string().contains("already loaded") => {}
        Err(error) => return Err(error).context("không gắn được binding của libtorch"),
    }
    // koharu bật công tắc này một lần trước khi model nào chạy; trên CPU nó không
    // làm gì, nhưng giữ cho giống.
    let error = unsafe {
        koharu_torch_sys::aten_set_setting(koharu_torch_sys::ATEN_CUDNN_ENABLED, 1)
    };
    anyhow::ensure!(error == 0, "libtorch không có thiết lập cuDNN");
    Ok(())
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn prepare() -> Result<()> {
    anyhow::bail!("chế độ CPU mới chỉ có cho Windows x64")
}

/// Chuẩn bị libtorch bản CPU và trả về thiết bị CPU cho các model. Gọi một lần, và
/// chỉ khi `koharu_runtime::device()` chưa nạp được libtorch bản GPU: binding của
/// libtorch chỉ gắn được một lần trong đời tiến trình.
pub async fn start() -> Result<&'static Device> {
    tokio::task::spawn_blocking(prepare)
        .await
        .context("luồng chuẩn bị chế độ CPU đã dừng")??;
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
    Ok(Box::leak(Box::new(Device {
        name: "CPU".to_owned(),
        index: 0,
        description: format!("CPU ({threads} luồng)"),
        backend: Backend::Cpu,
        integrated: true,
    })))
}

#[cfg(test)]
mod tests {
    use koharu_runtime::{Memory, Reason};

    use super::*;

    fn gpu(backend: Backend, status: Status) -> Gpu {
        Gpu {
            device: Device {
                name: "X0".to_owned(),
                index: 0,
                description: "thử".to_owned(),
                backend,
                integrated: false,
            },
            status,
        }
    }

    const CUDA: Backend = Backend::Cuda { compute_capability: 89 };
    const OLD: Backend = Backend::Cuda { compute_capability: 61 };

    fn failed() -> Status {
        Status::Failed { error: "hỏng".to_owned() }
    }

    fn too_old() -> Status {
        Status::Unusable {
            reason: Reason::Architecture { compute_capability: 61, required: 75 },
        }
    }

    #[test]
    fn a_machine_with_no_gpu_runs_on_the_cpu() {
        assert!(falls_back(&[]));
    }

    #[test]
    fn a_machine_whose_gpus_are_all_unusable_runs_on_the_cpu() {
        assert!(falls_back(&[gpu(OLD, too_old())]));
    }

    #[test]
    fn a_vulkan_loader_without_a_device_runs_on_the_cpu() {
        assert!(falls_back(&[gpu(Backend::Vulkan, failed())]));
        // Card NVIDIA đời cũ đứng sau Vulkan trong danh sách.
        assert!(falls_back(&[gpu(Backend::Vulkan, failed()), gpu(OLD, too_old())]));
    }

    #[test]
    fn a_usable_gpu_that_failed_to_start_is_an_error_not_a_fallback() {
        assert!(!falls_back(&[gpu(CUDA, failed())]));
        assert!(!falls_back(&[gpu(Backend::Rocm { target: "gfx1100" }, failed())]));
        assert!(!falls_back(&[gpu(CUDA, failed()), gpu(Backend::Vulkan, Status::Usable)]));
    }

    #[test]
    fn a_running_gpu_never_falls_back() {
        let running = Status::Running { memory: Memory { free: 1, total: 2 } };
        assert!(!falls_back(&[gpu(CUDA, running)]));
        assert!(!falls_back(&[gpu(CUDA, Status::Usable)]));
    }
}
