//! Các model tô màu của `/colorize`, và model nào hợp với máy đang chạy.
//!
//! Bốn bậc, mạnh trước:
//!
//! | engine             | model                                         | cần (ước lượng) |
//! | ------------------ | --------------------------------------------- | --------------- |
//! | `panelpainter-aio` | Rapid AIO fp8 + PanelPainter                  | VRAM 30 GiB     |
//! | `panelpainter-aio-q6` | Rapid AIO v20 Q6_K + PanelPainter          | VRAM 20 GiB     |
//! | `panelpainter-aio-q4` | Rapid AIO v20 Q4_K + PanelPainter          | VRAM 18 GiB     |
//! | `panelpainter-aio-q2` | Rapid AIO v20 Q2_K + PanelPainter          | VRAM 12 GiB     |
//! | `panelpainter`     | Rapid AIO v20 Q3_K + PanelPainter             | VRAM 15 GiB     |
//! | `qwen-image`       | Qwen-Image 2.1 Turbo Q4 (model xoá chữ sinh ảnh) | VRAM 7,5 GiB |
//! | `manga-v2`         | manga-colorization-v2 qua DirectML            | GPU DX12 bất kỳ |
//!
//! Chỉ MỘT mốc là đo thật: RTX 4090 (24 GB, ứng dụng khác giữ 4,4 GB) chạy
//! bộ 2511 Q3_K_M + Lightning (`panelpainter` đến 0.2.3) 18–20 giây một trang, còn `panelpainter-aio` 74–92 giây vì model
//! 19,5 GB không nằm trọn trên card; `panelpainter-aio-q6` 41–47 giây (lần đầu 76 giây,
//! gồm nạp model), dùng khoảng 19 GB VRAM. Các ngưỡng còn lại suy từ cỡ file: chưa có máy
//! 8, 12, 16 hay 32 GB nào chạy thử. Vì vậy `fits` chỉ là GỢI Ý — người dùng vẫn
//! chọn được engine bất kỳ.

use koharu_runtime::Repository;

use crate::panel::Preset;

const GIB: u64 = 1024 * 1024 * 1024;

/// Qwen-Image 2.1 Turbo: đúng các file `koharu_ml::qwen_image` tải (nó không cho
/// xem danh sách đó). Đổi commit koharu thì dò lại ở `qwen_image/mod.rs`.
const QWEN_IMAGE_FILES: [(Repository, &str, u64); 4] = [
    (
        Repository::model("unsloth/Qwen-Image-2.1-Turbo-GGUF", "bd53e520a64472adaff780da0b2f2d7eb1605e30"),
        "qwen-image-2.1-turbo-Q4_K_M.gguf",
        4_199_565_120,
    ),
    (
        Repository::model("Comfy-Org/Qwen-Image-2.1", "aacf31a6d48e707f352ecba714cee0680da3479b"),
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        675_509_688,
    ),
    (
        Repository::model("Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96"),
        "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        5_027_784_800,
    ),
    (
        Repository::model("Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96"),
        "mmproj-Qwen3VL-8B-Instruct-F16.gguf",
        1_159_029_824,
    ),
];

/// Cỡ ba file của manga-colorization-v2 (model, ONNX Runtime, DirectML).
const MANGA_V2_BYTES: u64 = 160 * 1024 * 1024;

/// Máy đang chạy helper. Số 0 = không đọc được.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Machine {
    /// Chế độ CPU: không có model sinh ảnh nào.
    pub cpu: bool,
    /// Tổng VRAM của card, byte.
    pub vram: u64,
    /// Tổng RAM, byte.
    pub ram: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    PanelAio,
    PanelAioQ6,
    PanelAioQ4,
    PanelAioQ2,
    Panel,
    QwenImage,
    MangaV2,
}

impl Engine {
    /// Mạnh trước: `recommended` lấy cái đầu tiên máy chạy nổi.
    pub const ALL: [Self; 7] = [
        Self::PanelAio,
        Self::PanelAioQ6,
        Self::PanelAioQ4,
        Self::Panel,
        Self::QwenImage,
        Self::PanelAioQ2,
        Self::MangaV2,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::PanelAio => Preset::Aio.name(),
            Self::PanelAioQ6 => Preset::AioQ6.name(),
            Self::PanelAioQ4 => Preset::AioQ4.name(),
            Self::PanelAioQ2 => Preset::AioQ2.name(),
            Self::Panel => Preset::Q3.name(),
            Self::QwenImage => "qwen-image",
            Self::MangaV2 => "manga-v2",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PanelAio => Preset::Aio.label(),
            Self::PanelAioQ6 => Preset::AioQ6.label(),
            Self::PanelAioQ4 => Preset::AioQ4.label(),
            Self::PanelAioQ2 => Preset::AioQ2.label(),
            Self::Panel => Preset::Q3.label(),
            Self::QwenImage => "Qwen-Image 2.1 Turbo",
            Self::MangaV2 => "manga-colorization-v2",
        }
    }

    /// Bậc cấu hình máy mà engine này dành cho.
    pub fn tier(self) -> &'static str {
        match self {
            Self::PanelAio | Self::PanelAioQ6 | Self::PanelAioQ4 => "strong",
            Self::Panel => "medium",
            Self::QwenImage | Self::PanelAioQ2 => "light",
            Self::MangaV2 => "basic",
        }
    }

    /// VRAM tối thiểu để chạy ở tốc độ dùng được, byte.
    pub fn min_vram(self) -> u64 {
        match self {
            Self::PanelAio => 30 * GIB,
            // Đo trên RTX 4090: khoảng 19 GB VRAM khi vẽ (model 17 GB + phần tính toán).
            Self::PanelAioQ6 => 20 * GIB,
            // 13,3 GB model vẽ: chừng 15–16 GB khi vẽ (ước lượng từ Q6, chưa đo).
            Self::PanelAioQ4 => 18 * GIB,
            // 7,4 GB model vẽ + 2,4 GB LoRA + khoảng 2,5 GB tính toán (ước lượng, chưa đo).
            Self::PanelAioQ2 => 12 * GIB,
            // 10 GB model vẽ + 2,4 GB LoRA + khoảng 2,5 GB tính toán (ước lượng, chưa đo).
            Self::Panel => 15 * GIB,
            Self::QwenImage => 15 * GIB / 2,
            Self::MangaV2 => 0,
        }
    }

    /// RAM tối thiểu, byte: bộ mã hoá chữ nằm ở RAM, file model được ánh xạ vào bộ nhớ.
    pub fn min_ram(self) -> u64 {
        match self {
            Self::PanelAio => 48 * GIB,
            Self::PanelAioQ6 => 32 * GIB,
            Self::PanelAioQ4 => 32 * GIB,
            Self::PanelAioQ2 => 24 * GIB,
            Self::Panel => 24 * GIB,
            Self::QwenImage => 12 * GIB,
            Self::MangaV2 => 0,
        }
    }

    /// Độ phân giải chọn được ở `/colorize` (`resolution`), chuẩn trước; rỗng = không chọn.
    pub fn resolutions(self) -> &'static [&'static str] {
        match self {
            Self::PanelAio | Self::PanelAioQ6 | Self::PanelAioQ4 | Self::PanelAioQ2 | Self::Panel => {
                &["standard", "high"]
            }
            Self::QwenImage | Self::MangaV2 => &[],
        }
    }

    /// Model sinh ảnh nhận ảnh mẫu màu và hạt giống; manga-v2 thì không.
    pub fn generative(self) -> bool {
        self != Self::MangaV2
    }

    /// Máy có hợp với engine này không. Không đọc được VRAM / RAM thì coi như không
    /// đủ cho model sinh ảnh: gợi ý nhầm một lượt tải 19 GB tệ hơn gợi ý dè dặt.
    pub fn fits(self, machine: &Machine) -> bool {
        if !self.generative() {
            return true;
        }
        !machine.cpu && machine.vram >= self.min_vram() && machine.ram >= self.min_ram()
    }

    /// Tổng cỡ file của engine.
    pub fn bytes(self) -> u64 {
        match self {
            Self::PanelAio => Preset::Aio.bytes(),
            Self::PanelAioQ6 => Preset::AioQ6.bytes(),
            Self::PanelAioQ4 => Preset::AioQ4.bytes(),
            Self::PanelAioQ2 => Preset::AioQ2.bytes(),
            Self::Panel => Preset::Q3.bytes(),
            Self::QwenImage => QWEN_IMAGE_FILES.iter().map(|(_, _, bytes)| bytes).sum(),
            Self::MangaV2 => MANGA_V2_BYTES,
        }
    }

    /// Phần còn phải tải về; `manga_v2_ready`: ba file của manga-v2 đã có chưa (chúng
    /// không nằm trong kho Hugging Face).
    pub fn missing_bytes(self, manga_v2_ready: bool) -> u64 {
        match self {
            Self::PanelAio => Preset::Aio.missing_bytes(),
            Self::PanelAioQ6 => Preset::AioQ6.missing_bytes(),
            Self::PanelAioQ4 => Preset::AioQ4.missing_bytes(),
            Self::PanelAioQ2 => Preset::AioQ2.missing_bytes(),
            Self::Panel => Preset::Q3.missing_bytes(),
            Self::QwenImage => QWEN_IMAGE_FILES
                .iter()
                .filter(|(repository, name, _)| !repository.exists(name))
                .map(|(_, _, bytes)| bytes)
                .sum(),
            Self::MangaV2 => {
                if manga_v2_ready { 0 } else { MANGA_V2_BYTES }
            }
        }
    }
}

/// Engine mạnh nhất mà máy chạy nổi.
pub fn recommended(machine: &Machine) -> Engine {
    Engine::ALL
        .into_iter()
        .find(|engine| engine.fits(machine))
        .unwrap_or(Engine::MangaV2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine(vram_gib: u64, ram_gib: u64) -> Machine {
        // Card "24 GB" báo 23,99 GiB, máy "64 GB" báo 63,7 GiB: trừ đi một chút.
        Machine { cpu: false, vram: vram_gib * GIB - GIB / 100, ram: ram_gib * GIB - GIB / 2 }
    }

    #[test]
    fn each_machine_gets_the_strongest_engine_it_can_run() {
        assert_eq!(recommended(&machine(32, 64)), Engine::PanelAio);
        // Máy đo thật: RTX 4090, 64 GB RAM.
        assert_eq!(recommended(&machine(24, 64)), Engine::PanelAioQ6);
        assert_eq!(recommended(&machine(16, 32)), Engine::Panel);
        assert_eq!(recommended(&machine(8, 16)), Engine::QwenImage);
        assert_eq!(recommended(&machine(6, 16)), Engine::MangaV2);
    }

    #[test]
    fn little_ram_holds_a_big_card_back() {
        assert_eq!(recommended(&machine(32, 32)), Engine::Panel);
        assert_eq!(recommended(&machine(24, 16)), Engine::QwenImage);
        assert_eq!(recommended(&machine(24, 8)), Engine::MangaV2);
    }

    #[test]
    fn cpu_mode_and_an_unreadable_card_get_the_basic_engine() {
        let cpu = Machine { cpu: true, ..machine(24, 64) };
        assert_eq!(recommended(&cpu), Engine::MangaV2);
        assert_eq!(recommended(&Machine { cpu: false, vram: 0, ram: 0 }), Engine::MangaV2);
        // Vẫn chọn tay được: `fits` chỉ là gợi ý.
        assert!(!Engine::Panel.fits(&cpu));
        assert!(Engine::MangaV2.fits(&cpu));
    }

    #[test]
    fn engines_are_listed_strongest_first_under_the_names_colorize_takes() {
        let names: Vec<_> = Engine::ALL.iter().map(|engine| engine.name()).collect();
        assert_eq!(names, ["panelpainter-aio", "panelpainter-aio-q6", "panelpainter-aio-q4", "panelpainter", "qwen-image", "panelpainter-aio-q2", "manga-v2"]);
        assert_eq!(Engine::QwenImage.bytes(), 11_061_889_432);
    }
}
