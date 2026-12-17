//! Tách nhân vật khỏi nền — cho mẫu màu nhân vật của MC-Trans (thư viện mẫu của
//! trình đọc comic). Model: ToonOut (Muratori & Seytre, 2025), BiRefNet tinh chỉnh
//! trên tranh anime, MIT; bản ONNX fp16 của sprited (trọng số fp16, vào / ra fp32),
//! chạy bằng ONNX Runtime + DirectML như manga-colorization-v2 (colorize.rs).
//!
//! `POST /cutout` chỉ trả MASK (ảnh xám cùng cỡ ảnh vào, 255 = nhân vật). Ghép lên
//! nền trắng, cắt sát quanh nhân vật là việc của app — cùng một đoạn mã cho bản này
//! và bản chạy trong trình duyệt (anime-seg), và app còn cần mask để chọn vùng giữ lại.
//!
//! Vào: ảnh co thẳng về 1024×1024 (không giữ tỉ lệ — đúng cách model được dạy),
//! RGB/255 rồi chuẩn hoá ImageNet. Ra: `mask` [1,1,1024,1024], đã qua sigmoid (0..1).

use anyhow::{Context, Result};
use image::{DynamicImage, GrayImage, imageops::FilterType};
use ort::{session::Session, value::Tensor};

/// File trong thư mục tô màu (`colorize_dir`), cạnh model manga-v2.
pub const MODEL_FILE: &str = "birefnet-toonout-fp16.onnx";
/// Ghim theo commit của kho trên Hugging Face: một bản tải lên sau không đổi được
/// thứ helper này chạy.
pub const MODEL_URL: &str = "https://huggingface.co/sprited/birefnet-toonout-onnx/resolve/2ded6fe6063fe146b7b30d8b4cfc5636df322525/birefnet-toonout-fp16.onnx";
pub const MODEL_BYTES: u64 = 492_381_880;
pub const MODEL_SHA256: &str = "213a8a98ee426ef8f02d247eb5a5a9889359e37c2e1e7e31e282d61034d08a83";

const SIDE: u32 = 1024;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Ảnh vào của model, NCHW [1,3,1024,1024].
pub fn input_tensor(img: &DynamicImage) -> Vec<f32> {
    let rgb = image::imageops::resize(&img.to_rgb8(), SIDE, SIDE, FilterType::Triangle);
    let plane = (SIDE * SIDE) as usize;
    let mut data = vec![0f32; 3 * plane];
    for (i, p) in rgb.pixels().enumerate() {
        for c in 0..3 {
            data[c * plane + i] = (p[c] as f32 / 255.0 - MEAN[c]) / STD[c];
        }
    }
    data
}

/// Mask 1024×1024 (0..1) → ảnh xám `w`×`h`.
pub fn mask_image(values: &[f32], w: u32, h: u32) -> Result<GrayImage> {
    let plane = (SIDE * SIDE) as usize;
    anyhow::ensure!(values.len() >= plane, "mask có {} giá trị, cần {plane}", values.len());
    let bytes = values[..plane]
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let small = GrayImage::from_raw(SIDE, SIDE, bytes).context("mask sai cỡ")?;
    Ok(if (w, h) == (SIDE, SIDE) {
        small
    } else {
        image::imageops::resize(&small, w, h, FilterType::Triangle)
    })
}

/// Mask của `img`, cùng cỡ với nó.
pub fn mask(session: &mut Session, img: &DynamicImage) -> Result<GrayImage> {
    let input = Tensor::from_array(([1usize, 3, SIDE as usize, SIDE as usize], input_tensor(img)))?;
    let outputs = session.run(ort::inputs!["image" => input])?;
    let (_shape, values) = outputs["mask"].try_extract_tensor::<f32>()?;
    mask_image(values, img.width(), img.height())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_is_imagenet_normalised_planes() {
        let img = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(10, 20, image::Rgb([255, 0, 128])));
        let data = input_tensor(&img);
        let plane = (SIDE * SIDE) as usize;
        assert_eq!(data.len(), 3 * plane);
        assert!((data[0] - (1.0 - 0.485) / 0.229).abs() < 1e-4);
        assert!((data[plane] - (0.0 - 0.456) / 0.224).abs() < 1e-4);
        assert!((data[2 * plane + 12345] - (128.0 / 255.0 - 0.406) / 0.225).abs() < 1e-4);
    }

    #[test]
    fn mask_is_scaled_back_and_clamped() {
        let plane = (SIDE * SIDE) as usize;
        let mut values = vec![0f32; plane];
        // nửa phải là nhân vật, kèm vài giá trị ngoài 0..1
        for y in 0..SIDE as usize {
            for x in SIDE as usize / 2..SIDE as usize {
                values[y * SIDE as usize + x] = 1.2;
            }
        }
        values[0] = -0.5;
        let out = mask_image(&values, 200, 100).expect("mask");
        assert_eq!(out.dimensions(), (200, 100));
        assert_eq!(out.get_pixel(0, 0)[0], 0);
        assert_eq!(out.get_pixel(199, 99)[0], 255);
        assert_eq!(out.get_pixel(20, 50)[0], 0);
        assert!(mask_image(&values[..10], 5, 5).is_err());
    }

    // Chạy thật: CUTOUT_ONNX=…/birefnet-toonout-fp16.onnx CUTOUT_TEST_IMG=ảnh.png
    // cargo test cutout_sample -- --nocapture. Không đặt biến thì bỏ qua (model 492 MB).
    #[test]
    fn cutout_sample() {
        let (Ok(onnx), Ok(img_path)) = (std::env::var("CUTOUT_ONNX"), std::env::var("CUTOUT_TEST_IMG")) else {
            eprintln!("CUTOUT_ONNX / CUTOUT_TEST_IMG chưa đặt — bỏ qua");
            return;
        };
        let mut session = crate::colorize::load(std::path::Path::new(&onnx)).expect("nạp model");
        let img = image::open(&img_path).expect("mở ảnh");
        let started = std::time::Instant::now();
        let out = mask(&mut session, &img).expect("tách nền");
        eprintln!("mask {}x{} sau {:?}", out.width(), out.height(), started.elapsed());
        out.save("cutout_test_mask.png").expect("ghi");
    }
}
