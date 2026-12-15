//! Tô màu bằng model sửa ảnh theo lời nhắc (Qwen-Image 2.1), thử nghiệm.
//!
//! Model sinh ra CẢ trang, ở khoảng 1 megapixel: nhỏ hơn trang gốc, và nét vẽ, chữ
//! đi qua VAE nên mềm đi, có khi lệch. Dùng thẳng ảnh đó thì trang tô màu mờ hơn
//! trang đen trắng. `merge` vì vậy chỉ lấy của model hai thứ nó làm tốt — màu, và
//! mảng sáng tối lớn (bóng đổ, da không còn trắng như giấy) — còn nét là của trang
//! gốc:
//!
//!   độ sáng  = tần số thấp của ảnh sinh + tần số cao của trang gốc
//!   màu      = của ảnh sinh, phóng lên cỡ trang gốc
//!
//! Không lấy nguyên độ sáng của trang gốc: trang đen trắng chỉ có giấy trắng và mực
//! đen, màu đặt lên độ sáng 255 thì bạc thành gần trắng.
//!
//! Cách đó hợp với trang nét trơn. Trang có screentone thì không: model xoá hạt
//! tone thành mảng màu phẳng, tần số cao của trang gốc lại mang hạt tone về, và
//! quanh mỗi mảng tone hiện một quầng sáng. `restore` là cách thứ hai: giữ nguyên
//! ảnh model vẽ, chỉ trả lại đúng vùng CHỮ từ trang gốc — thứ duy nhất model vẽ lại
//! sai (mất dấu tiếng Việt, đổi chữ cái).

use image::{GrayImage, Rgb, RgbImage, imageops};

/// Lời nhắc mặc định. Dặn giữ nguyên nét và chữ: phần `merge` sửa được nét mềm,
/// không sửa được một nhân vật bị vẽ lại chỗ khác.
pub const PROMPT: &str = "Colorize this black and white manga page with natural, vivid anime colors: \
skin tones, hair, clothes, backgrounds. Keep every line, every character, every speech bubble and \
all the text exactly where they are; speech bubbles stay white. Do not redraw, add or remove anything.";

/// Lời nhắc khi có ảnh mẫu đi trước trang cần tô.
pub const PROMPT_WITH_REFERENCE: &str = "Colorize the second image, a black and white manga page, \
in full vivid color: backgrounds, walls, sky, sound effects, skin, hair and clothes are all colored, \
nothing stays gray. The first image shows a character in color. Wherever this character appears in \
the second image, in every panel, give them exactly the same hair color, eye color and clothes \
colors as in the first image. Keep every line, every speech bubble and all the text of the second \
image exactly where they are; speech bubbles stay white. Do not redraw, add or remove anything.";

/// Lời nhắc cho Qwen-Image: câu mặc định, thêm gợi ý màu `hint` của người dùng.
pub fn prompt(reference: bool, hint: Option<&str>) -> String {
    let base = if reference { PROMPT_WITH_REFERENCE } else { PROMPT };
    match hint {
        Some(hint) => format!("{base} Use these colors: {hint}."),
        None => base.to_owned(),
    }
}

/// Bán kính (sigma, tính theo pixel của ẢNH SINH) chia tần số thấp / cao: đủ rộng để
/// nuốt nét mềm của model, đủ hẹp để bóng đổ của nó còn lại.
const SPLIT_SIGMA: f32 = 2.0;

/// Trang tô màu ở cỡ của `original`: màu và mảng sáng tối của `generated`, nét của
/// `original`.
pub fn merge(original: &RgbImage, generated: &RgbImage) -> RgbImage {
    let (width, height) = original.dimensions();
    let scale = width as f32 / generated.width().max(1) as f32;
    let colors = if generated.dimensions() == (width, height) {
        generated.clone()
    } else {
        imageops::resize(generated, width, height, imageops::FilterType::CatmullRom)
    };
    let sigma = SPLIT_SIGMA * scale.max(1.0);
    let sharp = luma(original);
    let soft = luma(&colors);
    let sharp_low = imageops::blur(&sharp, sigma);
    let soft_low = imageops::blur(&soft, sigma);

    let mut out = RgbImage::new(width, height);
    for (x, y, pixel) in out.enumerate_pixels_mut() {
        let detail = f32::from(sharp.get_pixel(x, y).0[0]) - f32::from(sharp_low.get_pixel(x, y).0[0]);
        let light = (f32::from(soft_low.get_pixel(x, y).0[0]) + detail).clamp(0.0, 255.0);
        let [r, g, b] = colors.get_pixel(x, y).0.map(f32::from);
        // BT.601: giữ hai kênh màu của ảnh sinh, thay độ sáng.
        let own = 0.299 * r + 0.587 * g + 0.114 * b;
        let (cb, cr) = (b - own, r - own);
        let red = light + cr;
        let blue = light + cb;
        let green = (light - 0.299 * red - 0.114 * blue) / 0.587;
        *pixel = Rgb([red, green, blue].map(|value| value.round().clamp(0.0, 255.0) as u8));
    }
    out
}

/// Độ sáng từ đây trở lên, trong khung chữ của một bong bóng, là giấy của bong bóng.
const PAPER_LUMA: f32 = 200.0;

/// Ảnh model vẽ ở cỡ của `original`, với chữ lấy lại từ `original`:
///
/// - `balloons` — khung `[x, y, rộng, cao]` của chữ trong bong bóng. Cả khung được
///   vẽ lại: mực của trang gốc trên màu giấy model đã tô cho bong bóng đó (model
///   ít khi để giấy trắng tinh; dán thẳng khung trắng của trang gốc vào thì lộ một
///   ô chữ nhật sáng hơn). Lấy cả khung nên nét chữ model vẽ lệch cũng mất theo.
/// - `text` — mặt nạ (trắng = chữ) của chữ nằm ngay trên tranh: các pixel đó là của
///   trang gốc, mép làm mềm một pixel để không lộ đường cắt.
/// - `free` — khung (đã nới) của từng khối chữ nằm trên tranh. Model hay vẽ lại
///   dòng chữ lệch hẳn vài pixel, nên ngoài mặt nạ vẫn còn một dòng chữ mờ của nó
///   ("Hiroshima." hiện hai lần); `erase_ghosts` xoá các nét đó trong khung.
pub fn restore(
    original: &RgbImage,
    generated: &RgbImage,
    text: &GrayImage,
    balloons: &[[u32; 4]],
    free: &[[u32; 4]],
) -> RgbImage {
    let (width, height) = original.dimensions();
    let mut out = if generated.dimensions() == (width, height) {
        generated.clone()
    } else {
        imageops::resize(generated, width, height, imageops::FilterType::CatmullRom)
    };
    let ink = luma(original);
    for &[x0, y0, w, h] in balloons {
        let (x1, y1) = ((x0 + w).min(width), (y0 + h).min(height));
        let (mut sum, mut count) = ([0f32; 3], 0f32);
        for y in y0..y1 {
            for x in x0..x1 {
                let [r, g, b] = out.get_pixel(x, y).0.map(f32::from);
                if 0.299 * r + 0.587 * g + 0.114 * b >= PAPER_LUMA {
                    sum = [sum[0] + r, sum[1] + g, sum[2] + b];
                    count += 1.0;
                }
            }
        }
        // Model tô kín cả khung (không còn giấy): coi giấy là trắng.
        let paper = if count > 0.0 { sum.map(|value| value / count) } else { [255.0; 3] };
        for y in y0..y1 {
            for x in x0..x1 {
                let shade = f32::from(ink.get_pixel(x, y).0[0]) / 255.0;
                out.put_pixel(x, y, Rgb(paper.map(|value| (value * shade).round() as u8)));
            }
        }
    }
    for &frame in free {
        erase_ghosts(&mut out, &ink, text, frame);
    }
    let soft = imageops::blur(text, 1.0);
    for (x, y, pixel) in out.enumerate_pixels_mut() {
        let keep = f32::from(soft.get_pixel(x, y).0[0]) / 255.0;
        if keep <= 0.0 {
            continue;
        }
        let page = original.get_pixel(x, y).0;
        for channel in 0..3 {
            let mixed = f32::from(page[channel]) * keep + f32::from(pixel.0[channel]) * (1.0 - keep);
            pixel.0[channel] = mixed.round() as u8;
        }
    }
    out
}

/// Trang gốc sáng từ đây trở lên mà model vẽ tối đi quá nửa: nét model tự thêm.
const GHOST_PAGE_LUMA: f32 = 170.0;
const GHOST_DARKER: f32 = 0.45;
/// Nét chữ thì mảnh. Quá phần này của khung là model tô cả một mảng tối (bóng đổ,
/// tóc), không phải chữ: để nguyên.
const GHOST_MAX_SHARE: f32 = 0.3;

/// Xoá khỏi `out`, trong `frame`, các nét model tự vẽ ở chỗ trang gốc (`ink`: độ
/// sáng) để trống và ngoài mặt nạ chữ `text`. Chỗ xoá lấy màu các pixel lành kề
/// nó, bóc dần từ mép vào — nét chữ mảnh nên vài vòng là kín.
fn erase_ghosts(out: &mut RgbImage, ink: &GrayImage, text: &GrayImage, [x0, y0, w, h]: [u32; 4]) {
    let (x1, y1) = ((x0 + w).min(out.width()), (y0 + h).min(out.height()));
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let at = |x: usize, y: usize| y * w + x;
    // 0 = lành, 1 = cần tô lại, 2 = chữ thật (trang gốc sẽ đè lên; không lấy làm màu nền).
    let mut state = vec![0u8; w * h];
    let mut dark = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let (px, py) = (x0 + x as u32, y0 + y as u32);
            if text.get_pixel(px, py).0[0] > 0 {
                state[at(x, y)] = 2;
                continue;
            }
            let page = f32::from(ink.get_pixel(px, py).0[0]);
            let [r, g, b] = out.get_pixel(px, py).0.map(f32::from);
            let drawn = 0.299 * r + 0.587 * g + 0.114 * b;
            dark[at(x, y)] = page >= GHOST_PAGE_LUMA && drawn <= page * GHOST_DARKER;
        }
    }
    let open = state.iter().filter(|&&value| value == 0).count();
    let ghosts = dark.iter().filter(|&&value| value).count();
    if ghosts == 0 || ghosts as f32 > open as f32 * GHOST_MAX_SHARE {
        return;
    }
    // Nới một pixel: mép nét là pixel pha giữa mực và nền.
    for y in 0..h {
        for x in 0..w {
            if state[at(x, y)] != 0 {
                continue;
            }
            let near = (y.saturating_sub(1)..=(y + 1).min(h - 1))
                .any(|ny| (x.saturating_sub(1)..=(x + 1).min(w - 1)).any(|nx| dark[at(nx, ny)]));
            if near {
                state[at(x, y)] = 1;
            }
        }
    }
    loop {
        let mut filled = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if state[at(x, y)] != 1 {
                    continue;
                }
                let (mut sum, mut count) = ([0f32; 3], 0f32);
                for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        if state[at(nx, ny)] == 0 {
                            let color = out.get_pixel(x0 + nx as u32, y0 + ny as u32).0;
                            sum = [0, 1, 2].map(|c| sum[c] + f32::from(color[c]));
                            count += 1.0;
                        }
                    }
                }
                if count > 0.0 {
                    filled.push((x, y, sum.map(|value| (value / count).round() as u8)));
                }
            }
        }
        // Không còn pixel nào có hàng xóm lành (khung toàn nét): thôi.
        if filled.is_empty() {
            break;
        }
        for (x, y, color) in filled {
            out.put_pixel(x0 + x as u32, y0 + y as u32, Rgb(color));
            state[at(x, y)] = 0;
        }
    }
}

fn luma(image: &RgbImage) -> GrayImage {
    GrayImage::from_fn(image.width(), image.height(), |x, y| {
        let [r, g, b] = image.get_pixel(x, y).0.map(f32::from);
        image::Luma([(0.299 * r + 0.587 * g + 0.114 * b).round() as u8])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Trang trắng 64×64 có một nét đen dọc rộng 2 pixel.
    fn page_with_a_line() -> RgbImage {
        RgbImage::from_fn(64, 64, |x, _| {
            if (31..33).contains(&x) { Rgb([0, 0, 0]) } else { Rgb([255, 255, 255]) }
        })
    }

    #[test]
    fn an_unchanged_page_comes_back_as_it_was() {
        let page = page_with_a_line();
        let merged = merge(&page, &page);
        for (a, b) in page.pixels().zip(merged.pixels()) {
            for channel in 0..3 {
                assert!((i16::from(a.0[channel]) - i16::from(b.0[channel])).abs() <= 2);
            }
        }
    }

    #[test]
    fn the_color_comes_from_the_model_and_the_line_from_the_page() {
        let page = page_with_a_line();
        // Model tô cả trang một màu da, ở nửa cỡ, và làm mất nét.
        let generated = RgbImage::from_pixel(32, 32, Rgb([240, 200, 170]));
        let merged = merge(&page, &generated);
        assert_eq!(merged.dimensions(), (64, 64));
        // Xa nét: đúng màu của model.
        let far = merged.get_pixel(5, 30).0;
        for (channel, wanted) in [240i16, 200, 170].into_iter().enumerate() {
            assert!((i16::from(far[channel]) - wanted).abs() <= 3, "{far:?}");
        }
        // Trên nét: vẫn tối như mực.
        let line = merged.get_pixel(31, 30).0;
        assert!(line.iter().all(|&value| value < 90), "{line:?}");
    }

    #[test]
    fn restored_text_is_the_page_and_everything_else_is_the_model() {
        let page = page_with_a_line();
        // Model tô cả trang một màu, ở nửa cỡ, và làm mất nét.
        let generated = RgbImage::from_pixel(32, 32, Rgb([240, 200, 170]));
        // Vùng chữ: một ô quanh nét, giữa trang.
        let text = GrayImage::from_fn(64, 64, |x, y| {
            image::Luma([if (24..40).contains(&x) && (24..40).contains(&y) { 255 } else { 0 }])
        });
        let restored = restore(&page, &generated, &text, &[], &[]);
        assert_eq!(restored.dimensions(), (64, 64));
        // Trong vùng chữ: đúng trang gốc — nét đen, giấy trắng.
        assert_eq!(restored.get_pixel(31, 32).0, [0, 0, 0]);
        assert_eq!(restored.get_pixel(28, 32).0, [255, 255, 255]);
        // Ngoài vùng chữ: màu của model, kể cả trên nét (model đã xoá nó).
        assert_eq!(restored.get_pixel(5, 5).0, [240, 200, 170]);
        assert_eq!(restored.get_pixel(31, 5).0, [240, 200, 170]);
    }

    #[test]
    fn balloon_text_is_the_ink_of_the_page_on_the_paper_of_the_model() {
        let page = page_with_a_line();
        // Model tô giấy bong bóng hơi ngà, và vẽ nét chữ lệch sang phải 6 pixel.
        let generated = RgbImage::from_fn(64, 64, |x, _| {
            if (37..39).contains(&x) { Rgb([20, 20, 20]) } else { Rgb([250, 244, 230]) }
        });
        let restored = restore(&page, &generated, &GrayImage::new(64, 64), &[[20, 20, 30, 20]], &[]);
        // Trong khung: nét của trang gốc, đúng chỗ; nét lệch của model không còn.
        assert_eq!(restored.get_pixel(31, 30).0, [0, 0, 0]);
        assert_eq!(restored.get_pixel(37, 30).0, [250, 244, 230]);
        // Giấy trong khung cùng màu với giấy model tô bên ngoài: không lộ ô chữ nhật.
        assert_eq!(restored.get_pixel(22, 30).0, restored.get_pixel(5, 30).0);
        // Ngoài khung không đổi.
        assert_eq!(restored.get_pixel(37, 5).0, [20, 20, 20]);
    }

    #[test]
    fn a_line_the_model_redrew_beside_free_text_is_erased() {
        let page = page_with_a_line();
        // Model tô nền xanh, và vẽ lại nét chữ lệch sang phải 6 pixel.
        let generated = RgbImage::from_fn(64, 64, |x, _| {
            if (37..39).contains(&x) { Rgb([10, 10, 10]) } else { Rgb([120, 180, 240]) }
        });
        let text = GrayImage::from_fn(64, 64, |x, _| image::Luma([if (30..34).contains(&x) { 255 } else { 0 }]));
        let restored = restore(&page, &generated, &text, &[], &[[20, 10, 30, 40]]);
        // Trong khung: nét của model mất, nền là màu model tô; nét của trang còn.
        assert_eq!(restored.get_pixel(37, 30).0, [120, 180, 240]);
        assert_eq!(restored.get_pixel(38, 30).0, [120, 180, 240]);
        // (mép mặt nạ được làm mềm, nên nét không đen tuyệt đối)
        assert!(restored.get_pixel(31, 30).0.iter().all(|&value| value < 20));
        // Ngoài khung không đụng tới.
        assert_eq!(restored.get_pixel(37, 5).0, [10, 10, 10]);
    }

    #[test]
    fn a_dark_area_the_model_painted_is_not_taken_for_text() {
        let page = RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]));
        // Nửa phải của khung model tô tối (tóc, bóng đổ): không phải nét chữ.
        let generated = RgbImage::from_fn(64, 64, |x, _| {
            if x >= 32 { Rgb([40, 30, 60]) } else { Rgb([240, 220, 200]) }
        });
        let restored = restore(&page, &generated, &GrayImage::new(64, 64), &[], &[[16, 16, 32, 32]]);
        assert_eq!(restored, generated);
    }

    #[test]
    fn shading_the_model_adds_is_kept() {
        let page = RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]));
        // Nửa trái model tô tối hơn (bóng đổ).
        let generated = RgbImage::from_fn(64, 64, |x, _| {
            if x < 32 { Rgb([120, 90, 80]) } else { Rgb([240, 200, 170]) }
        });
        let merged = merge(&page, &generated);
        assert!(merged.get_pixel(8, 32).0[0] < 130);
        assert!(merged.get_pixel(56, 32).0[0] > 230);
    }
}
