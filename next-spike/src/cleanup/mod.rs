//! Xoá chữ theo cách của app Koharu (bước `inpaint` trong koharu-pipeline).
//!
//! Khác với "đưa cả trang cho LaMa": phần lớn chữ nằm trên giấy trơn của bong
//! bóng, và giấy trơn thì không cần model.
//!
//! 1. Mỗi khối chữ có mặt nạ riêng (nét chữ, nới vài pixel, với thêm một cỡ chữ
//!    dọc theo dòng) — `grown`.
//! 2. Các tầng tô không dùng model (`flat.rs`): quanh khối là một màu → tô màu
//!    đó; là một dải chuyển màu mượt → Telea (`telea.rs`). Chỉ đọc giấy BÊN
//!    TRONG bong bóng / khung của khối đó.
//! 3. Phần còn lại (chữ đè lên nét vẽ, tram, viền bong bóng) mới tới LaMa, theo
//!    từng cửa sổ quanh khối chữ ở đúng tỉ lệ của trang (`windows.rs`), và kết
//!    quả chỉ được dán vào DƯỚI mặt nạ — pixel ngoài mặt nạ của trang không bao
//!    giờ đổi.
//!
//! Model sinh ảnh (FLUX / Qwen / Ideogram) vẽ lại CẢ cửa sổ, hơi lệch và lệch
//! tông so với trang: bản vẽ được dời về đúng chỗ (`align.rs`) và chỉnh lại
//! tông (`tone.rs`) trước khi dán. LaMa giữ nguyên phần ngoài mặt nạ nên không
//! cần hai bước đó.
//!
//! `flat.rs`, `telea.rs`, `windows.rs`, `align.rs`, `tone.rs` chép nguyên từ
//! koharu; `held` và `grown` ở file này cũng vậy (ghi nguồn ở từng hàm). Phần điều phối (`clean`) viết lại
//! theo `read.rs::tiers` + `redraw.rs::windows` vì bản gốc gắn với project /
//! session của app.

mod align;
mod flat;
mod telea;
mod tone;
// `around` chỉ dùng cho model sinh ảnh (FLUX / Qwen), ở đây không có.
#[allow(dead_code)]
mod windows;

use anyhow::Result;
use image::{GrayImage, Luma, RgbImage, imageops};
use imageproc::{distance_transform::Norm, morphology::dilate};
use koharu_ml::koharu_layout_highres::Mask;
use kurbo::{BezPath, ParamCurve as _};
use serde::Serialize;

use flat::{Fill, Place, Verdict};
use windows::{Region, Window};

/// Hình chữ nhật theo pixel của trang (thay cho `koharu_scene::Rect`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    /// Các pixel mà box `[x0, y0, x1, y1]` chạm tới trên trang; `None` nếu
    /// không chạm pixel nào. (Như `koharu_scene::Rect::covering`.)
    pub fn covering(bbox: [f32; 4], width: u32, height: u32) -> Option<Self> {
        let x0 = bbox[0].floor().max(0.0) as u32;
        let y0 = bbox[1].floor().max(0.0) as u32;
        let x1 = (bbox[2].ceil().max(0.0) as u32).min(width);
        let y1 = (bbox[3].ceil().max(0.0) as u32).min(height);
        (x1 > x0 && y1 > y0).then(|| Self {
            x: x0 as i32,
            y: y0 as i32,
            width: x1 - x0,
            height: y1 - y0,
        })
    }
}

/// Một khối chữ cần xoá.
pub struct Block {
    /// Vùng mà `mask` phủ trên trang.
    pub rect: Rect,
    /// Trắng = xoá; cùng kích thước với `rect`.
    pub mask: GrayImage,
    /// Viền bong bóng chứa khối chữ (toạ độ trang), nếu có.
    pub balloon: Option<BezPath>,
    /// Khung truyện chứa khối chữ, nếu có.
    pub panel: Option<Rect>,
}

/// Mỗi tầng đã xử lý bao nhiêu khối.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Stats {
    /// Tô một màu giấy.
    pub color: u32,
    /// Tô theo dải chuyển màu (Telea).
    pub smooth: u32,
    /// Phải nhờ model vẽ lại (cả khối, hoặc phần giấy không với tới).
    pub model: u32,
    /// Số lần chạy model.
    pub windows: u32,
}

/// Xoá `blocks` trên `image`, tại chỗ.
///
/// `left` là chữ có trên trang nhưng lần này KHÔNG xoá (người dùng chỉ chọn vài
/// box): các tầng tô không đọc màu từ đó, và model được che nó đi như chữ của
/// chính mình để khỏi chép nét chữ sang chỗ khác — nhưng nó không bị đổi.
///
/// `redraw(ảnh cắt, mặt nạ)` là model; chỉ được gọi khi còn khối mà các tầng tô
/// không xử lý được. `side` là cạnh dài nhất model vẽ lại trong một lượt.
///
/// `flat = false` bỏ qua các tầng tô: khối nào cũng tới model. Koharu luôn tô
/// trước; lựa chọn này chỉ để so, vì tầng tô có hai điểm yếu đã thấy trên trang
/// thật — chữ có viền trắng trên nền chuyển màu để lại mảng trắng, và lưới mảnh
/// trên nền gần đen bị coi là một màu.
pub fn clean(
    image: &mut RgbImage,
    blocks: &[Block],
    left: GrayImage,
    side: u32,
    flat: bool,
    mut redraw: impl FnMut(&RgbImage, &GrayImage) -> Result<RgbImage>,
) -> Result<Stats> {
    let (width, height) = image.dimensions();
    let mut stats = Stats::default();

    // Mọi chữ trên trang: không tầng nào được đọc màu từ đây.
    let mut covered = left.clone();
    for block in blocks {
        stamp(&mut covered, block.rect, &block.mask);
    }
    // Mặt nạ đưa cho model, và các vùng của nó.
    let mut mask = left;
    let mut regions = Vec::new();
    {
        let mut page = flat::Page::new(image, &covered);
        for block in blocks {
            let place = Place {
                balloon: block.balloon.clone(),
                panel: block.panel,
            };
            let verdict = match flat {
                true => page.fill(block.rect, &block.mask, &place),
                false => Verdict::Model(block.mask.clone()),
            };
            match verdict {
                Verdict::Filled(Fill::Color) => stats.color += 1,
                Verdict::Filled(Fill::Smooth) => stats.smooth += 1,
                Verdict::Model(redrawn) => {
                    stamp(&mut mask, block.rect, &redrawn);
                    regions.push(Region {
                        rect: block.rect,
                        panel: block.panel,
                    });
                    stats.model += 1;
                }
            }
        }
    }

    for window in windows::plan(&regions, width, height, side) {
        let Rect {
            x,
            y,
            width: across,
            height: down,
        } = window.rect;
        let (x, y) = (x as u32, y as u32);
        let cut = imageops::crop_imm(&mask, x, y, across, down).to_image();
        let own = own(&regions, &window, &cut);
        if own.pixels().all(|pixel| pixel.0[0] == 0) {
            continue;
        }
        let crop = imageops::crop_imm(&*image, x, y, across, down).to_image();
        let drawn = redraw(&crop, &cut)?;
        // Bản vẽ của model nào cũng được đặt lại vào cửa sổ theo một cách: về
        // đúng kích thước (model sinh ảnh vẽ trên lưới riêng), rồi dời vào đúng
        // nét vẽ và đúng tông của cửa sổ — cả hai đo ở NGOÀI mặt nạ, nơi lẽ ra
        // model phải giữ nguyên. Bản vẽ đã giữ nguyên (LaMa) thì không cần.
        let drawn = if drawn.dimensions() == (across, down) {
            drawn
        } else {
            imageops::resize(&drawn, across, down, imageops::FilterType::Lanczos3)
        };
        let kept = drawn.enumerate_pixels().all(|(cx, cy, pixel)| {
            cut.get_pixel(cx, cy).0[0] != 0 || crop.get_pixel(cx, cy) == pixel
        });
        let drawn = if kept {
            drawn
        } else {
            tone::matched(&crop, &align::aligned(&crop, &drawn, &cut), &cut)
        };
        for (cx, cy, pixel) in own.enumerate_pixels() {
            if pixel.0[0] != 0 {
                image.put_pixel(x + cx, y + cy, *drawn.get_pixel(cx, cy));
            }
        }
        stats.windows += 1;
    }
    Ok(stats)
}

/// Phần của `cut` (mặt nạ trang trong cửa sổ) nằm trong các khối mà cửa sổ này
/// giữ: mỗi khối chỉ được vẽ lại ở đúng một cửa sổ.
fn own(regions: &[Region], window: &Window, cut: &GrayImage) -> GrayImage {
    let (x, y) = (window.rect.x as u32, window.rect.y as u32);
    GrayImage::from_fn(cut.width(), cut.height(), |cx, cy| {
        let held = window
            .regions
            .iter()
            .any(|&region| inside(regions[region].rect, x + cx, y + cy));
        if held { *cut.get_pixel(cx, cy) } else { Luma([0]) }
    })
}

/// Đặt `mask` (phủ `rect`) lên `target`.
pub fn stamp(target: &mut GrayImage, rect: Rect, mask: &GrayImage) {
    for (x, y) in masked(rect, mask) {
        target.put_pixel(x, y, Luma([255]));
    }
}

/// Các pixel của trang mà `mask` (phủ `rect`) bật.
fn masked(rect: Rect, mask: &GrayImage) -> impl Iterator<Item = (u32, u32)> + '_ {
    let (x0, y0) = (rect.x as u32, rect.y as u32);
    mask.enumerate_pixels()
        .filter(|(_, _, pixel)| pixel.0[0] != 0)
        .map(move |(x, y, _)| (x0 + x, y0 + y))
}

/// Pixel `x`, `y` của trang có nằm trong `rect` không.
fn inside(rect: Rect, x: u32, y: u32) -> bool {
    let (x, y) = (i64::from(x), i64::from(y));
    (i64::from(rect.x)..i64::from(rect.x) + i64::from(rect.width)).contains(&x)
        && (i64::from(rect.y)..i64::from(rect.y) + i64::from(rect.height)).contains(&y)
}

/// Các pixel của `rect` có tâm nằm trong `outline`, từng hàng một.
/// (Chép từ koharu-pipeline `stages/mod.rs::held`.)
fn held(outline: &BezPath, rect: Rect) -> GrayImage {
    let mut lines = BezPath::new();
    kurbo::flatten(outline, 0.1, |element| lines.push(element));
    // Viền cắt qua giữa mỗi hàng ở đâu, và theo chiều nào.
    let mut crossings = vec![Vec::new(); rect.height as usize];
    let row = |y: f64| (y - f64::from(rect.y) - 0.5).ceil().max(0.0) as usize;
    for line in lines.segments() {
        let (start, end) = (line.start(), line.end());
        let (top, bottom, way) = match start.y < end.y {
            true => (start, end, 1),
            false => (end, start, -1),
        };
        for at in row(top.y)..row(bottom.y).min(crossings.len()) {
            let y = f64::from(rect.y) + at as f64 + 0.5;
            let x = top.x + (bottom.x - top.x) * (y - top.y) / (bottom.y - top.y);
            crossings[at].push((x - f64::from(rect.x), way));
        }
    }
    let mut pixels = GrayImage::new(rect.width, rect.height);
    for (y, crossings) in crossings.iter_mut().enumerate() {
        crossings.sort_by(|(left, _), (right, _)| left.total_cmp(right));
        let mut winding = 0;
        for pair in crossings.windows(2) {
            winding += pair[0].1;
            if winding != 0 {
                let column = |x: f64| ((x - 0.5).ceil().max(0.0) as u32).min(rect.width);
                for x in column(pair[0].0)..column(pair[1].0) {
                    pixels.put_pixel(x, y as u32, Luma([255]));
                }
            }
        }
    }
    pixels
}

/// Mặt nạ xoá của một khối chữ: nét chữ nằm trong `bbox`, hoặc cách nó không
/// quá `reach` (ngang, dọc) mà không rơi vào box nào trong `others`, nới thêm
/// `grow` pixel; kèm vùng nó phủ trên trang. `None` nếu rỗng.
///
/// Mặt nạ của model có thể tràn sang khối bên cạnh (bản dịch của khối đó sẽ bị
/// xoá đè), còn box thì có khi dừng trước cuối dòng (dấu "…" bị bỏ lại): nên
/// mặt nạ được với thêm một cỡ chữ dọc theo dòng, không với sang ngang, không
/// vào box khác. (Chép từ koharu-pipeline `stages/detect/layers.rs::grown`.)
pub fn grown(
    mask: &Mask,
    bbox: [f32; 4],
    reach: [f32; 2],
    grow: u32,
    others: &[[f32; 4]],
    width: u32,
    height: u32,
) -> Option<(Rect, GrayImage)> {
    if mask.width == 0 || mask.height == 0 {
        return None;
    }
    let within = |[left, top, right, bottom]: [f32; 4], [across, down]: [f32; 2], (x, y)| {
        (left - across..=right + across).contains(&x) && (top - down..=bottom + down).contains(&y)
    };
    let inside = |x: u32, y: u32| {
        let at = ((mask.x + x) as f32 + 0.5, (mask.y + y) as f32 + 0.5);
        within(bbox, [0.0; 2], at)
            || (within(bbox, reach, at) && !others.iter().any(|other| within(*other, [0.0; 2], at)))
    };
    let mut canvas = GrayImage::new(mask.width + 2 * grow, mask.height + 2 * grow);
    for (at, &value) in mask.pixels.iter().enumerate() {
        let (x, y) = (at as u32 % mask.width, at as u32 / mask.width);
        if value != 0 && inside(x, y) {
            canvas.put_pixel(x + grow, y + grow, Luma([255]));
        }
    }
    let canvas = match grow {
        0 => canvas,
        _ => dilate(&canvas, Norm::LInf, grow.min(255) as u8),
    };
    // Góc của canvas trên trang, và phần của nó nằm trong trang.
    let (left, top) = (
        i64::from(mask.x) - i64::from(grow),
        i64::from(mask.y) - i64::from(grow),
    );
    let (x0, y0) = (left.max(0), top.max(0));
    let x1 = (left + i64::from(canvas.width())).min(i64::from(width));
    let y1 = (top + i64::from(canvas.height())).min(i64::from(height));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let rect = Rect {
        x: x0 as i32,
        y: y0 as i32,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    };
    let cut = imageops::crop_imm(
        &canvas,
        (x0 - left) as u32,
        (y0 - top) as u32,
        rect.width,
        rect.height,
    )
    .to_image();
    tight(rect, &cut)
}

/// `mask` (phủ `rect`) thu về vừa khít phần được bật; `None` nếu không pixel
/// nào bật.
pub fn tight(rect: Rect, mask: &GrayImage) -> Option<(Rect, GrayImage)> {
    let mut edges: Option<[u32; 4]> = None;
    for (x, y, pixel) in mask.enumerate_pixels() {
        if pixel.0[0] != 0 {
            let [left, top, right, bottom] = edges.unwrap_or([x, y, x, y]);
            edges = Some([left.min(x), top.min(y), right.max(x), bottom.max(y)]);
        }
    }
    let [left, top, right, bottom] = edges?;
    let own = Rect {
        x: rect.x + left as i32,
        y: rect.y + top as i32,
        width: right - left + 1,
        height: bottom - top + 1,
    };
    Some((
        own,
        imageops::crop_imm(mask, left, top, own.width, own.height).to_image(),
    ))
}

#[cfg(test)]
mod tests {
    use image::Rgb;
    use kurbo::Shape as _;

    use super::*;

    fn filled(x: u32, y: u32, width: u32, height: u32) -> Mask {
        Mask {
            x,
            y,
            width,
            height,
            pixels: vec![255; (width * height) as usize],
        }
    }

    /// Model giả kiểu LaMa: tô xanh lá dưới mặt nạ nó được đưa, giữ nguyên phần
    /// còn lại — để thấy bản vẽ được dán vào đâu.
    fn green(crop: &RgbImage, cut: &GrayImage) -> Result<RgbImage> {
        Ok(RgbImage::from_fn(crop.width(), crop.height(), |x, y| {
            match cut.get_pixel(x, y).0[0] {
                0 => *crop.get_pixel(x, y),
                _ => Rgb([0, 255, 0]),
            }
        }))
    }

    fn block(x: i32, y: i32, width: u32, height: u32) -> Block {
        Block {
            rect: Rect { x, y, width, height },
            mask: GrayImage::from_pixel(width, height, Luma([255])),
            balloon: None,
            panel: None,
        }
    }

    #[test]
    fn a_mask_is_grown_and_reaches_along_its_lines_but_not_into_a_neighbour() {
        let (rect, mask) = grown(&filled(50, 50, 1, 1), [0.0, 0.0, 100.0, 100.0], [0.0; 2], 3, &[], 100, 100)
            .expect("một mặt nạ");
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (47, 47, 7, 7));
        assert!(mask.pixels().all(|pixel| pixel.0[0] == 255));

        // Ba điểm trên một hàng: trong box (0..10), 4 px sau mép phải, 15 px sau.
        let spilled = Mask {
            x: 5,
            y: 5,
            width: 21,
            height: 1,
            pixels: (0..21).map(|at| if matches!(at, 0 | 9 | 20) { 255 } else { 0 }).collect(),
        };
        let columns = |reach: [f32; 2], others: &[[f32; 4]]| -> Vec<i32> {
            let (rect, mask) =
                grown(&spilled, [0.0, 0.0, 10.0, 10.0], reach, 0, others, 100, 100).expect("một mặt nạ");
            (0..rect.width)
                .filter(|&x| mask.get_pixel(x, 0).0[0] != 0)
                .map(|x| rect.x + x as i32)
                .collect()
        };
        assert_eq!(columns([0.0; 2], &[]), vec![5], "không với: chỉ phần trong box");
        assert_eq!(columns([6.0, 0.0], &[]), vec![5, 14], "với một cỡ chữ dọc theo dòng");
        assert_eq!(columns([6.0, 0.0], &[[12.0, 0.0, 30.0, 10.0]]), vec![5], "không vào box khác");
        assert_eq!(columns([0.0, 6.0], &[]), vec![5], "chữ dọc thì không với sang ngang");
    }

    #[test]
    fn plain_paper_is_filled_without_the_model() {
        let mut image = RgbImage::from_pixel(60, 50, Rgb([240, 238, 230]));
        for x in 22..28 {
            image.put_pixel(x, 23, Rgb([0, 0, 0]));
        }
        let stats = clean(&mut image, &[block(20, 20, 10, 6)], GrayImage::new(60, 50), 800, true, |_, _| {
            panic!("giấy trơn không cần model")
        })
        .expect("xoá được");
        assert_eq!(stats, Stats { color: 1, ..Stats::default() });
        assert_eq!(image.get_pixel(24, 23).0, [240, 238, 230]);
    }

    #[test]
    fn the_models_drawing_lands_only_under_its_own_mask() {
        // Bàn cờ: không phải một màu, cũng không phải dải chuyển màu.
        let art = |x: u32, y: u32| Rgb([if (x / 2 + y / 2) % 2 == 0 { 20 } else { 230 }; 3]);
        let mut image = RgbImage::from_fn(80, 60, art);
        // Một khối khác trên trang, lần này không xoá.
        let mut left = GrayImage::new(80, 60);
        stamp(&mut left, Rect { x: 34, y: 20, width: 6, height: 6 }, &GrayImage::from_pixel(6, 6, Luma([255])));
        let mut shown = None;
        let stats = clean(&mut image, &[block(20, 20, 10, 6)], left, 800, true, |crop, cut| {
            shown = Some(cut.clone());
            green(crop, cut)
        })
        .expect("xoá được");
        assert_eq!(stats, Stats { model: 1, windows: 1, ..Stats::default() });
        for (x, y, pixel) in image.enumerate_pixels() {
            let own = (20..30).contains(&x) && (20..26).contains(&y);
            assert_eq!(*pixel, if own { Rgb([0, 255, 0]) } else { art(x, y) }, "pixel {x},{y}");
        }
        // Cửa sổ là cả trang (nhỏ hơn phần ngữ cảnh), nên mặt nạ model thấy
        // gồm cả khối không xoá.
        let shown = shown.expect("model đã được gọi");
        assert_eq!(shown.get_pixel(36, 22).0[0], 255, "chữ không xoá cũng bị che với model");
        assert_eq!(shown.get_pixel(50, 40).0[0], 0);
    }

    #[test]
    fn a_balloon_keeps_the_art_outside_it_out_of_the_reading() {
        // Bong bóng trắng 40 × 30 (x 10..50) trên nền tram; chữ ở x 40..49, sát mép
        // phải bong bóng, nên vòng 4 px quanh chữ chạm cả nền ngoài bong bóng.
        let balloon = kurbo::Rect::new(10.0, 10.0, 50.0, 40.0);
        let paper = |x: u32, y: u32| {
            let inside = (10..50).contains(&x) && (10..40).contains(&y);
            Rgb([if inside { 255 } else if (x + y) % 2 == 0 { 0 } else { 200 }; 3])
        };
        let run = |outline: Option<BezPath>| {
            let mut image = RgbImage::from_fn(70, 50, paper);
            let mut called = false;
            let block = Block { balloon: outline, ..block(40, 20, 9, 6) };
            let stats = clean(&mut image, &[block], GrayImage::new(70, 50), 800, true, |crop, cut| {
                called = true;
                green(crop, cut)
            })
            .expect("xoá được");
            (stats, called, image)
        };
        let (stats, called, image) = run(Some(balloon.to_path(0.1)));
        assert_eq!((stats.color, called), (1, false), "biết bong bóng: tô màu giấy");
        assert_eq!(image.get_pixel(44, 22).0, [255; 3]);

        let (stats, called, _) = run(None);
        assert_eq!((stats.model, called), (1, true), "không biết bong bóng: phải nhờ model");
    }

    #[test]
    fn without_the_fill_tiers_even_plain_paper_goes_to_the_model() {
        let mut image = RgbImage::from_pixel(60, 50, Rgb([240, 238, 230]));
        let stats = clean(&mut image, &[block(20, 20, 10, 6)], GrayImage::new(60, 50), 800, false, green)
            .expect("xoá được");
        assert_eq!(stats, Stats { model: 1, windows: 1, ..Stats::default() });
        assert_eq!(image.get_pixel(24, 23).0, [0, 255, 0]);
        assert_eq!(image.get_pixel(40, 40).0, [240, 238, 230]);
    }

    #[test]
    fn tight_cuts_a_mask_to_what_is_set() {
        let mut mask = GrayImage::new(10, 10);
        mask.put_pixel(3, 4, Luma([255]));
        mask.put_pixel(6, 5, Luma([255]));
        let (rect, cut) = tight(Rect { x: 100, y: 200, width: 10, height: 10 }, &mask).expect("có pixel");
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (103, 204, 4, 2));
        assert_eq!(cut.dimensions(), (4, 2));
        assert!(tight(rect, &GrayImage::new(4, 2)).is_none());
    }
}
