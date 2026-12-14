//! Chỗ đặt bản dịch của một khối chữ nằm trong bong bóng.
//!
//! Koharu không đặt bản dịch vào khung của chữ gốc: nó cho mỗi khối chữ một
//! "room" — phần bong bóng dành cho khối đó (cả bong bóng khi chỉ có một khối,
//! một phần khi bong bóng chứa nhiều khối hoặc là hai bong bóng dính nhau) — rồi
//! dàn chữ theo hình dạng của room. MC-Trans chỉ dàn chữ trong một hình chữ nhật
//! (hoặc elip nội tiếp nó), nên ở đây room được rút về hai hình chữ nhật:
//!
//! - `inner`: hình chữ nhật đứng lớn nhất nằm trọn trong room, đã lùi vào một
//!   lề — chữ dàn trong đó không chạm viền bong bóng, và đuôi bong bóng không
//!   kéo lệch tâm (đuôi hẹp, không chứa nổi hình chữ nhật lớn nào).
//! - `bounds`: khung bao của room — giới hạn ngoài cho bên nhận khi nó muốn nới
//!   `inner` ra (ô hình elip cần khung ngoại tiếp `inner`).

use kurbo::{BezPath, Point, Rect, Shape as _};

/// Số ô lưới trên cạnh dài của room. Sai số nửa ô (dưới 0,5% cạnh dài) nhỏ hơn
/// nhiều so với lề.
const CELLS: usize = 128;

/// Lề của `inner` so với hình chữ nhật nội tiếp lớn nhất, theo cạnh ngắn của
/// nó, mỗi phía. Trên ảnh chụp app Koharu khối chữ chiếm khoảng 0,85 hình chữ
/// nhật nội tiếp của bong bóng.
const MARGIN: f64 = 0.06;

/// Hai hình chữ nhật của một room, pixel của trang.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    pub inner: Rect,
    pub bounds: Rect,
}

/// `inner` và `bounds` của `room`; `None` khi room rỗng hoặc quá nhỏ.
pub fn frame(room: &BezPath) -> Option<Frame> {
    let bounds = room.bounding_box();
    if !bounds.is_finite() || bounds.width() < 4.0 || bounds.height() < 4.0 {
        return None;
    }
    let cell = (bounds.width().max(bounds.height()) / CELLS as f64).max(1.0);
    let columns = (bounds.width() / cell).ceil() as usize;
    let rows = (bounds.height() / cell).ceil() as usize;
    if columns == 0 || rows == 0 {
        return None;
    }

    // Hình chữ nhật lớn nhất trong lưới nhị phân: với mỗi hàng, `heights` là số
    // ô liền nhau phía trên còn nằm trong room; hình chữ nhật lớn nhất dưới
    // biểu đồ cột đó tìm bằng ngăn xếp. O(hàng × cột).
    let mut heights = vec![0usize; columns];
    let mut best: Option<(usize, [usize; 4])> = None;
    let mut stack: Vec<usize> = Vec::with_capacity(columns + 1);
    for row in 0..rows {
        let y = bounds.y0 + (row as f64 + 0.5) * cell;
        for (column, height) in heights.iter_mut().enumerate() {
            let x = bounds.x0 + (column as f64 + 0.5) * cell;
            *height = if room.contains(Point::new(x, y)) {
                *height + 1
            } else {
                0
            };
        }
        stack.clear();
        for column in 0..=columns {
            let height = heights.get(column).copied().unwrap_or(0);
            while let Some(&top) = stack.last() {
                if heights[top] < height {
                    break;
                }
                stack.pop();
                let tall = heights[top];
                let left = stack.last().map_or(0, |&before| before + 1);
                let area = tall * (column - left);
                if area > best.map_or(0, |(area, _)| area) {
                    best = Some((area, [left, row + 1 - tall, column, row + 1]));
                }
            }
            stack.push(column);
        }
    }

    let (_, [left, top, right, bottom]) = best?;
    let largest = Rect::new(
        bounds.x0 + left as f64 * cell,
        bounds.y0 + top as f64 * cell,
        (bounds.x0 + right as f64 * cell).min(bounds.x1),
        (bounds.y0 + bottom as f64 * cell).min(bounds.y1),
    );
    let margin = largest.width().min(largest.height()) * MARGIN;
    let inner = largest.inset(-margin);
    (inner.width() >= 2.0 && inner.height() >= 2.0).then_some(Frame { inner, bounds })
}

#[cfg(test)]
mod tests {
    use kurbo::Ellipse;

    use super::*;

    fn close(actual: f64, expected: f64, within: f64) -> bool {
        (actual - expected).abs() <= within
    }

    #[test]
    fn an_oval_balloon_gives_the_rectangle_inscribed_in_it_less_the_margin() {
        // Elip 300 × 200: hình chữ nhật nội tiếp lớn nhất là 212 × 141, diện
        // tích 30 000. Quanh điểm đó diện tích gần như không đổi theo tỉ lệ
        // cạnh, nên lưới có thể chọn một hình hơi dẹt hơn: so diện tích.
        let balloon = Ellipse::new((400.0, 300.0), (150.0, 100.0), 0.0).to_path(0.1);
        let frame = frame(&balloon).expect("có khung");
        let margin = frame.inner.width().min(frame.inner.height()) * MARGIN / (1.0 - 2.0 * MARGIN);
        let largest = frame.inner.inset(margin);
        assert!(close(largest.area(), 30_000.0, 900.0), "{largest:?}");
        assert!(close(largest.width() / largest.height(), 1.5, 0.2), "{largest:?}");
        for corner in [
            (frame.inner.x0, frame.inner.y0),
            (frame.inner.x1, frame.inner.y0),
            (frame.inner.x0, frame.inner.y1),
            (frame.inner.x1, frame.inner.y1),
        ] {
            assert!(balloon.contains(Point::new(corner.0, corner.1)), "{:?}", frame.inner);
        }
        assert!(close(frame.inner.center().x, 400.0, 3.0));
        assert!(close(frame.inner.center().y, 300.0, 3.0));
        assert!(close(frame.bounds.width(), 300.0, 1.0));
        assert!(close(frame.bounds.height(), 200.0, 1.0));
    }

    #[test]
    fn a_caption_box_gives_itself_less_the_margin() {
        let caption = Rect::new(10.0, 20.0, 410.0, 120.0).to_path(0.1);
        let frame = frame(&caption).expect("có khung");
        let margin = 100.0 * MARGIN;
        assert!(close(frame.inner.x0, 10.0 + margin, 4.0), "{:?}", frame.inner);
        assert!(close(frame.inner.x1, 410.0 - margin, 4.0), "{:?}", frame.inner);
        assert!(close(frame.inner.y0, 20.0 + margin, 4.0), "{:?}", frame.inner);
        assert!(close(frame.inner.y1, 120.0 - margin, 4.0), "{:?}", frame.inner);
    }

    #[test]
    fn a_tail_does_not_pull_the_frame_off_the_balloons_body() {
        // Thân 200 × 200 và một cái đuôi hẹp 20 × 150 thò xuống dưới.
        let mut balloon = BezPath::new();
        balloon.move_to((100.0, 100.0));
        balloon.line_to((300.0, 100.0));
        balloon.line_to((300.0, 300.0));
        balloon.line_to((210.0, 300.0));
        balloon.line_to((210.0, 450.0));
        balloon.line_to((190.0, 450.0));
        balloon.line_to((190.0, 300.0));
        balloon.line_to((100.0, 300.0));
        balloon.close_path();
        let frame = frame(&balloon).expect("có khung");
        assert!(close(frame.inner.center().y, 200.0, 5.0), "{:?}", frame.inner);
        assert!(frame.inner.y1 < 300.0);
        assert!(close(frame.bounds.y1, 450.0, 1.0));
    }

    #[test]
    fn a_room_too_small_to_letter_in_has_no_frame() {
        let speck = Rect::new(0.0, 0.0, 3.0, 3.0).to_path(0.1);
        assert_eq!(frame(&speck), None);
    }
}
