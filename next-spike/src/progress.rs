//! Tiến trình tải, in ra log.
//!
//! Lần chạy đầu helper tải vài GB (CUDA, libtorch, llama.cpp…) rồi tới các model;
//! bản 0.2.0 không in gì trong lúc đó, cửa sổ đứng im ở một dòng và người dùng
//! không biết nó đang tải hay đã treo. Mọi lượt tải của koharu (thư viện native lẫn
//! model từ Hugging Face) đi qua `koharu_runtime::transfers()`; `watch` nghe ở đó.
//! Những lượt helper tự tải (file tô màu, libtorch bản CPU) bọc luồng đọc bằng
//! `Counted`.

use std::{
    collections::HashMap,
    io::Read,
    time::{Duration, Instant},
};

use futures::StreamExt;
use koharu_runtime::{State, Transfer};

/// Mỗi lượt tải in nhiều nhất một dòng trong khoảng này.
const EVERY: Duration = Duration::from_secs(3);

/// File nhỏ hơn cỡ này (config, tokenizer…) tải xong trong chớp mắt: không in gì.
const QUIET_BELOW: u64 = 8 * 1024 * 1024;

/// "312 / 1031 MB (30%)", hoặc "312 MB" khi chưa biết tổng.
pub fn amount(completed: u64, total: u64) -> String {
    let mb = |bytes: u64| bytes as f64 / 1_048_576.0;
    if total > 0 {
        let percent = completed.min(total) as u128 * 100 / total as u128;
        format!("{:.0} / {:.0} MB ({percent}%)", mb(completed), mb(total))
    } else {
        format!("{:.0} MB", mb(completed))
    }
}

/// Lần gần nhất một lượt tải được nhắc tới, và đã in dòng nào cho nó chưa.
struct Seen {
    at: Instant,
    shown: bool,
}

/// Quyết định khi nào một lượt tải đáng một dòng log.
#[derive(Default)]
pub struct Pace {
    seen: HashMap<u64, Seen>,
}

impl Pace {
    /// Dòng cần in cho trạng thái `transfer` nhận lúc `now`, nếu có.
    pub fn line(&mut self, transfer: &Transfer, now: Instant) -> Option<String> {
        match &transfer.state {
            State::Running => {
                let seen = self.seen.entry(transfer.id).or_insert(Seen { at: now, shown: false });
                let waited = now.duration_since(seen.at) >= EVERY;
                let print = if seen.shown {
                    waited
                } else if transfer.total == 0 {
                    // Chưa biết cỡ: đợi xem nó có kéo dài không.
                    waited
                } else {
                    transfer.total >= QUIET_BELOW
                };
                if !print {
                    return None;
                }
                *seen = Seen { at: now, shown: true };
                Some(format!(
                    "đang tải {}: {}",
                    transfer.name,
                    amount(transfer.completed, transfer.total)
                ))
            }
            State::Finished => {
                let shown = self.seen.remove(&transfer.id).is_some_and(|seen| seen.shown);
                let size = transfer.total.max(transfer.completed);
                (shown || size >= QUIET_BELOW)
                    .then(|| format!("tải xong {} ({})", transfer.name, amount(size, 0)))
            }
            State::Failed(reason) => {
                self.seen.remove(&transfer.id);
                Some(format!("tải {} bị lỗi: {reason}", transfer.name))
            }
        }
    }
}

/// Lượt tải đang chạy: tên file, số byte đã về, tổng (0 khi chưa biết).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Download {
    pub name: String,
    pub completed: u64,
    pub total: u64,
}

/// Lượt tải của koharu đang chạy, cho `/health`: trang web hỏi nó trong lúc chờ một
/// request tải model về (tô màu lần đầu là 19 GB) để người dùng thấy nó đang tới đâu.
static CURRENT: std::sync::Mutex<Option<(u64, Download)>> = std::sync::Mutex::new(None);

pub fn current() -> Option<Download> {
    CURRENT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(_, download)| download.clone())
}

/// Ghi `transfer` vào `slot`: đang chạy thì nó là lượt hiện tại; xong hay hỏng thì
/// bỏ, nếu nó đúng là lượt đang ghi.
fn note(slot: &mut Option<(u64, Download)>, transfer: &Transfer) {
    match transfer.state {
        State::Running => {
            let download = Download {
                name: transfer.name.clone(),
                completed: transfer.completed,
                total: transfer.total,
            };
            *slot = Some((transfer.id, download));
        }
        _ => {
            if slot.as_ref().is_some_and(|(id, _)| *id == transfer.id) {
                *slot = None;
            }
        }
    }
}

/// Nghe mọi lượt tải của koharu từ lúc gọi, và in tiến trình ra log. Gọi một lần,
/// trước khi bắt đầu tải thứ gì.
pub fn watch() {
    let mut transfers = koharu_runtime::transfers();
    tokio::spawn(async move {
        let mut pace = Pace::default();
        while let Some(transfer) = transfers.next().await {
            note(&mut CURRENT.lock().unwrap_or_else(|e| e.into_inner()), &transfer);
            if let Some(line) = pace.line(&transfer, Instant::now()) {
                match transfer.state {
                    State::Failed(_) => tracing::warn!("{line}"),
                    _ => tracing::info!("{line}"),
                }
            }
        }
    });
}

/// Mã của các lượt helper tự tải, đặt ở nửa trên để không trùng mã lượt của koharu.
static NEXT_OWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1 << 63);

/// Luồng đọc của một lượt helper tự tải: đếm byte đi qua, in tiến trình, và báo nó
/// cho `/health` như một lượt của koharu — trang web đọc tiến độ tải ở đó (model tách
/// nền 492 MB, thư viện ONNX Runtime của phần tô màu). Thả luồng là xong lượt.
pub struct Counted<R> {
    inner: R,
    id: u64,
    name: String,
    total: u64,
    completed: u64,
    printed: Instant,
}

impl<R: Read> Counted<R> {
    /// `total` là 0 khi máy chủ không cho biết cỡ.
    pub fn new(inner: R, name: impl Into<String>, total: u64) -> Self {
        Self {
            inner,
            id: NEXT_OWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            name: name.into(),
            total,
            completed: 0,
            printed: Instant::now(),
        }
    }

    /// Số byte đã đọc.
    #[cfg(test)]
    pub fn completed(&self) -> u64 {
        self.completed
    }
}

impl<R: Read> Read for Counted<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let read = self.inner.read(buffer)?;
        self.completed += read as u64;
        if read > 0 {
            let download = Download { name: self.name.clone(), completed: self.completed, total: self.total };
            *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) = Some((self.id, download));
        }
        if read > 0 && self.printed.elapsed() >= EVERY {
            self.printed = Instant::now();
            tracing::info!("đang tải {}: {}", self.name, amount(self.completed, self.total));
        }
        Ok(read)
    }
}

impl<R> Drop for Counted<R> {
    fn drop(&mut self) {
        let mut slot = CURRENT.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|(id, _)| *id == self.id) {
            *slot = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1024 * 1024;

    fn transfer(id: u64, completed: u64, total: u64, state: State) -> Transfer {
        Transfer {
            id,
            name: "torch.tar.gz".to_owned(),
            completed,
            total,
            state,
        }
    }

    #[test]
    fn amount_shows_megabytes_and_a_percentage_when_the_total_is_known() {
        assert_eq!(amount(312 * MB, 1031 * MB), "312 / 1031 MB (30%)");
        assert_eq!(amount(312 * MB, 0), "312 MB");
        // Máy chủ báo thiếu: không vượt 100%.
        assert_eq!(amount(12 * MB, 10 * MB), "12 / 10 MB (100%)");
    }

    #[test]
    fn a_large_download_prints_at_once_then_every_few_seconds() {
        let mut pace = Pace::default();
        let start = Instant::now();
        // Trạng thái đầu của koharu chưa có cỡ: chưa in.
        assert_eq!(pace.line(&transfer(1, 0, 0, State::Running), start), None);
        let first = pace.line(&transfer(1, MB, 1000 * MB, State::Running), start);
        assert_eq!(first.as_deref(), Some("đang tải torch.tar.gz: 1 / 1000 MB (0%)"));
        // 50 ms một trạng thái: không in lại ngay.
        let soon = start + Duration::from_millis(500);
        assert_eq!(pace.line(&transfer(1, 20 * MB, 1000 * MB, State::Running), soon), None);
        let later = start + EVERY;
        let again = pace.line(&transfer(1, 300 * MB, 1000 * MB, State::Running), later);
        assert_eq!(again.as_deref(), Some("đang tải torch.tar.gz: 300 / 1000 MB (30%)"));
        let done = pace.line(&transfer(1, 1000 * MB, 1000 * MB, State::Finished), later);
        assert_eq!(done.as_deref(), Some("tải xong torch.tar.gz (1000 MB)"));
    }

    #[test]
    fn a_small_file_prints_nothing() {
        let mut pace = Pace::default();
        let start = Instant::now();
        assert_eq!(pace.line(&transfer(2, 0, 0, State::Running), start), None);
        assert_eq!(pace.line(&transfer(2, 1000, 4000, State::Running), start), None);
        assert_eq!(pace.line(&transfer(2, 4000, 4000, State::Finished), start), None);
    }

    #[test]
    fn a_download_of_unknown_size_prints_once_it_lasts() {
        let mut pace = Pace::default();
        let start = Instant::now();
        assert_eq!(pace.line(&transfer(3, 0, 0, State::Running), start), None);
        let line = pace.line(&transfer(3, 40 * MB, 0, State::Running), start + EVERY);
        assert_eq!(line.as_deref(), Some("đang tải torch.tar.gz: 40 MB"));
        let done = pace.line(&transfer(3, 90 * MB, 0, State::Finished), start + EVERY);
        assert_eq!(done.as_deref(), Some("tải xong torch.tar.gz (90 MB)"));
    }

    #[test]
    fn a_failure_is_always_reported() {
        let mut pace = Pace::default();
        let failed = transfer(4, 10, 4000, State::Failed("mất mạng".to_owned()));
        assert_eq!(
            pace.line(&failed, Instant::now()).as_deref(),
            Some("tải torch.tar.gz bị lỗi: mất mạng")
        );
    }

    #[test]
    fn the_current_download_is_the_one_running_and_goes_when_it_ends() {
        let mut slot = None;
        note(&mut slot, &transfer(1, 10 * MB, 100 * MB, State::Running));
        assert_eq!(slot.as_ref().map(|(_, download)| download.completed), Some(10 * MB));
        // Một lượt khác kết thúc không xoá lượt đang chạy.
        note(&mut slot, &transfer(2, 5 * MB, 5 * MB, State::Finished));
        assert!(slot.is_some());
        note(&mut slot, &transfer(1, 100 * MB, 100 * MB, State::Finished));
        assert!(slot.is_none());
        note(&mut slot, &transfer(3, 1, 0, State::Running));
        note(&mut slot, &transfer(3, 1, 0, State::Failed("mất mạng".into())));
        assert!(slot.is_none());
    }

    /// Hai test dưới cùng ghi vào `CURRENT` (biến toàn cục), nên chạy lần lượt.
    static COUNTED_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn counted_shows_in_health_while_it_runs_and_leaves_when_dropped() {
        let _serial = COUNTED_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut reader = Counted::new(&b"0123456789"[..], "model.onnx", 10);
        let mut buffer = [0u8; 4];
        reader.read_exact(&mut buffer).unwrap();
        assert_eq!(
            current(),
            Some(Download { name: "model.onnx".to_owned(), completed: 4, total: 10 })
        );
        drop(reader);
        assert_eq!(current(), None);
    }

    #[test]
    fn counted_passes_the_bytes_through_and_counts_them() {
        let _serial = COUNTED_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut reader = Counted::new(&b"0123456789"[..], "file", 10);
        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        assert_eq!(out, b"0123456789");
        assert_eq!(reader.completed(), 10);
    }
}
