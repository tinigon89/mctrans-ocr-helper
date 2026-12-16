//! Huỷ lượt tô màu (`POST /colorize/cancel`).
//!
//! Một lượt /colorize giữ khoá model suốt lúc chạy (`on_gpu`), nên lệnh huỷ không được
//! cần khoá đó: nó đi qua sổ này. Mỗi lượt ghi tên mình vào sổ ngay khi request tới —
//! trước khi chờ khoá — và gỡ ra khi xong (`Job` bị drop). Huỷ là đánh dấu các lượt khớp
//! tên (không tên = mọi lượt); lượt đang chờ khoá thấy dấu khi tới lượt và dừng trước khi
//! chạy, lượt đang chạy thì có thêm `stop` — thường là `Canceller` của sd.cpp — được gọi
//! ngay. Giữa các mảnh ảnh, lượt nào cũng hỏi `check`.
//!
//! sd.cpp quên lệnh dừng khi một lần vẽ bắt đầu (`Context::generate` / `run_script` đặt
//! lại cờ), nên lệnh huỷ tới đúng lúc giữa `check` và lúc vẽ bắt đầu sẽ mất. `poke` gọi
//! `stop` lại cho lượt đã bị huỷ mà còn chạy; handler gọi nó vài lần sau lệnh huỷ.

use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, MutexGuard},
};

/// Lỗi của một lượt đã bị huỷ.
#[derive(Debug)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Hàm dừng việc đang chạy, gọi được từ luồng khác.
pub type Stop = Arc<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct Entry {
    name: Option<String>,
    cancelled: bool,
    stop: Option<Stop>,
}

#[derive(Default)]
struct Book {
    next: u64,
    entries: HashMap<u64, Entry>,
}

/// Sổ các lượt đang chờ hoặc đang chạy.
#[derive(Clone, Default)]
pub struct Jobs(Arc<Mutex<Book>>);

impl Jobs {
    fn book(&self) -> MutexGuard<'_, Book> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Ghi một lượt vào sổ. `name`: tên người gọi đặt (trường `job`), để huỷ đúng lượt đó.
    pub fn start(&self, name: Option<String>) -> Job {
        let mut book = self.book();
        book.next += 1;
        let id = book.next;
        let name = name.map(|n| n.trim().to_owned()).filter(|n| !n.is_empty());
        book.entries.insert(id, Entry { name, ..Entry::default() });
        Job { jobs: self.clone(), id }
    }

    /// Huỷ các lượt tên `name` (không tên = mọi lượt). Trả số lượt vừa bị huỷ.
    pub fn cancel(&self, name: Option<&str>) -> usize {
        let name = name.map(str::trim).filter(|n| !n.is_empty());
        let mut stops = Vec::new();
        let mut count = 0;
        {
            let mut book = self.book();
            for entry in book.entries.values_mut() {
                if entry.cancelled || name.is_some_and(|n| entry.name.as_deref() != Some(n)) {
                    continue;
                }
                entry.cancelled = true;
                count += 1;
                stops.extend(entry.stop.clone());
            }
        }
        // Ngoài khoá của sổ: `stop` có thể chậm.
        for stop in stops {
            stop();
        }
        count
    }

    /// Gọi lại `stop` của các lượt đã bị huỷ mà còn chạy. `false` khi không còn lượt nào thế.
    pub fn poke(&self) -> bool {
        let stops: Vec<Stop> = self
            .book()
            .entries
            .values()
            .filter(|entry| entry.cancelled)
            .filter_map(|entry| entry.stop.clone())
            .collect();
        for stop in &stops {
            stop();
        }
        !stops.is_empty()
    }

    /// Số lượt trong sổ (đang chờ hoặc đang chạy).
    #[cfg(test)]
    fn len(&self) -> usize {
        self.book().entries.len()
    }
}

/// Một lượt trong sổ; drop là gỡ khỏi sổ.
pub struct Job {
    jobs: Jobs,
    id: u64,
}

impl Job {
    pub fn cancelled(&self) -> bool {
        self.jobs.book().entries.get(&self.id).is_some_and(|entry| entry.cancelled)
    }

    /// `Err(Cancelled)` khi lượt này đã bị huỷ.
    pub fn check(&self) -> Result<(), Cancelled> {
        if self.cancelled() { Err(Cancelled) } else { Ok(()) }
    }

    /// Lỗi của việc vừa chạy, thành `Cancelled` khi lượt đã bị huỷ (sd.cpp báo lỗi riêng
    /// của nó khi bị dừng giữa chừng).
    pub fn or_cancelled(&self, error: anyhow::Error) -> anyhow::Error {
        if self.cancelled() { Cancelled.into() } else { error }
    }

    /// Đặt `stop` cho việc sắp chạy rồi hỏi `check`: lệnh huỷ tới trước lúc này đã bị
    /// thấy ở `check`, tới sau thì gọi `stop`. Bỏ `stop` khi `Running` bị drop.
    pub fn running(&self, stop: Stop) -> Result<Running<'_>, Cancelled> {
        if let Some(entry) = self.jobs.book().entries.get_mut(&self.id) {
            entry.stop = Some(stop);
        }
        let running = Running(self);
        self.check()?;
        Ok(running)
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.jobs.book().entries.remove(&self.id);
    }
}

/// Việc đang chạy của một lượt; drop là bỏ `stop` của nó.
pub struct Running<'a>(&'a Job);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        if let Some(entry) = self.0.jobs.book().entries.get_mut(&self.0.id) {
            entry.stop = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn counter() -> (Stop, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&calls);
        (Arc::new(move || {
            c.fetch_add(1, Ordering::SeqCst);
        }), calls)
    }

    #[test]
    fn a_waiting_job_sees_the_cancel_when_its_turn_comes() {
        let jobs = Jobs::default();
        let job = jobs.start(Some("a".into()));
        assert!(job.check().is_ok());
        assert_eq!(jobs.cancel(Some("a")), 1);
        assert!(job.check().is_err());
        let (stop, calls) = counter();
        assert!(job.running(stop).is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn cancelling_a_running_job_calls_its_stop() {
        let jobs = Jobs::default();
        let job = jobs.start(None);
        let (stop, calls) = counter();
        let running = job.running(stop).unwrap();
        assert_eq!(jobs.cancel(None), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(jobs.poke());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        drop(running);
        assert!(!jobs.poke(), "stop is gone once the work ended");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_named_cancel_leaves_other_jobs_alone() {
        let jobs = Jobs::default();
        let mine = jobs.start(Some("mine".into()));
        let other = jobs.start(Some("other".into()));
        let unnamed = jobs.start(None);
        assert_eq!(jobs.cancel(Some("mine")), 1);
        assert!(mine.cancelled());
        assert!(!other.cancelled());
        assert!(!unnamed.cancelled());
        assert_eq!(jobs.cancel(Some("nobody")), 0);
    }

    #[test]
    fn a_cancel_without_name_stops_everything_once() {
        let jobs = Jobs::default();
        let a = jobs.start(Some("a".into()));
        let b = jobs.start(None);
        assert_eq!(jobs.cancel(None), 2);
        assert!(a.cancelled() && b.cancelled());
        assert_eq!(jobs.cancel(None), 0, "already cancelled jobs are not counted again");
    }

    #[test]
    fn a_finished_job_leaves_the_book() {
        let jobs = Jobs::default();
        let job = jobs.start(Some("  ".into()));
        assert_eq!(jobs.len(), 1);
        drop(job);
        assert_eq!(jobs.len(), 0);
        assert_eq!(jobs.cancel(None), 0);
    }

    #[test]
    fn or_cancelled_replaces_the_error_only_after_a_cancel() {
        let jobs = Jobs::default();
        let job = jobs.start(None);
        let error = job.or_cancelled(anyhow::anyhow!("sd.cpp failed"));
        assert!(error.downcast_ref::<Cancelled>().is_none());
        jobs.cancel(None);
        let error = job.or_cancelled(anyhow::anyhow!("sd.cpp: cancelled"));
        assert!(error.downcast_ref::<Cancelled>().is_some());
    }
}
