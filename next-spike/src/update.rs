//! Tự cập nhật từ GitHub Releases và khởi động lại — chép từ helper 0.1.x.
//!
//! Tên file trong bản phát hành là một phần của giao kèo với các bản ĐÃ PHÁT HÀNH:
//! helper 0.1.x tìm asset có chữ `windows-cuda` trong tên và lấy
//! `mctrans-ocr-helper.exe` ở gốc file zip. Đổi một trong hai thì nút "Update" của
//! mọi bản cũ hỏng.

const GH_OWNER: &str = "tinigon89";
const GH_REPO: &str = "mctrans-ocr-helper";
/// Một phần tên asset cần tải (`mctrans-ocr-helper-windows-cuda.zip`).
const UPDATE_TARGET: &str = "windows-cuda";
const BIN_NAME: &str = "mctrans-ocr-helper";

/// Tiến trình mới thay cho một tiến trình đang chạy: chờ cổng được nhả thay vì
/// bỏ cuộc ngay.
pub const RELAUNCHED_ENV: &str = "MCTRANS_HELPER_RELAUNCHED";

pub fn relaunched() -> bool {
    std::env::var_os(RELAUNCHED_ENV).is_some()
}

/// Helper do ứng dụng MCAI (bản desktop) chạy và quản lý: app giữ tiến trình con,
/// tự cập nhật file exe và ghi hash của nó. Khi đó helper không tự chạy lại trong
/// cửa sổ mới, không tự thay file exe, và lỗi lúc khởi động không chờ Enter.
pub const MANAGED_ENV: &str = "MCTRANS_HELPER_MANAGED";

/// Mã thoát của `/restart` khi được quản lý: app thấy mã này thì chạy lại helper.
pub const RESTART_EXIT_CODE: i32 = 75;

/// Lời trả về cho `POST /update` khi được quản lý.
pub const MANAGED_UPDATE_MESSAGE: &str = "Bản helper này do ứng dụng MCAI cập nhật.";

fn managed_value(value: Option<&std::ffi::OsStr>) -> bool {
    matches!(value, Some(v) if !v.is_empty() && v != "0")
}

pub fn managed() -> bool {
    managed_value(std::env::var_os(MANAGED_ENV).as_deref())
}

/// (đang chạy, mới nhất trên GitHub). Blocking — gọi ngoài runtime async.
pub fn check_latest() -> anyhow::Result<(String, String)> {
    let current = env!("CARGO_PKG_VERSION").to_string();
    let releases = self_update::backends::github::ReleaseList::configure()
        .repo_owner(GH_OWNER)
        .repo_name(GH_REPO)
        .build()?
        .fetch()?;
    let latest = releases
        .first()
        .map(|release| release.version.clone())
        .unwrap_or_else(|| current.clone());
    Ok((current, latest))
}

pub fn newer(current: &str, latest: &str) -> bool {
    self_update::version::bump_is_greater(current, latest).unwrap_or(false)
}

/// Tải bản mới nhất và thay file exe đang chạy. Blocking. Trả về phiên bản vừa
/// cài; tiến trình này vẫn là mã cũ cho tới khi khởi động lại.
pub fn run_self_update() -> anyhow::Result<String> {
    let status = self_update::backends::github::Update::configure()
        .repo_owner(GH_OWNER)
        .repo_name(GH_REPO)
        .bin_name(BIN_NAME)
        .target(UPDATE_TARGET)
        .bin_path_in_archive("mctrans-ocr-helper.exe")
        .current_version(env!("CARGO_PKG_VERSION"))
        .show_download_progress(false)
        .no_confirm(true)
        .build()?
        .update()?;
    Ok(status.version().to_string())
}

/// Xoá các file `.mctrans-ocr-helper.<ngẫu nhiên>` mà self_replace để lại cạnh
/// file exe: file exe cũ, bị đổi tên lúc cập nhật và không xoá được khi nó còn
/// là tiến trình đang chạy.
pub fn cleanup_update_temp() {
    let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.to_path_buf()))
    else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return;
    };
    for entry in entries.flatten() {
        // Có dấu chấm ở đầu, nên không bao giờ trùng "mctrans-ocr-helper.exe".
        if entry.file_name().to_string_lossy().starts_with(".mctrans-ocr-helper") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Chạy lại file exe (có thể vừa được thay) trong một cửa sổ console mới rồi
/// thoát tiến trình này.
pub fn relaunch_and_exit() -> ! {
    // Được quản lý: không mở console mới — app giữ tiến trình con và tự chạy lại khi
    // thấy mã 75; một bản tự chạy lại sẽ thành tiến trình mồ côi app không biết tới.
    if managed() {
        std::process::exit(RESTART_EXIT_CODE);
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut command = std::process::Command::new(&exe);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;
            command.creation_flags(CREATE_NEW_CONSOLE);
        }
        command.env(RELAUNCHED_ENV, "1");
        let _ = command.spawn();
    }
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn managed_follows_the_environment_variable() {
        assert!(!managed_value(None));
        assert!(managed_value(Some(std::ffi::OsStr::new("1"))));
        assert!(!managed_value(Some(std::ffi::OsStr::new(""))));
        assert!(!managed_value(Some(std::ffi::OsStr::new("0"))));
        // SAFETY: không test nào khác đọc biến này.
        unsafe { std::env::set_var(MANAGED_ENV, "1") };
        assert!(managed());
        unsafe { std::env::remove_var(MANAGED_ENV) };
        assert!(!managed());
        assert_eq!(RESTART_EXIT_CODE, 75);
    }
}
