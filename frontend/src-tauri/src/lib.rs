use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tauri::Manager;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;
#[cfg(target_os = "windows")]
const CREATE_NEW_PROCESS_GROUP: u32 = 0x00000200;

struct BackendRuntime {
    #[allow(dead_code)]
    child: Mutex<Option<Child>>,
    port: u16,
    logs_dir: PathBuf,
    session_file: PathBuf,
    shutting_down: AtomicBool,
}

struct BackendState {
    runtime: Arc<BackendRuntime>,
}

impl Drop for BackendRuntime {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                self.shutting_down.store(true, Ordering::SeqCst);
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        let _ = std::fs::remove_file(&self.session_file);
    }
}

#[tauri::command]
fn get_backend_port(state: tauri::State<'_, BackendState>) -> Result<u16, String> {
    ensure_backend_running(&state.runtime)?;
    Ok(state.runtime.port)
}

#[tauri::command]
fn get_backend_token(state: tauri::State<'_, BackendState>) -> Result<String, String> {
    ensure_backend_running(&state.runtime)?;
    for _ in 0..30 {
        if let Ok(token) = std::fs::read_to_string(&state.runtime.session_file) {
            if let Some(token) = normalize_session_token(&token) {
                return Ok(token);
            }
        }
        thread::sleep(Duration::from_millis(100));
    }
    Err("后端会话凭据未就绪".to_string())
}

#[tauri::command]
fn open_web_ui(state: tauri::State<'_, BackendState>) -> Result<String, String> {
    ensure_backend_running(&state.runtime)?;
    let url = format!("http://127.0.0.1:{}", state.runtime.port);

    #[cfg(target_os = "windows")]
    Command::new("explorer.exe")
        .arg(&url)
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|err| format!("无法打开 Web UI: {}", err))?;

    #[cfg(target_os = "macos")]
    Command::new("open")
        .arg(&url)
        .spawn()
        .map_err(|err| format!("无法打开 Web UI: {}", err))?;

    #[cfg(all(unix, not(target_os = "macos")))]
    Command::new("xdg-open")
        .arg(&url)
        .spawn()
        .map_err(|err| format!("无法打开 Web UI: {}", err))?;

    Ok(url)
}

fn normalize_session_token(raw: &str) -> Option<String> {
    let token = raw.trim();
    (token.len() >= 32).then(|| token.to_string())
}

fn session_file_path(process_id: u32) -> PathBuf {
    std::env::temp_dir().join(format!("videosubtitle-session-{}.token", process_id))
}

fn find_python_backend() -> Result<(PathBuf, PathBuf), String> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|item| item.to_path_buf()))
        .ok_or_else(|| "无法定位当前可执行文件目录".to_string())?;
    let candidates = [
        exe_dir.join("embedded-python"),
        exe_dir.join("..").join("embedded-python"),
        PathBuf::from("..").join("release").join("embedded-python"),
        PathBuf::from("..")
            .join("..")
            .join("release")
            .join("embedded-python"),
    ];
    for root in candidates {
        let python = root.join("python.exe");
        let backend = root.join("backend");
        if python.exists() && backend.exists() {
            return Ok((python, backend));
        }
    }
    Err("未找到 embedded-python/backend，请先运行 scripts/build_release.ps1".to_string())
}

fn backend_logs_dir() -> Result<PathBuf, String> {
    let (_python, backend) = find_python_backend()?;
    Ok(backend.join("..").join("logs"))
}

fn append_supervisor_log(logs_dir: &PathBuf, message: &str) {
    let _ = std::fs::create_dir_all(logs_dir);
    let Ok(mut file) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs_dir.join("backend_supervisor.log"))
    else {
        return;
    };
    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default();
    let _ = writeln!(file, "{} {}", timestamp_ms, message);
}

fn is_port_ready(port: u16) -> bool {
    TcpStream::connect(("127.0.0.1", port)).is_ok()
}

fn find_available_port(start: u16) -> Result<u16, String> {
    for port in start..start + 20 {
        if !is_port_ready(port) {
            return Ok(port);
        }
    }
    Err(format!("{}-{} 范围内没有可用后端端口", start, start + 19))
}

fn health_check(port: u16) -> bool {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let request = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        port
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = String::new();
    stream.read_to_string(&mut response).is_ok()
        && (response.contains("\"status\":\"online\"")
            || response.contains("\"legacy_status\":\"ok\""))
}

fn wait_for_backend(port: u16) -> Result<(), String> {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(30) {
        if is_port_ready(port) && health_check(port) {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(300));
    }
    Err("后端 30 秒内未就绪".to_string())
}

fn start_backend(
    port: u16,
    logs_dir: &PathBuf,
    session_file: &PathBuf,
) -> Result<Option<Child>, String> {
    if is_port_ready(port) && !health_check(port) {
        append_supervisor_log(
            logs_dir,
            &format!(
                "port {} is occupied but health check failed before startup",
                port
            ),
        );
    }
    let (python, backend) = find_python_backend()?;
    std::fs::create_dir_all(logs_dir).map_err(|err| format!("无法创建日志目录: {}", err))?;
    let stdout = OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs_dir.join("backend_stdout.log"))
        .map_err(|err| err.to_string())?;
    let stderr = OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs_dir.join("backend_stderr.log"))
        .map_err(|err| err.to_string())?;
    let mut cmd = Command::new(python);
    cmd.args(["-m", "video_subtitle.main", "--port", &port.to_string()])
        .current_dir(&backend)
        .env("PYTHONPATH", &backend)
        .env("VIDEOSUBTITLE_SESSION_FILE", session_file)
        // 后端不需要从桌面壳继承 stdin；断开标准输入可避免外部控制台/播放器关闭时传播 EOF 或控制事件。
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr);
    #[cfg(target_os = "windows")]
    {
        // 独立进程组降低外部播放器或父进程控制事件误伤后端的概率。
        cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
    }
    let mut child = cmd
        .spawn()
        .map_err(|err| format!("启动后端失败: {}", err))?;
    append_supervisor_log(
        logs_dir,
        &format!("started backend pid={} port={}", child.id(), port),
    );
    if let Err(err) = wait_for_backend(port) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(err);
    }
    Ok(Some(child))
}

fn ensure_backend_running(runtime: &BackendRuntime) -> Result<(), String> {
    if runtime.shutting_down.load(Ordering::SeqCst) {
        return Ok(());
    }
    let mut guard = runtime
        .child
        .lock()
        .map_err(|_| "后端进程状态锁已损坏".to_string())?;

    if let Some(child) = guard.as_mut() {
        match child.try_wait() {
            Ok(None) if health_check(runtime.port) => return Ok(()),
            Ok(None) => {
                // 子进程仍存在但健康检查失败时，先清理再重启，避免前端长期卡在 Failed to fetch。
                append_supervisor_log(
                    &runtime.logs_dir,
                    "backend process alive but health check failed; restarting",
                );
                if let Some(mut stale_child) = guard.take() {
                    let _ = stale_child.kill();
                    let _ = stale_child.wait();
                }
            }
            Ok(Some(status)) => {
                // 后端可能被外部播放器、系统资源回收或异常退出影响；桌面壳负责自愈重启。
                append_supervisor_log(
                    &runtime.logs_dir,
                    &format!("backend exited unexpectedly: status={}; restarting", status),
                );
                let _ = guard.take();
            }
            Err(err) => {
                append_supervisor_log(
                    &runtime.logs_dir,
                    &format!("failed to inspect backend process: {}; restarting", err),
                );
                if let Some(mut stale_child) = guard.take() {
                    let _ = stale_child.kill();
                    let _ = stale_child.wait();
                }
            }
        }
    } else if health_check(runtime.port) {
        return Ok(());
    }

    *guard = start_backend(runtime.port, &runtime.logs_dir, &runtime.session_file)?;
    Ok(())
}

fn stop_backend_runtime(runtime: &BackendRuntime) {
    runtime.shutting_down.store(true, Ordering::SeqCst);
    if let Ok(mut guard) = runtime.child.lock() {
        if let Some(mut child) = guard.take() {
            // 退出桌面壳时同步清理本次启动的后端，避免下次运行复用旧内存配置。
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    let _ = std::fs::remove_file(&runtime.session_file);
}

fn stop_backend(state: tauri::State<'_, BackendState>) {
    stop_backend_runtime(&state.runtime);
}

pub fn run() {
    let port = match find_available_port(18923u16) {
        Ok(port) => port,
        Err(err) => {
            eprintln!("{}", err);
            18923u16
        }
    };
    let logs_dir = backend_logs_dir().unwrap_or_else(|_| PathBuf::from("logs"));
    let session_file = session_file_path(std::process::id());
    let _ = std::fs::remove_file(&session_file);
    let child = match start_backend(port, &logs_dir, &session_file) {
        Ok(child) => child,
        Err(err) => {
            eprintln!("{}", err);
            None
        }
    };
    let runtime = Arc::new(BackendRuntime {
        child: Mutex::new(child),
        port,
        logs_dir,
        session_file,
        shutting_down: AtomicBool::new(false),
    });
    let watchdog_runtime = Arc::clone(&runtime);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(BackendState { runtime })
        .invoke_handler(tauri::generate_handler![
            get_backend_port,
            get_backend_token,
            open_web_ui
        ])
        .on_window_event(|window, event| {
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                stop_backend(window.state::<BackendState>());
            }
        })
        .build(tauri::generate_context!())
        .expect("failed to build VideoSubtitle application");

    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(3));
        if watchdog_runtime.shutting_down.load(Ordering::SeqCst) {
            break;
        }
        if let Err(err) = ensure_backend_running(&watchdog_runtime) {
            append_supervisor_log(
                &watchdog_runtime.logs_dir,
                &format!("watchdog failed to recover backend: {}", err),
            );
        }
    });

    app.run(|app_handle, event| {
        if matches!(
            event,
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
        ) {
            stop_backend(app_handle.state::<BackendState>());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{normalize_session_token, session_file_path};

    #[test]
    fn session_token_requires_minimum_entropy_length() {
        assert!(normalize_session_token("short").is_none());
        assert_eq!(
            normalize_session_token(&format!("  {}  ", "x".repeat(32))),
            Some("x".repeat(32))
        );
    }

    #[test]
    fn session_file_is_scoped_to_process() {
        let path = session_file_path(4242);
        assert_eq!(
            path.file_name().and_then(|name| name.to_str()),
            Some("videosubtitle-session-4242.token")
        );
    }
}
