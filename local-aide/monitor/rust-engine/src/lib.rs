pub mod correlator;
pub mod graph_engine;
pub mod layout;
pub mod models;
pub mod tailer;
pub mod transcript;

use correlator::TelemetryEngine;
use graph_engine::GraphEngine;
use models::{GraphProjectionRequest, TelemetryConfig, TelemetryPollRequest};
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub const JSTACK_ABI_VERSION: u32 = 1;

pub struct GraphEngineHandle {
    inner: GraphEngine,
}

pub struct TelemetryTailHandle {
    inner: TelemetryEngine,
}

fn into_c_string(s: String) -> *mut c_char {
    let sanitized = if s.as_bytes().contains(&0) {
        s.replace('\0', "")
    } else {
        s
    };
    match CString::new(sanitized) {
        Ok(cs) => cs.into_raw(),
        Err(_) => CString::new("{\"ok\":false,\"code\":\"cstring_error\",\"error\":\"encoding error\"}")
            .map(CString::into_raw)
            .unwrap_or(std::ptr::null_mut()),
    }
}

fn error_json(code: &str, msg: &str) -> *mut c_char {
    let val = serde_json::json!({
        "ok": false,
        "code": code,
        "error": msg,
    });
    into_c_string(val.to_string())
}

unsafe fn read_c_str<'a>(ptr: *const c_char) -> Result<&'a str, &'static str> {
    if ptr.is_null() {
        return Err("null_pointer");
    }
    CStr::from_ptr(ptr).to_str().map_err(|_| "invalid_utf8")
}

#[no_mangle]
pub extern "C" fn jstack_engine_abi_version() -> u32 {
    JSTACK_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn jstack_engine_version() -> *mut c_char {
    match catch_unwind(|| {
        let val = serde_json::json!({
            "ok": true,
            "version": env!("CARGO_PKG_VERSION"),
            "abi": JSTACK_ABI_VERSION,
        });
        into_c_string(val.to_string())
    }) {
        Ok(ptr) => ptr,
        Err(_) => error_json("rust_panic", "panic inside jstack_engine_version"),
    }
}

/// # Safety
/// `ptr` must be null or a pointer previously returned by a `jstack_*` function in this library.
#[no_mangle]
pub unsafe extern "C" fn jstack_free_string(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(CString::from_raw(ptr));
    }));
}

/// # Safety
/// `repo_root_utf8` must be a valid NUL-terminated UTF-8 string pointer (or null).
#[no_mangle]
pub unsafe extern "C" fn jstack_graph_open(repo_root_utf8: *const c_char) -> *mut GraphEngineHandle {
    match catch_unwind(AssertUnwindSafe(|| {
        let Ok(repo_root) = read_c_str(repo_root_utf8) else {
            return std::ptr::null_mut();
        };
        if repo_root.trim().is_empty() {
            return std::ptr::null_mut();
        }
        Box::into_raw(Box::new(GraphEngineHandle {
            inner: GraphEngine::new(repo_root),
        }))
    })) {
        Ok(ptr) => ptr,
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `handle` must be null or returned by `jstack_graph_open` and not previously closed.
#[no_mangle]
pub unsafe extern "C" fn jstack_graph_close(handle: *mut GraphEngineHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(Box::from_raw(handle));
    }));
}

/// # Safety
/// `handle` must be valid from `jstack_graph_open`; `request_json_utf8` must be valid UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn jstack_graph_sync_and_project(
    handle: *mut GraphEngineHandle,
    request_json_utf8: *const c_char,
) -> *mut c_char {
    match catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return error_json("null_handle", "graph handle is null");
        }
        let req_str = match read_c_str(request_json_utf8) {
            Ok(s) => s,
            Err(code) => return error_json(code, "invalid request JSON pointer"),
        };
        let req: GraphProjectionRequest = match serde_json::from_str(req_str) {
            Ok(r) => r,
            Err(e) => return error_json("invalid_json", &format!("bad projection request: {e}")),
        };
        let dto = (*handle).inner.sync_and_project(&req);
        match serde_json::to_string(&dto) {
            Ok(json) => into_c_string(json),
            Err(e) => error_json("serialize_error", &format!("{e}")),
        }
    })) {
        Ok(ptr) => ptr,
        Err(_) => error_json("rust_panic", "panic inside jstack_graph_sync_and_project"),
    }
}

/// # Safety
/// `config_json_utf8` must be a valid NUL-terminated UTF-8 JSON string pointer.
#[no_mangle]
pub unsafe extern "C" fn jstack_telemetry_open(
    config_json_utf8: *const c_char,
) -> *mut TelemetryTailHandle {
    match catch_unwind(AssertUnwindSafe(|| {
        let Ok(cfg_str) = read_c_str(config_json_utf8) else {
            return std::ptr::null_mut();
        };
        let Ok(cfg) = serde_json::from_str::<TelemetryConfig>(cfg_str) else {
            return std::ptr::null_mut();
        };
        Box::into_raw(Box::new(TelemetryTailHandle {
            inner: TelemetryEngine::new(cfg),
        }))
    })) {
        Ok(ptr) => ptr,
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `handle` must be null or returned by `jstack_telemetry_open` and not previously closed.
#[no_mangle]
pub unsafe extern "C" fn jstack_telemetry_close(handle: *mut TelemetryTailHandle) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(Box::from_raw(handle));
    }));
}

/// # Safety
/// `handle` must be valid from `jstack_telemetry_open`; `active_chats_json_utf8` must be valid UTF-8.
#[no_mangle]
pub unsafe extern "C" fn jstack_telemetry_poll(
    handle: *mut TelemetryTailHandle,
    active_chats_json_utf8: *const c_char,
) -> *mut c_char {
    match catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return error_json("null_handle", "telemetry handle is null");
        }
        let req_str = match read_c_str(active_chats_json_utf8) {
            Ok(s) => s,
            Err(code) => return error_json(code, "invalid poll request pointer"),
        };
        let req: TelemetryPollRequest = match serde_json::from_str(req_str) {
            Ok(r) => r,
            Err(e) => return error_json("invalid_json", &format!("bad poll request: {e}")),
        };
        let dto = (*handle).inner.poll(&req);
        match serde_json::to_string(&dto) {
            Ok(json) => into_c_string(json),
            Err(e) => error_json("serialize_error", &format!("{e}")),
        }
    })) {
        Ok(ptr) => ptr,
        Err(_) => error_json("rust_panic", "panic inside jstack_telemetry_poll"),
    }
}
