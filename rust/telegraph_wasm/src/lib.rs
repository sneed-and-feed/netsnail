// SPDX-License-Identifier: CC0-1.0
//! Clean-room `#![no_std]` zero-import 4-export `WASM32` Telegraph answer evaluator.
//!
//! Exports the exact 4 Telegraph WASM ABI symbols (and nothing else):
//! - `memory` (linear WASM memory)
//! - `alloc(len: u32) -> *mut u8` (zero-import static `.bss` arena allocator)
//! - `dealloc(ptr: *mut u8, len: u32)` (ref-counted arena cursor reset)
//! - `rank_answer(q_ptr: *const u8, q_len: u32, a_ptr: *const u8, a_len: u32) -> f32`
//!   (`0-ULP` `canon_f32` weighted token recall + Jaccard overlap in `[0.0, 1.0]`)
//!
//! Replaces `bayesian-queue`'s broken 321-byte Hamming-distance stub with a genuine
//! lexical-overlap evaluator that compiles to a self-contained zero-import `.wasm`.

#![cfg_attr(not(test), no_std)]

#[cfg(test)]
extern crate std;

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicUsize, Ordering};

const ARENA_BYTES: usize = 131_072; // 128 KiB static .bss pool
const MAX_Q_TOKENS: usize = 256;
const MAX_A_TOKENS: usize = 512;

#[repr(C, align(16))]
struct StaticArena(UnsafeCell<[u8; ARENA_BYTES]>);

unsafe impl Sync for StaticArena {}

static ARENA: StaticArena = StaticArena(UnsafeCell::new([0u8; ARENA_BYTES]));
static ARENA_CURSOR: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_ALLOCS: AtomicUsize = AtomicUsize::new(0);

#[cfg(all(not(test), target_arch = "wasm32"))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable();
}

#[cfg(all(not(test), not(target_arch = "wasm32")))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Canonicalizes `f32` (`-0.0 -> +0.0`, `NaN -> 0.0`) for `0-ULP` determinism.
#[inline(always)]
fn canon_f32(x: f32) -> f32 {
    if x.is_nan() {
        0.0f32
    } else if x == 0.0f32 {
        0.0f32
    } else {
        x
    }
}

/// Allocates `len` bytes (8-byte aligned) inside the static `.bss` arena.
/// Returns null if `len == 0` or `len > ARENA_BYTES`.
#[no_mangle]
pub extern "C" fn alloc(len: u32) -> *mut u8 {
    let n = len as usize;
    if n == 0 || n > ARENA_BYTES {
        return core::ptr::null_mut();
    }
    let aligned = (n + 7) & !7;
    let mut cur = ARENA_CURSOR.load(Ordering::Relaxed);
    if cur.saturating_add(aligned) > ARENA_BYTES {
        cur = 0;
    }
    ARENA_CURSOR.store(cur + aligned, Ordering::Relaxed);
    ACTIVE_ALLOCS.fetch_add(1, Ordering::Relaxed);
    unsafe { (*ARENA.0.get()).as_mut_ptr().add(cur) }
}

/// Releases an allocation obtained from [`alloc`]. When all live allocations are freed,
/// resets the static arena cursor to `0` so unbounded repeated calls never exhaust memory.
#[no_mangle]
pub extern "C" fn dealloc(ptr: *mut u8, len: u32) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let prev = ACTIVE_ALLOCS.load(Ordering::Relaxed);
    if prev <= 1 {
        ACTIVE_ALLOCS.store(0, Ordering::Relaxed);
        ARENA_CURSOR.store(0, Ordering::Relaxed);
    } else {
        ACTIVE_ALLOCS.store(prev - 1, Ordering::Relaxed);
    }
}

#[inline(always)]
fn ascii_lower_alnum(b: u8) -> Option<u8> {
    if b.is_ascii_lowercase() || b.is_ascii_digit() {
        Some(b)
    } else if b.is_ascii_uppercase() {
        Some(b + 32)
    } else {
        None
    }
}

#[inline(always)]
fn token_weight(tok_len: usize) -> f32 {
    if tok_len >= 4 {
        2.0f32
    } else if tok_len >= 2 {
        1.0f32
    } else {
        0.5f32
    }
}

/// Extracts deduplicated FNV-1a 64-bit token hashes and their token weights into stack arrays.
/// Returns `(unique_count, total_weight)`.
fn tokenize_unique<const CAP: usize>(
    bytes: &[u8],
    hashes: &mut [u64; CAP],
    weights: &mut [f32; CAP],
) -> (usize, f32) {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    let mut count = 0usize;
    let mut total_w = 0.0f32;
    let mut i = 0usize;
    let n = bytes.len();

    while i < n {
        while i < n && ascii_lower_alnum(bytes[i]).is_none() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let mut h = FNV_OFFSET;
        let mut tlen = 0usize;
        while i < n {
            if let Some(ch) = ascii_lower_alnum(bytes[i]) {
                h ^= ch as u64;
                h = h.wrapping_mul(FNV_PRIME);
                tlen += 1;
                i += 1;
            } else {
                break;
            }
        }
        if tlen == 0 {
            continue;
        }
        // Deduplicate against already-seen hashes
        let mut exists = false;
        let mut k = 0usize;
        while k < count {
            if hashes[k] == h {
                exists = true;
                break;
            }
            k += 1;
        }
        if !exists && count < CAP {
            let w = token_weight(tlen);
            hashes[count] = h;
            weights[count] = w;
            total_w = canon_f32(total_w + w);
            count += 1;
        }
    }

    (count, total_w)
}

/// Pure safe Rust scoring core (`0-ULP` `canon_f32` in `[0.0, 1.0]`).
pub fn rank_answer_bytes(query: &[u8], answer: &[u8]) -> f32 {
    if query.is_empty() || answer.is_empty() {
        return 0.0f32;
    }

    let mut q_hashes = [0u64; MAX_Q_TOKENS];
    let mut q_weights = [0.0f32; MAX_Q_TOKENS];
    let (q_count, q_total_w) = tokenize_unique(query, &mut q_hashes, &mut q_weights);
    if q_count == 0 || q_total_w <= 0.0f32 {
        return 0.0f32;
    }

    let mut a_hashes = [0u64; MAX_A_TOKENS];
    let mut a_weights = [0.0f32; MAX_A_TOKENS];
    let (a_count, a_total_w) = tokenize_unique(answer, &mut a_hashes, &mut a_weights);
    if a_count == 0 || a_total_w <= 0.0f32 {
        return 0.0f32;
    }

    let mut inter_w = 0.0f32;
    let mut qi = 0usize;
    while qi < q_count {
        let qh = q_hashes[qi];
        let mut ai = 0usize;
        while ai < a_count {
            if a_hashes[ai] == qh {
                inter_w = canon_f32(inter_w + q_weights[qi]);
                break;
            }
            ai += 1;
        }
        qi += 1;
    }

    if inter_w <= 0.0f32 {
        return 0.0f32;
    }

    let union_w = canon_f32(q_total_w + a_total_w - inter_w);
    let jaccard = if union_w > 0.0f32 {
        canon_f32(inter_w / union_w)
    } else {
        0.0f32
    };
    let recall = canon_f32(inter_w / q_total_w);
    let score = canon_f32(0.60f32 * recall + 0.40f32 * jaccard);
    if score < 0.0f32 {
        0.0f32
    } else if score > 1.0f32 {
        1.0f32
    } else {
        score
    }
}

/// Telegraph WASM ABI evaluator entry point: scores candidate answer bytes against query bytes
/// and returns a deterministic `0-ULP` `f32` score in `[0.0, 1.0]`.
///
/// # Safety
/// `q_ptr` (if `q_len > 0`) and `a_ptr` (if `a_len > 0`) must point to valid readable byte slices.
#[no_mangle]
pub unsafe extern "C" fn rank_answer(
    q_ptr: *const u8,
    q_len: u32,
    a_ptr: *const u8,
    a_len: u32,
) -> f32 {
    if q_ptr.is_null() || a_ptr.is_null() || q_len == 0 || a_len == 0 {
        return 0.0f32;
    }
    let q = core::slice::from_raw_parts(q_ptr, q_len as usize);
    let a = core::slice::from_raw_parts(a_ptr, a_len as usize);
    rank_answer_bytes(q, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_telegraph_scoring_properties() {
        // Exact match (case & punctuation invariant) -> 1.0
        assert_eq!(rank_answer_bytes(b"Hello, World!", b"hello world"), 1.0f32);
        // Empty -> 0.0
        assert_eq!(rank_answer_bytes(b"", b"answer"), 0.0f32);
        assert_eq!(rank_answer_bytes(b"query", b""), 0.0f32);
        // Disjoint -> 0.0
        assert_eq!(
            rank_answer_bytes(b"kalman filter riccati", b"banana apple orange"),
            0.0f32
        );
        // Relevant verbose answer strictly outranks irrelevant or partial answer
        let q = b"Sakasegawa M/G/c queue wait time formula";
        let good = b"The Sakasegawa M/G/c queue wait time formula uses c servers and rho/(1-rho).";
        let partial = b"Queue wait formula overview.";
        let bad = b"Unrelated weather forecast for Tuesday.";
        let s_good = rank_answer_bytes(q, good);
        let s_part = rank_answer_bytes(q, partial);
        let s_bad = rank_answer_bytes(q, bad);
        assert!(s_good > 0.70 && s_good <= 1.0, "s_good={}", s_good);
        assert!(s_part > 0.15 && s_part < s_good, "s_part={}", s_part);
        assert_eq!(s_bad, 0.0f32);
    }

    #[test]
    fn test_alloc_dealloc_cycle_resets_arena() {
        for _ in 0..10_000 {
            let p1 = alloc(256);
            let p2 = alloc(512);
            assert!(!p1.is_null() && !p2.is_null());
            unsafe {
                core::ptr::copy_nonoverlapping(b"hello world".as_ptr(), p1, 11);
                core::ptr::copy_nonoverlapping(b"hello world".as_ptr(), p2, 11);
                assert_eq!(rank_answer(p1, 11, p2, 11), 1.0f32);
            }
            dealloc(p2, 512);
            dealloc(p1, 256);
        }
        assert_eq!(ARENA_CURSOR.load(Ordering::Relaxed), 0);
        assert_eq!(ACTIVE_ALLOCS.load(Ordering::Relaxed), 0);
    }
}
