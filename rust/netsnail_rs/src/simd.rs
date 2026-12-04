//! Isolated Quad-SIMD leaf kernels, x86_64 `MXCSR` guard, and CPUID probe (`netsnail_rs`).
//!
//! Guarantees bit-identical (`0-ULP`) evaluation across:
//! - `x86_64` (`AVX2` + `SSE2` with sanitized `MXCSR`: `FTZ=0, DAZ=0, RN`)
//! - `AArch64` (`NEON`)
//! - `WASM32` (`simd128` and baseline MVP)
//! - Portable Scalar (`mode = 1` override)
//!
//! All public entry points accept safe Rust values or fixed-size array references so that
//! `safe_core`, `math`, `ballistics`, `kinematics`, `jitter_morse`, `map_bvh`, and `replication`
//! compile under `#![forbid(unsafe_code)]`.
//!
//! Under Miri (`#[cfg(miri)]`), ONLY inline assembly operations unsupported by Miri (`stmxcsr`/
//! `ldmxcsr` in [`MxcsrGuard`] and `__cpuid` in [`x86_has_avx2`]) fall back to no-op / `false`;
//! all SSE2 SIMD intrinsics execute directly under Miri.

use core::sync::atomic::AtomicU32;

#[cfg(all(target_arch = "x86_64", not(miri)))]
use core::sync::atomic::{AtomicU8, Ordering};

use crate::math::{canon_f32, dist2_xy_quad_scalar, dot16_pairwise_scalar, sqrt_f32_scalar_exact};

/// Global SIMD mode fallback (`0 = auto SIMD`, `1 = forced scalar`).
pub static GLOBAL_SIMD_OVERRIDE: AtomicU32 = AtomicU32::new(0);

// ============================================================================
// Hardware MXCSR Guard (FTZ=0, DAZ=0, RN)
// ============================================================================

/// Hardware FPU control-word guard on `x86_64` enforcing IEEE-754 Round-to-Nearest-Even,
/// `FTZ = 0`, and `DAZ = 0` for strict cross-ISA subnormal determinism.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub struct MxcsrGuard {
    saved: u32,
    modified: bool,
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
impl MxcsrGuard {
    #[inline(always)]
    pub fn enter() -> Self {
        let mut saved: u32 = 0;
        let mut modified = false;
        // SAFETY: `stmxcsr`/`ldmxcsr` read/write the calling thread's SSE control register on x86_64.
        unsafe {
            core::arch::asm!(
                "stmxcsr [{}]",
                in(reg) &mut saved,
                options(nostack, preserves_flags)
            );
            // Mask out FTZ (bit 15 = 0x8000), RC (bits 13..14 = 0x6000 -> 00 RN), DAZ (bit 6 = 0x0040)
            let clean = saved & !0xE040u32;
            if clean != saved {
                core::arch::asm!(
                    "ldmxcsr [{}]",
                    in(reg) &clean,
                    options(nostack, preserves_flags)
                );
                modified = true;
            }
        }
        Self { saved, modified }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
impl Drop for MxcsrGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if self.modified {
            // SAFETY: Restores the caller's original MXCSR rounding/FTZ/DAZ bits on x86_64.
            unsafe {
                let mut cur: u32 = 0;
                core::arch::asm!(
                    "stmxcsr [{}]",
                    in(reg) &mut cur,
                    options(nostack, preserves_flags)
                );
                let restored = (cur & !0xE040u32) | (self.saved & 0xE040u32);
                core::arch::asm!(
                    "ldmxcsr [{}]",
                    in(reg) &restored,
                    options(nostack, preserves_flags)
                );
            }
        }
    }
}

#[cfg(any(not(target_arch = "x86_64"), miri))]
pub struct MxcsrGuard;

#[cfg(any(not(target_arch = "x86_64"), miri))]
impl MxcsrGuard {
    #[inline(always)]
    pub fn enter() -> Self {
        Self
    }
}

// ============================================================================
// Runtime x86_64 AVX2 Capability Probe
// ============================================================================

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "xsave")]
unsafe fn read_xcr0_u64() -> u64 {
    core::arch::x86_64::_xgetbv(0)
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn x86_has_avx2() -> bool {
    #[cfg(miri)]
    {
        // Miri does not support inline assembly used by `core::arch::x86_64::__cpuid`.
        false
    }
    #[cfg(not(miri))]
    {
        static CACHED: AtomicU8 = AtomicU8::new(0);
        let cur = CACHED.load(Ordering::Relaxed);
        if cur != 0 {
            return cur == 2;
        }
        // SAFETY: CPUID + OSXSAVE check guards `_xgetbv(0)` before probing AVX2 leaf 7.
        let has = unsafe {
            let leaf1 = core::arch::x86_64::__cpuid(1);
            let osxsave = (leaf1.ecx & (1 << 27)) != 0;
            let avx = (leaf1.ecx & (1 << 28)) != 0;
            if osxsave && avx && (read_xcr0_u64() & 0x6) == 0x6 {
                let leaf7 = core::arch::x86_64::__cpuid_count(7, 0);
                (leaf7.ebx & (1 << 5)) != 0
            } else {
                false
            }
        };
        CACHED.store(if has { 2 } else { 1 }, Ordering::Relaxed);
        has
    }
}

// ============================================================================
// Hardware 0-ULP Square Root Leaf
// ============================================================================

/// Cross-ISA 0-ULP `sqrt(x)` dispatching to hardware IEEE-754 `sqrt` when `force_scalar == false`
/// and [`sqrt_f32_scalar_exact`] when `force_scalar == true` (both yield identical bits).
#[inline]
pub fn sqrt_f32_deterministic(x: f32, force_scalar: bool) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::from_bits(crate::math::CANONICAL_NAN_BITS);
    }
    if x == 0.0 {
        return 0.0f32;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    if force_scalar {
        return sqrt_f32_scalar_exact(x);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Baseline `x86_64` target guarantees SSE2 availability.
    unsafe {
        use core::arch::x86_64::*;
        return canon_f32(_mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))));
    }
    #[cfg(target_arch = "aarch64")]
    #[allow(unused_unsafe)]
    // SAFETY: Baseline `aarch64` target guarantees NEON availability.
    unsafe {
        use core::arch::aarch64::*;
        return canon_f32(vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x))));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        return canon_f32(f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x))));
    }
    #[allow(unreachable_code)]
    sqrt_f32_scalar_exact(x)
}

// ============================================================================
// 16-Lane Balanced Pairwise Dot Product Leaves (0-ULP Identical)
// ============================================================================

/// AVX2 16-lane balanced pairwise dot product (`0-ULP` identical to scalar tree).
///
/// # Safety
/// Caller must verify `x86_has_avx2()` is `true` before invoking.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn dot16_pairwise_avx2(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    use core::arch::x86_64::*;
    let p_lo = _mm256_mul_ps(_mm256_loadu_ps(a.as_ptr()), _mm256_loadu_ps(b.as_ptr()));
    let p_hi = _mm256_mul_ps(
        _mm256_loadu_ps(a.as_ptr().add(8)),
        _mm256_loadu_ps(b.as_ptr().add(8)),
    );
    let h1 = _mm256_hadd_ps(p_lo, p_hi);
    let lo128 = _mm256_castps256_ps128(h1);
    let hi128 = _mm256_extractf128_ps(h1, 1);
    let q = _mm_hadd_ps(lo128, hi128);
    let q_hi = _mm_movehl_ps(q, q);
    let s3 = _mm_add_ps(q, q_hi);
    let s3_1 = _mm_shuffle_ps(s3, s3, 1);
    canon_f32(_mm_cvtss_f32(_mm_add_ss(s3, s3_1)))
}

/// SSE2 16-lane balanced pairwise dot product (`0-ULP` identical to scalar tree).
///
/// # Safety
/// Baseline `x86_64` target guarantees SSE2 availability.
#[cfg(target_arch = "x86_64")]
#[inline]
pub unsafe fn dot16_pairwise_sse2(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    use core::arch::x86_64::*;
    let p0 = _mm_mul_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
    let p1 = _mm_mul_ps(_mm_loadu_ps(a.as_ptr().add(4)), _mm_loadu_ps(b.as_ptr().add(4)));
    let p2 = _mm_mul_ps(_mm_loadu_ps(a.as_ptr().add(8)), _mm_loadu_ps(b.as_ptr().add(8)));
    let p3 = _mm_mul_ps(_mm_loadu_ps(a.as_ptr().add(12)), _mm_loadu_ps(b.as_ptr().add(12)));

    let ev01 = _mm_shuffle_ps(p0, p1, 0b10_00_10_00);
    let od01 = _mm_shuffle_ps(p0, p1, 0b11_01_11_01);
    let s1_lo = _mm_add_ps(ev01, od01);

    let ev23 = _mm_shuffle_ps(p2, p3, 0b10_00_10_00);
    let od23 = _mm_shuffle_ps(p2, p3, 0b11_01_11_01);
    let s1_hi = _mm_add_ps(ev23, od23);

    let ev_s2 = _mm_shuffle_ps(s1_lo, s1_hi, 0b10_00_10_00);
    let od_s2 = _mm_shuffle_ps(s1_lo, s1_hi, 0b11_01_11_01);
    let s2 = _mm_add_ps(ev_s2, od_s2);

    let ev_s3 = _mm_shuffle_ps(s2, s2, 0b10_00_10_00);
    let od_s3 = _mm_shuffle_ps(s2, s2, 0b11_01_11_01);
    let s3 = _mm_add_ps(ev_s3, od_s3);
    let s3_1 = _mm_shuffle_ps(s3, s3, 1);
    canon_f32(_mm_cvtss_f32(_mm_add_ss(s3, s3_1)))
}

/// AArch64 NEON 16-lane balanced pairwise dot product (`0-ULP` identical to scalar tree).
///
/// # Safety
/// Baseline `aarch64` target guarantees NEON availability.
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn dot16_pairwise_neon(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    use core::arch::aarch64::*;
    let p0 = vmulq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
    let p1 = vmulq_f32(vld1q_f32(a.as_ptr().add(4)), vld1q_f32(b.as_ptr().add(4)));
    let p2 = vmulq_f32(vld1q_f32(a.as_ptr().add(8)), vld1q_f32(b.as_ptr().add(8)));
    let p3 = vmulq_f32(vld1q_f32(a.as_ptr().add(12)), vld1q_f32(b.as_ptr().add(12)));

    let s1_lo = vpaddq_f32(p0, p1);
    let s1_hi = vpaddq_f32(p2, p3);
    let s2 = vpaddq_f32(s1_lo, s1_hi);
    let s3 = vpaddq_f32(s2, s2);
    let root = vpaddq_f32(s3, s3);
    canon_f32(vgetq_lane_f32::<0>(root))
}

/// WASM32 `simd128` 16-lane balanced pairwise dot product (`0-ULP` identical to scalar tree).
///
/// # Safety
/// Enabled only when compiled with `target_feature = "simd128"`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub unsafe fn dot16_pairwise_wasm_simd128(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    use core::arch::wasm32::*;
    let p0 = f32x4_mul(
        v128_load(a.as_ptr() as *const v128),
        v128_load(b.as_ptr() as *const v128),
    );
    let p1 = f32x4_mul(
        v128_load(a.as_ptr().add(4) as *const v128),
        v128_load(b.as_ptr().add(4) as *const v128),
    );
    let p2 = f32x4_mul(
        v128_load(a.as_ptr().add(8) as *const v128),
        v128_load(b.as_ptr().add(8) as *const v128),
    );
    let p3 = f32x4_mul(
        v128_load(a.as_ptr().add(12) as *const v128),
        v128_load(b.as_ptr().add(12) as *const v128),
    );

    let s1_lo = f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(p0, p1),
        i32x4_shuffle::<1, 3, 5, 7>(p0, p1),
    );
    let s1_hi = f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(p2, p3),
        i32x4_shuffle::<1, 3, 5, 7>(p2, p3),
    );
    let s2 = f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s1_lo, s1_hi),
        i32x4_shuffle::<1, 3, 5, 7>(s1_lo, s1_hi),
    );
    let s3_0 = f32x4_extract_lane::<0>(s2) + f32x4_extract_lane::<1>(s2);
    let s3_1 = f32x4_extract_lane::<2>(s2) + f32x4_extract_lane::<3>(s2);
    canon_f32(s3_0 + s3_1)
}

/// Dispatches 16-lane pairwise dot product according to `force_scalar`.
#[inline]
pub fn dot16_pairwise_dispatch(a: &[f32; 16], b: &[f32; 16], force_scalar: bool) -> f32 {
    if force_scalar {
        return dot16_pairwise_scalar(a, b);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `x86_has_avx2()` gates AVX2; SSE2 is baseline on x86_64; `a`/`b` are `[f32; 16]`.
    unsafe {
        if x86_has_avx2() {
            return dot16_pairwise_avx2(a, b);
        } else {
            return dot16_pairwise_sse2(a, b);
        }
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on AArch64; `a`/`b` are `[f32; 16]`.
    unsafe {
        return dot16_pairwise_neon(a, b);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `a`/`b` are `[f32; 16]`.
    unsafe {
        return dot16_pairwise_wasm_simd128(a, b);
    }
    #[allow(unreachable_code)]
    dot16_pairwise_scalar(a, b)
}

// ============================================================================
// 4-Wide Broadphase SIMD Leaves (0-ULP Parity)
// ============================================================================

/// Computes `dx_i^2 + dy_i^2` for 4 cylinders with exact `0-ULP` parity across SIMD and Scalar.
#[inline]
pub fn dist2_xy_quad_dispatch(dx: &[f32; 4], dy: &[f32; 4], force_scalar: bool) -> [f32; 4] {
    if force_scalar {
        return dist2_xy_quad_scalar(dx, dy);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline on x86_64; `dx`, `dy`, `out` are `[f32; 4]`.
    unsafe {
        use core::arch::x86_64::*;
        let vx = _mm_loadu_ps(dx.as_ptr());
        let vy = _mm_loadu_ps(dy.as_ptr());
        let sum = _mm_add_ps(_mm_mul_ps(vx, vx), _mm_mul_ps(vy, vy));
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), sum);
        return [
            canon_f32(out[0]),
            canon_f32(out[1]),
            canon_f32(out[2]),
            canon_f32(out[3]),
        ];
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on AArch64; `dx`, `dy`, `out` are `[f32; 4]`.
    unsafe {
        use core::arch::aarch64::*;
        let vx = vld1q_f32(dx.as_ptr());
        let vy = vld1q_f32(dy.as_ptr());
        let sum = vaddq_f32(vmulq_f32(vx, vx), vmulq_f32(vy, vy));
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), sum);
        return [
            canon_f32(out[0]),
            canon_f32(out[1]),
            canon_f32(out[2]),
            canon_f32(out[3]),
        ];
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `dx`, `dy`, `out` are `[f32; 4]`.
    unsafe {
        use core::arch::wasm32::*;
        let vx = v128_load(dx.as_ptr() as *const v128);
        let vy = v128_load(dy.as_ptr() as *const v128);
        let sum = f32x4_add(f32x4_mul(vx, vx), f32x4_mul(vy, vy));
        let mut out = [0.0f32; 4];
        v128_store(out.as_mut_ptr() as *mut v128, sum);
        return [
            canon_f32(out[0]),
            canon_f32(out[1]),
            canon_f32(out[2]),
            canon_f32(out[3]),
        ];
    }
    #[allow(unreachable_code)]
    dist2_xy_quad_scalar(dx, dy)
}

/// 4-wide SIMD / Scalar swept cylinder test returning a 4-bit lane hit mask (`(dx_i^2 + dy_i^2) <= r2_i`)
/// with strict `0-ULP` parity across `x86_64`, `AArch64 NEON`, `WASM32 +simd128`, and `Scalar`.
#[inline]
pub fn sweep_cylinders_quad_mask(
    dx: &[f32; 4],
    dy: &[f32; 4],
    r2: &[f32; 4],
    force_scalar: bool,
) -> u8 {
    if force_scalar {
        let mut mask = 0u8;
        for i in 0..4 {
            let d2 = canon_f32(dx[i] * dx[i] + dy[i] * dy[i]);
            if d2 <= r2[i] {
                mask |= 1u8 << i;
            }
        }
        return mask;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline on x86_64; `dx`, `dy`, `r2` are `[f32; 4]`.
    unsafe {
        use core::arch::x86_64::*;
        let vx = _mm_loadu_ps(dx.as_ptr());
        let vy = _mm_loadu_ps(dy.as_ptr());
        let vr2 = _mm_loadu_ps(r2.as_ptr());
        let d2 = _mm_add_ps(_mm_mul_ps(vx, vx), _mm_mul_ps(vy, vy));
        let cmp = _mm_cmple_ps(d2, vr2);
        return (_mm_movemask_ps(cmp) as u8) & 0x0F;
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on AArch64; `dx`, `dy`, `r2` are `[f32; 4]`.
    unsafe {
        use core::arch::aarch64::*;
        let vx = vld1q_f32(dx.as_ptr());
        let vy = vld1q_f32(dy.as_ptr());
        let vr2 = vld1q_f32(r2.as_ptr());
        let d2 = vaddq_f32(vmulq_f32(vx, vx), vmulq_f32(vy, vy));
        let cmp = vcleq_f32(d2, vr2);
        let b0 = (vgetq_lane_u32::<0>(cmp) & 1) as u8;
        let b1 = (vgetq_lane_u32::<1>(cmp) & 1) as u8;
        let b2 = (vgetq_lane_u32::<2>(cmp) & 1) as u8;
        let b3 = (vgetq_lane_u32::<3>(cmp) & 1) as u8;
        return b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `dx`, `dy`, `r2` are `[f32; 4]`.
    unsafe {
        use core::arch::wasm32::*;
        let vx = v128_load(dx.as_ptr() as *const v128);
        let vy = v128_load(dy.as_ptr() as *const v128);
        let vr2 = v128_load(r2.as_ptr() as *const v128);
        let d2 = f32x4_add(f32x4_mul(vx, vx), f32x4_mul(vy, vy));
        let cmp = f32x4_le(d2, vr2);
        return i32x4_bitmask(cmp) & 0x0F;
    }
    #[allow(unreachable_code)]
    {
        let mut mask = 0u8;
        for i in 0..4 {
            let d2 = canon_f32(dx[i] * dx[i] + dy[i] * dy[i]);
            if d2 <= r2[i] {
                mask |= 1u8 << i;
            }
        }
        mask
    }
}

/// 4-wide SIMD / Scalar horizontal distance-squared broadphase helper (`0-ULP` identical across
/// `x86_64`, `AArch64 NEON`, `WASM32 +simd128`, and `Scalar`).
#[inline]
pub fn pvs_horiz_dist2_quad(
    tx: &[f32; 4],
    ty: &[f32; 4],
    ox: f32,
    oy: f32,
    force_scalar: bool,
) -> [f32; 4] {
    if force_scalar {
        let dx0 = tx[0] - ox;
        let dy0 = ty[0] - oy;
        let dx1 = tx[1] - ox;
        let dy1 = ty[1] - oy;
        let dx2 = tx[2] - ox;
        let dy2 = ty[2] - oy;
        let dx3 = tx[3] - ox;
        let dy3 = ty[3] - oy;
        return [
            canon_f32(dx0 * dx0 + dy0 * dy0),
            canon_f32(dx1 * dx1 + dy1 * dy1),
            canon_f32(dx2 * dx2 + dy2 * dy2),
            canon_f32(dx3 * dx3 + dy3 * dy3),
        ];
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline on x86_64; `tx`, `ty`, `out` are `[f32; 4]`.
    unsafe {
        use core::arch::x86_64::*;
        let vx = _mm_sub_ps(_mm_loadu_ps(tx.as_ptr()), _mm_set1_ps(ox));
        let vy = _mm_sub_ps(_mm_loadu_ps(ty.as_ptr()), _mm_set1_ps(oy));
        let sum = _mm_add_ps(_mm_mul_ps(vx, vx), _mm_mul_ps(vy, vy));
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), sum);
        return [
            canon_f32(out[0]),
            canon_f32(out[1]),
            canon_f32(out[2]),
            canon_f32(out[3]),
        ];
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on AArch64; `tx`, `ty`, `out` are `[f32; 4]`.
    unsafe {
        use core::arch::aarch64::*;
        let vx = vsubq_f32(vld1q_f32(tx.as_ptr()), vdupq_n_f32(ox));
        let vy = vsubq_f32(vld1q_f32(ty.as_ptr()), vdupq_n_f32(oy));
        let sum = vaddq_f32(vmulq_f32(vx, vx), vmulq_f32(vy, vy));
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), sum);
        return [
            canon_f32(out[0]),
            canon_f32(out[1]),
            canon_f32(out[2]),
            canon_f32(out[3]),
        ];
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `tx`, `ty`, `out` are `[f32; 4]`.
    unsafe {
        use core::arch::wasm32::*;
        let vx = f32x4_sub(v128_load(tx.as_ptr() as *const v128), f32x4_splat(ox));
        let vy = f32x4_sub(v128_load(ty.as_ptr() as *const v128), f32x4_splat(oy));
        let sum = f32x4_add(f32x4_mul(vx, vx), f32x4_mul(vy, vy));
        let mut out = [0.0f32; 4];
        v128_store(out.as_mut_ptr() as *mut v128, sum);
        return [
            canon_f32(out[0]),
            canon_f32(out[1]),
            canon_f32(out[2]),
            canon_f32(out[3]),
        ];
    }
    #[allow(unreachable_code)]
    {
        let dx0 = tx[0] - ox;
        let dy0 = ty[0] - oy;
        let dx1 = tx[1] - ox;
        let dy1 = ty[1] - oy;
        let dx2 = tx[2] - ox;
        let dy2 = ty[2] - oy;
        let dx3 = tx[3] - ox;
        let dy3 = ty[3] - oy;
        [
            canon_f32(dx0 * dx0 + dy0 * dy0),
            canon_f32(dx1 * dx1 + dy1 * dy1),
            canon_f32(dx2 * dx2 + dy2 * dy2),
            canon_f32(dx3 * dx3 + dy3 * dy3),
        ]
    }
}
