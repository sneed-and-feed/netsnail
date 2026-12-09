//! `kf_wasm_bridge`: Zero-dependency `#![no_std]` Rust C-ABI + zero-import `WASM32`
//! failure-set classifier & intermittent-KF Monte Carlo accelerator bridge (`CC0-1.0`).
//!
//! Compiles to both:
//! - Native shared library (`kf_wasm_bridge.dll` / `.so` / `.dylib`) for Python `ctypes` / C99.
//! - Zero-import `wasm32-unknown-unknown` binary (`kf_wasm_bridge.wasm`) for live browser
//!   execution in `KF-Classification-Application/showcase/index.html` and Node.js.

#![cfg_attr(not(any(feature = "std", test)), no_std)]

#[cfg(any(feature = "std", test))]
extern crate std;

pub mod classifier;
pub mod math64;
pub mod mc;
pub mod ziggurat;

use core::cell::UnsafeCell;

pub use classifier::{
    analyse_curve, class_name_code, classify_curve, dsigma2_dg, eval_builtin_df, eval_builtin_f,
    g_star, sigma2, CurveSpec, KfAnalysisResult, KfClassifyResult, KfPiece, KfTurnPoint,
    DEFAULT_GRID_HI, DEFAULT_GRID_LO, DEFAULT_LIM_HI, DEFAULT_LIM_LO, DEFAULT_PPD,
    KF_APPROACH_ABOVE, KF_APPROACH_BELOW, KF_APPROACH_NA_INF, KF_CLASS_ALL, KF_CLASS_EMPTY,
    KF_CLASS_LOWER_RAY, KF_CLASS_MIXED, KF_CLASS_MULTI_WINDOW, KF_CLASS_TWO_RAYS,
    KF_CLASS_UPPER_RAY, KF_CLASS_WINDOW, KF_SWEEP_COUPLING, KF_SWEEP_EXP, KF_SWEEP_HILL,
    KF_SWEEP_PRECISION, KF_SWEEP_PRIOR, KF_SWEEP_TANH, KF_TURN_MAX, KF_TURN_MIN, MAX_COMPONENTS,
    MAX_CRITICAL, MAX_PIECES, MAX_TURNS,
};
pub use mc::{
    mare_censi_1d, mare_sinopoli_2x2, mc_censi_1d, mc_sinopoli_2x2, KfCensi1dResult, KfMareResult,
    KfSinopoli2x2Result,
};

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler")
))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("brk #1", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::unreachable();
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler"),
    not(windows),
    not(target_arch = "wasm32")
))]
#[export_name = "rust_eh_personality"]
pub extern "C" fn kf_bridge_eh_personality() {}

// ============================================================================
// Static .bss Result Buffers for Zero-Import WASM32 JS Interop
// ============================================================================

#[repr(C, align(8))]
struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}

static WASM_ANALYSIS_BUF: SyncCell<KfAnalysisResult> = SyncCell(UnsafeCell::new(KfAnalysisResult {
    l_minus: 0.0,
    l_plus: 0.0,
    approach_minus: 0,
    approach_plus: 0,
    limit_check_lo: 0,
    limit_check_hi: 0,
    num_turns: 0,
    num_pieces: 0,
    num_critical: 0,
    _pad: 0,
    turns: [KfTurnPoint {
        x: 0.0,
        theta: 0.0,
        value: 0.0,
        kind: 0,
        _pad: 0,
    }; MAX_TURNS],
    pieces: [KfPiece {
        lo: 0.0,
        hi: 0.0,
        a: 0.0,
        b: 0.0,
        dir: 0,
        _pad: 0,
    }; MAX_PIECES],
    critical_values: [0.0; MAX_CRITICAL],
}));

static WASM_CLASSIFY_BUF: SyncCell<KfClassifyResult> = SyncCell(UnsafeCell::new(KfClassifyResult {
    class_code: 0,
    is_all: 0,
    ell: 0,
    u: 0,
    k: 0,
    num_components: 0,
    comp_lo: [0.0; MAX_COMPONENTS],
    comp_hi: [0.0; MAX_COMPONENTS],
    analysis: KfAnalysisResult {
        l_minus: 0.0,
        l_plus: 0.0,
        approach_minus: 0,
        approach_plus: 0,
        limit_check_lo: 0,
        limit_check_hi: 0,
        num_turns: 0,
        num_pieces: 0,
        num_critical: 0,
        _pad: 0,
        turns: [KfTurnPoint {
            x: 0.0,
            theta: 0.0,
            value: 0.0,
            kind: 0,
            _pad: 0,
        }; MAX_TURNS],
        pieces: [KfPiece {
            lo: 0.0,
            hi: 0.0,
            a: 0.0,
            b: 0.0,
            dir: 0,
            _pad: 0,
        }; MAX_PIECES],
        critical_values: [0.0; MAX_CRITICAL],
    },
}));

static WASM_SINOPOLI_BUF: SyncCell<KfSinopoli2x2Result> =
    SyncCell(UnsafeCell::new(KfSinopoli2x2Result {
        late_window_mean_trace: 0.0,
        frac_above_cap_final: 0.0,
        final_mean_trace: 0.0,
        checkpoints_mean_trace: [0.0; 4],
        checkpoints_t: [0; 4],
        t_steps: 0,
        ntraj: 0,
    }));

static WASM_CENSI_BUF: SyncCell<KfCensi1dResult> = SyncCell(UnsafeCell::new(KfCensi1dResult {
    mean_abs_late: 0.0,
    mean_sq_late: 0.0,
    mean_abs_last_quarter: 0.0,
    mean_sq_last_quarter: 0.0,
    mean_p_end: 0.0,
    t_steps: 0,
    ntraj: 0,
}));

static WASM_MARE_BUF: SyncCell<KfMareResult> = SyncCell(UnsafeCell::new(KfMareResult {
    trace_or_value: 0.0,
    p00: 0.0,
    p01: 0.0,
    p11: 0.0,
    iterations: 0,
    converged: 0,
    exceeded_cap: 0,
    _pad: 0,
}));

// Compile-time ABI layout verification
const _: () = {
    assert!(core::mem::size_of::<KfTurnPoint>() == 32);
    assert!(core::mem::size_of::<KfPiece>() == 40);
    assert!(core::mem::size_of::<KfAnalysisResult>() == 1_384);
    assert!(core::mem::size_of::<KfClassifyResult>() == 1_664);
    assert!(core::mem::size_of::<KfSinopoli2x2Result>() == 80);
    assert!(core::mem::size_of::<KfCensi1dResult>() == 48);
    assert!(core::mem::size_of::<KfMareResult>() == 48);
};

// ============================================================================
// C-ABI & WASM32 Exports: Scalar OU Primitives & Sweeps
// ============================================================================

#[no_mangle]
pub extern "C" fn kf_sigma2(g: f64, pi: f64, lam: f64, sig: f64) -> f64 {
    sigma2(g, pi, lam, sig)
}

#[no_mangle]
pub extern "C" fn kf_dsigma2_dG(g: f64, pi: f64, lam: f64, sig: f64) -> f64 {
    dsigma2_dg(g, pi, lam, sig)
}

#[no_mangle]
pub extern "C" fn kf_g_star(pi: f64, lam: f64, sig: f64) -> f64 {
    g_star(pi, lam, sig)
}

#[no_mangle]
pub extern "C" fn kf_sweep_eval_f(
    sweep_id: u32,
    theta: f64,
    p1: f64,
    p2: f64,
    lam: f64,
    sig: f64,
) -> f64 {
    eval_builtin_f(sweep_id, theta, p1, p2, lam, sig)
}

#[no_mangle]
pub extern "C" fn kf_sweep_eval_df(
    sweep_id: u32,
    theta: f64,
    p1: f64,
    p2: f64,
    lam: f64,
    sig: f64,
) -> f64 {
    eval_builtin_df(sweep_id, theta, p1, p2, lam, sig)
}

#[no_mangle]
pub extern "C" fn kf_class_name_code(ell: u32, u: u32, k: u32, is_all: u32) -> u32 {
    class_name_code(ell, u, k, is_all)
}

// ============================================================================
// C-ABI & WASM32 Exports: Failure-Set Analysis & Classification
// ============================================================================

/// Extracts full finite signature (`L_minus`, `L_plus`, `turns`, `pieces`, `critical_values`)
/// for built-in sweep `sweep_id in 0..=5`.
///
/// # Safety
/// `out` must be a valid aligned writable pointer to `KfAnalysisResult`.
#[no_mangle]
pub unsafe extern "C" fn kf_analyse_sweep(
    sweep_id: u32,
    p1: f64,
    p2: f64,
    lam: f64,
    sig: f64,
    grid_lo: f64,
    grid_hi: f64,
    ppd: u32,
    lim_lo: f64,
    lim_hi: f64,
    out: *mut KfAnalysisResult,
) -> i32 {
    if out.is_null()
        || !out.is_aligned()
        || sweep_id > KF_SWEEP_PRECISION
        || !p1.is_finite()
        || !p2.is_finite()
        || !lam.is_finite()
        || !sig.is_finite()
        || !grid_lo.is_finite()
        || !grid_hi.is_finite()
        || !lim_lo.is_finite()
        || !lim_hi.is_finite()
        || grid_hi <= grid_lo
        || lim_hi <= lim_lo
    {
        return -1;
    }
    let spec = CurveSpec::Builtin {
        sweep_id,
        p1,
        p2,
        lam,
        sig,
    };
    let analysis = analyse_curve(&spec, grid_lo, grid_hi, ppd, lim_lo, lim_hi);
    let rc = if analysis.l_minus.is_nan() || analysis.l_plus.is_nan() {
        -2
    } else {
        0
    };
    *out = analysis;
    rc
}

/// Runs full analysis + Theorem 2.2 failure-set classification at tolerance `r2` for built-in
/// sweep `sweep_id in 0..=5` using standard defaults (`grid=[-60,60], ppd=40, lim=[-250,250]`).
///
/// # Safety
/// `out` must be a valid aligned writable pointer to `KfClassifyResult`.
#[no_mangle]
pub unsafe extern "C" fn kf_classify_sweep(
    sweep_id: u32,
    p1: f64,
    p2: f64,
    lam: f64,
    sig: f64,
    r2: f64,
    out: *mut KfClassifyResult,
) -> i32 {
    if out.is_null()
        || !out.is_aligned()
        || sweep_id > KF_SWEEP_PRECISION
        || !p1.is_finite()
        || !p2.is_finite()
        || !lam.is_finite()
        || !sig.is_finite()
        || !r2.is_finite()
    {
        return -1;
    }
    let spec = CurveSpec::Builtin {
        sweep_id,
        p1,
        p2,
        lam,
        sig,
    };
    let analysis = analyse_curve(
        &spec,
        DEFAULT_GRID_LO,
        DEFAULT_GRID_HI,
        DEFAULT_PPD,
        DEFAULT_LIM_LO,
        DEFAULT_LIM_HI,
    );
    let res = classify_curve(&spec, &analysis, r2);
    let rc = if res.analysis.l_minus.is_nan() || res.analysis.l_plus.is_nan() {
        -2
    } else {
        0
    };
    *out = res;
    rc
}

/// Classifies the parameterized narrow-window witness curve
/// `f(10^x) = base + sigmoid_amp / (1 + exp(-sigmoid_rate * x)) + bump_amp * exp(-((x - bump_center_x)/bump_width_x)^2)`
/// proving zero `PPD = 40` missed-window blind spot.
///
/// # Safety
/// `out` must be a valid aligned writable pointer to `KfClassifyResult`.
#[no_mangle]
pub unsafe extern "C" fn kf_classify_narrow_witness(
    base: f64,
    sigmoid_amp: f64,
    sigmoid_rate: f64,
    bump_amp: f64,
    bump_center_x: f64,
    bump_width_x: f64,
    r2: f64,
    out: *mut KfClassifyResult,
) -> i32 {
    if out.is_null()
        || !out.is_aligned()
        || !base.is_finite()
        || !sigmoid_amp.is_finite()
        || !sigmoid_rate.is_finite()
        || !bump_amp.is_finite()
        || !bump_center_x.is_finite()
        || !bump_width_x.is_finite()
        || bump_width_x <= 0.0
        || !r2.is_finite()
    {
        return -1;
    }
    let spec = CurveSpec::NarrowWitness {
        base,
        sigmoid_amp,
        sigmoid_rate,
        bump_amp,
        bump_center_x,
        bump_width_x,
    };
    let analysis = analyse_curve(
        &spec,
        DEFAULT_GRID_LO,
        DEFAULT_GRID_HI,
        DEFAULT_PPD,
        DEFAULT_LIM_LO,
        DEFAULT_LIM_HI,
    );
    let res = classify_curve(&spec, &analysis, r2);
    let rc = if res.analysis.l_minus.is_nan() || res.analysis.l_plus.is_nan() {
        -2
    } else {
        0
    };
    *out = res;
    rc
}

// ============================================================================
// C-ABI & WASM32 Exports: Monte Carlo & MARE Accelerators
// ============================================================================

/// Register-resident Monte Carlo replacement for `mo_sinopoli2008.mc_probe`.
///
/// # Safety
/// `out` must be a valid aligned writable pointer to `KfSinopoli2x2Result`.
#[no_mangle]
pub unsafe extern "C" fn kf_mc_sinopoli_2x2(
    c00: f64,
    c01: f64,
    c10: f64,
    c11: f64,
    p: f64,
    t_steps: u32,
    ntraj: u32,
    seed: u64,
    cap: f64,
    out: *mut KfSinopoli2x2Result,
) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return -1;
    }
    match mc_sinopoli_2x2(c00, c01, c10, c11, p, t_steps, ntraj, seed, cap) {
        Ok(res) => {
            *out = res;
            0
        }
        Err(rc) => rc,
    }
}

/// Exact deterministic 2x2 matrix MARE fixed point iteration (`mo_sinopoli2008.mare_fixed_point_mat`).
///
/// # Safety
/// `out` must be a valid aligned writable pointer to `KfMareResult`.
#[no_mangle]
pub unsafe extern "C" fn kf_mare_sinopoli_2x2(
    c00: f64,
    c01: f64,
    c10: f64,
    c11: f64,
    p: f64,
    tol: f64,
    max_iter: u32,
    cap: f64,
    out: *mut KfMareResult,
) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return -1;
    }
    match mare_sinopoli_2x2(c00, c01, c10, c11, p, tol, max_iter, cap) {
        Ok(res) => {
            *out = res;
            0
        }
        Err(rc) => rc,
    }
}

/// Register-resident Monte Carlo error replacement for `censi2009.mc_error_run`.
///
/// # Safety
/// `out` must be a valid aligned writable pointer to `KfCensi1dResult`.
#[no_mangle]
pub unsafe extern "C" fn kf_mc_censi_1d(
    gamma_bar: f64,
    a: f64,
    q: f64,
    r: f64,
    t_steps: u32,
    ntraj: u32,
    seed: u64,
    out: *mut KfCensi1dResult,
) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return -1;
    }
    match mc_censi_1d(gamma_bar, a, q, r, t_steps, ntraj, seed) {
        Ok(res) => {
            *out = res;
            0
        }
        Err(rc) => rc,
    }
}

/// Exact deterministic scalar MARE fixed point iteration (`censi2009.mare_fixed_point`).
///
/// # Safety
/// `out` must be a valid aligned writable pointer to `KfMareResult`.
#[no_mangle]
pub unsafe extern "C" fn kf_mare_censi_1d(
    gamma_bar: f64,
    a: f64,
    q: f64,
    r: f64,
    tol: f64,
    max_iter: u32,
    cap: f64,
    out: *mut KfMareResult,
) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return -1;
    }
    match mare_censi_1d(gamma_bar, a, q, r, tol, max_iter, cap) {
        Ok(res) => {
            *out = res;
            0
        }
        Err(rc) => rc,
    }
}

// ============================================================================
// Zero-Alloc WASM32 Static Bridge Buffer Accessors
// ============================================================================

#[no_mangle]
pub extern "C" fn kf_wasm_analysis_buf() -> *mut KfAnalysisResult {
    WASM_ANALYSIS_BUF.0.get()
}

#[no_mangle]
pub extern "C" fn kf_wasm_classify_buf() -> *mut KfClassifyResult {
    WASM_CLASSIFY_BUF.0.get()
}

#[no_mangle]
pub extern "C" fn kf_wasm_sinopoli_buf() -> *mut KfSinopoli2x2Result {
    WASM_SINOPOLI_BUF.0.get()
}

#[no_mangle]
pub extern "C" fn kf_wasm_censi_buf() -> *mut KfCensi1dResult {
    WASM_CENSI_BUF.0.get()
}

#[no_mangle]
pub extern "C" fn kf_wasm_mare_buf() -> *mut KfMareResult {
    WASM_MARE_BUF.0.get()
}

// ============================================================================
// Unit Tests (Primitives, All 6 Sweeps, Pi=1e80, Narrow Window, MARE & MC)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_primitives_and_pi_1e80() {
        assert!((kf_sigma2(0.5, 1.0, 1.0, 0.01) - 0.09).abs() < 1e-14);
        assert!((kf_dsigma2_dG(0.5, 1.0, 1.0, 0.01) - 0.2733333333333333).abs() < 1e-14);
        let gs = kf_g_star(60.0, 1.0, 0.01);
        assert!((gs - 0.48323969741913264).abs() < 1e-13);
        assert!((kf_sigma2(gs, 60.0, 1.0, 0.01) - gs / 60.0).abs() < 1e-14);

        let gs80 = kf_g_star(1.0e80, 1.0, 0.01);
        assert!(((gs80 - 1.414213562373095e39) / 1.414213562373095e39).abs() < 1e-13);
    }

    #[test]
    fn test_prop43_prop45_and_all_six_sweeps() {
        let mut res = KfClassifyResult::default();
        // Proposition 4.3 P2 (Pi=60): R2=0.008610330811826106 -> two rays
        unsafe {
            assert_eq!(
                kf_classify_sweep(KF_SWEEP_PRIOR, 60.0, 1.0, 1.0, 0.01, 0.008610330811826106, &mut res),
                0
            );
        }
        assert_eq!(res.class_code, KF_CLASS_TWO_RAYS);
        assert_eq!(res.num_components, 2);
        assert!((res.comp_hi[0] - 1.0800284885046252).abs() < 1e-9);
        assert!((res.comp_lo[1] - 2.3797296298442108).abs() < 1e-9);
        assert_eq!(res.analysis.num_turns, 1);
        assert!((res.analysis.turns[0].x - 1.8072777905187851).abs() < 1e-9);

        // Proposition 4.5 coupling sweep (Pi=1, Pi0=1) -> L_plus = inf, turning point min
        unsafe {
            assert_eq!(kf_classify_sweep(KF_SWEEP_COUPLING, 1.0, 1.0, 1.0, 0.01, 0.00998, &mut res), 0);
        }
        assert!(res.analysis.l_plus.is_infinite());
        assert_eq!(res.class_code, KF_CLASS_TWO_RAYS);
    }

    #[test]
    fn test_prop58_kappa2_precision_onset_and_nan_failsafe() {
        let mut res = KfClassifyResult::default();

        // Proposition 5.8 exact window-onset boundary kappa = c / (F * Pi0) = 2:
        // Pi0 = 50.0, c = 1.0, lam = 1.0, sig = 0.01 (F = 0.01, H = 0.005).
        // Strictly decreasing on (0, inf) with 0 turning points, approaching L_- = F from below.
        unsafe {
            assert_eq!(
                kf_classify_sweep(KF_SWEEP_PRECISION, 50.0, 1.0, 1.0, 0.01, 0.01, &mut res),
                0
            );
        }
        assert_eq!(res.analysis.num_turns, 0);
        assert_eq!(res.analysis.num_pieces, 1);
        assert_eq!(res.analysis.pieces[0].dir, -1);
        assert!((res.analysis.l_minus - 0.01).abs() < 1e-15);
        assert!((res.analysis.l_plus - 0.005).abs() < 1e-15);
        assert_eq!(res.analysis.approach_minus, KF_APPROACH_BELOW);
        assert_eq!(res.analysis.approach_plus, KF_APPROACH_ABOVE);
        assert_eq!(res.class_code, KF_CLASS_EMPTY);
        assert_eq!(res.is_all, 0);
        assert_eq!(res.num_components, 0);

        // Interior tolerance R2 = 0.0075 in (H, F) -> lower ray with exact crossing
        // p^2 - 75*p - 1250 = 0 => p = (75 + 25*sqrt(17)) / 2
        unsafe {
            assert_eq!(
                kf_classify_sweep(KF_SWEEP_PRECISION, 50.0, 1.0, 1.0, 0.01, 0.0075, &mut res),
                0
            );
        }
        assert_eq!(res.analysis.num_turns, 0);
        assert_eq!(res.analysis.approach_minus, KF_APPROACH_BELOW);
        assert_eq!(res.class_code, KF_CLASS_LOWER_RAY);
        assert_eq!(res.ell, 1);
        assert_eq!(res.u, 0);
        assert_eq!(res.k, 0);
        assert_eq!(res.num_components, 1);
        let exact_p = 0.5 * (75.0 + 25.0 * (17.0_f64).sqrt());
        assert!((res.comp_hi[0] - exact_p.log10()).abs() < 1e-12);

        // Floor tolerance R2 = H = 0.005 (approached from above) -> All
        unsafe {
            assert_eq!(
                kf_classify_sweep(KF_SWEEP_PRECISION, 50.0, 1.0, 1.0, 0.01, 0.005, &mut res),
                0
            );
        }
        assert_eq!(res.analysis.num_turns, 0);
        assert_eq!(res.analysis.approach_minus, KF_APPROACH_BELOW);
        assert_eq!(res.class_code, KF_CLASS_ALL);
        assert_eq!(res.is_all, 1);

        // Derivative remains strictly negative (never positive) across small p
        for &exp in &[-60.0_f64, -30.0, -15.0, -6.0, 0.0, 2.0] {
            let p = 10.0_f64.powf(exp);
            let df = kf_sweep_eval_df(KF_SWEEP_PRECISION, p, 50.0, 1.0, 1.0, 0.01);
            assert!(df < 0.0, "expected df < 0 at 10^{exp}, got {df:e}");
        }

        // NaN curve handling: preserve NaN in L_minus/L_plus and fail-safe rather than returning All
        let nan_spec = CurveSpec::Builtin {
            sweep_id: 99,
            p1: 1.0,
            p2: 1.0,
            lam: 1.0,
            sig: 0.01,
        };
        let nan_analysis = analyse_curve(
            &nan_spec,
            DEFAULT_GRID_LO,
            DEFAULT_GRID_HI,
            DEFAULT_PPD,
            DEFAULT_LIM_LO,
            DEFAULT_LIM_HI,
        );
        assert!(nan_analysis.l_minus.is_nan());
        assert!(nan_analysis.l_plus.is_nan());
        assert_eq!(nan_analysis.limit_check_lo, 0);
        assert_eq!(nan_analysis.limit_check_hi, 0);
        assert_eq!(nan_analysis.approach_minus, KF_APPROACH_NA_INF);
        assert_eq!(nan_analysis.approach_plus, KF_APPROACH_NA_INF);
        let nan_cls = classify_curve(&nan_spec, &nan_analysis, 0.005);
        assert!(nan_cls.analysis.l_minus.is_nan());
        assert_eq!(nan_cls.is_all, 0);
        assert_eq!(nan_cls.class_code, KF_CLASS_EMPTY);
        assert_eq!(nan_cls.num_components, 0);

        // Degenerate Pi = 0 in prior_sweep yields NaN limit -> C-ABI returns -2 and never classifies as All
        let mut deg_res = KfClassifyResult::default();
        unsafe {
            assert_eq!(
                kf_classify_sweep(KF_SWEEP_PRIOR, 0.0, 1.0, 1.0, 0.01, 0.005, &mut deg_res),
                -2
            );
        }
        assert!(deg_res.analysis.l_minus.is_nan());
        assert_eq!(deg_res.is_all, 0);
        assert_eq!(deg_res.class_code, KF_CLASS_EMPTY);
    }

    #[test]
    fn test_regression_pi1e80_and_narrow_window_witness() {
        let mut res = KfClassifyResult::default();

        // hill_sweep(1e80), R2 = 0.008 -> upper ray crossing at 80.23856062735983
        unsafe {
            assert_eq!(kf_classify_sweep(KF_SWEEP_HILL, 1.0e80, 1.0, 1.0, 0.01, 0.008, &mut res), 0);
        }
        assert_eq!(res.class_code, KF_CLASS_UPPER_RAY);
        assert_eq!(res.analysis.approach_minus, KF_APPROACH_ABOVE);
        assert_eq!(res.analysis.approach_plus, KF_APPROACH_BELOW);
        assert!((res.comp_lo[0] - 80.23856062735983).abs() < 1e-9);

        // tanh_sweep(1e80), R2 = 0.006 -> upper ray crossing at 80.09435576817286
        unsafe {
            assert_eq!(kf_classify_sweep(KF_SWEEP_TANH, 1.0e80, 1.0, 1.0, 0.01, 0.006, &mut res), 0);
        }
        assert_eq!(res.class_code, KF_CLASS_UPPER_RAY);
        assert!((res.comp_lo[0] - 80.09435576817286).abs() < 1e-9);

        // exp_sweep(1e80), R2 = 0.006 -> upper ray crossing at 79.95915554743108
        unsafe {
            assert_eq!(kf_classify_sweep(KF_SWEEP_EXP, 1.0e80, 1.0, 1.0, 0.01, 0.006, &mut res), 0);
        }
        assert_eq!(res.class_code, KF_CLASS_UPPER_RAY);
        assert!((res.comp_lo[0] - 79.95915554743108).abs() < 1e-9);

        // Narrow-window witness (PPD=40 blind spot regression) -> window (0, 0, 1)
        unsafe {
            assert_eq!(
                kf_classify_narrow_witness(0.005, 0.005, 0.5, 0.02, 0.0125, 0.003, 0.015, &mut res),
                0
            );
        }
        assert_eq!(res.class_code, KF_CLASS_WINDOW);
        assert_eq!(res.analysis.num_turns, 2);
        assert!((res.analysis.turns[0].x - 0.012500140623626994).abs() < 1e-9);
        assert!((res.analysis.turns[1].x - 0.022528660579550018).abs() < 1e-9);
        assert!((res.comp_lo[0] - 0.00952769250055847).abs() < 1e-9);
        assert!((res.comp_hi[0] - 0.015473058274071905).abs() < 1e-9);
    }

    #[test]
    fn test_mo_sinopoli2008_and_censi2009_mare_and_mc() {
        // 1. Exact MARE checks matching kf_reference_vectors.json
        let mut m = KfMareResult::default();
        unsafe {
            assert_eq!(kf_mare_sinopoli_2x2(1.0, 1.0, 1.0, 1.0, 0.96, 1e-11, 20_000, 1e13, &mut m), 0);
        }
        assert_eq!(m.converged, 1);
        assert!((m.trace_or_value - 30.309478468535662).abs() < 1e-9);

        unsafe {
            assert_eq!(kf_mare_sinopoli_2x2(1.0, 1.0, 1.0, 1.0, 0.90, 1e-11, 20_000, 1e13, &mut m), 0);
        }
        assert_eq!(m.converged, 0);
        assert_eq!(m.exceeded_cap, 1);

        unsafe {
            assert_eq!(kf_mare_sinopoli_2x2(1.0, 0.0, 0.0, 1.0, 0.80, 1e-11, 20_000, 1e13, &mut m), 0);
        }
        assert_eq!(m.converged, 1);
        assert!((m.trace_or_value - 40.493901530535084).abs() < 1e-9);

        // Censi 2009 MARE: gamma=0.8 converges to 20.246950765878424; gamma=0.6 diverges
        unsafe {
            assert_eq!(kf_mare_censi_1d(0.8, 2.0, 1.0, 1.0, 1e-12, 50_000, 1e12, &mut m), 0);
        }
        assert_eq!(m.converged, 1);
        assert!((m.trace_or_value - 20.246950765878424).abs() < 1e-9);

        // 2. Mo & Sinopoli MC contrast at p = 0.85 (counterexample diverges vs control settles)
        let mut s_ce = KfSinopoli2x2Result::default();
        let mut s_ctl = KfSinopoli2x2Result::default();
        unsafe {
            assert_eq!(kf_mc_sinopoli_2x2(1.0, 1.0, 1.0, 1.0, 0.85, 600, 400, 7, 1e6, &mut s_ce), 0);
            assert_eq!(kf_mc_sinopoli_2x2(1.0, 0.0, 0.0, 1.0, 0.85, 600, 400, 7, 1e6, &mut s_ctl), 0);
        }
        assert!(s_ce.late_window_mean_trace > 10.0 * s_ctl.late_window_mean_trace);

        // 3. Censi 2009 MC moment split at gamma=0.6 vs gamma=0.9
        let mut c06 = KfCensi1dResult::default();
        let mut c09 = KfCensi1dResult::default();
        unsafe {
            assert_eq!(kf_mc_censi_1d(0.6, 2.0, 1.0, 1.0, 2000, 500, 20241205, &mut c06), 0);
            assert_eq!(kf_mc_censi_1d(0.9, 2.0, 1.0, 1.0, 2000, 500, 20241205, &mut c09), 0);
        }
        assert!(c06.mean_abs_late > 1.8 && c06.mean_abs_late < 3.5);
        assert!(c06.mean_sq_late > 50.0 * c09.mean_sq_late);
    }
}
