//! Full `#![no_std]` `#![forbid(unsafe_code)]` Rust + WASM32 port of Holder (2026)
//! scalar stationary linear OU / Kalman filter failure-set topology classifier (`kfclass`).
//!
//! Includes:
//! - Exact primitives: `sigma2`, `dsigma2_dG`, `g_star`
//! - All 6 canonical gain sweeps (`prior`, `coupling`, `tanh`, `exp`, `hill`, `precision`)
//!   with overflow-free evaluation at extreme precisions (e.g. `Pi = 1e80`)
//! - Parameterized narrow-window witness sweep (`KF_SWEEP_WITNESS`)
//! - Adaptive multi-scale grid + subdivision turning-point discovery + Brent root-finding (`xtol=1e-14`)
//! - Exact Theorem 2.2 piece-joining state machine (`Empty`, `All`, `lower ray`, `upper ray`,
//!   `two rays`, `window`, `multi-window`, `mixed`) without the `dir == 0` bound-swap bug
//!   or `PPD = 40` narrow-window blind spot.

#![forbid(unsafe_code)]

use crate::math64::{
    abs_f64, exp_f64, expm1_f64, log10_f64, pow10_f64, sech2_f64, sqrt_f64, tanh_f64,
};

pub const DEFAULT_LAM: f64 = 1.0;
pub const DEFAULT_C: f64 = 1.0;
pub const DEFAULT_SIG: f64 = 0.01;
pub const DEFAULT_GRID_LO: f64 = -60.0;
pub const DEFAULT_GRID_HI: f64 = 60.0;
pub const DEFAULT_PPD: u32 = 40;
pub const DEFAULT_LIM_LO: f64 = -250.0;
pub const DEFAULT_LIM_HI: f64 = 250.0;
pub const LIM_CHK_LO: f64 = -200.0;
pub const LIM_CHK_HI: f64 = 200.0;
pub const BIG: f64 = 1.0e200;
pub const EQ_RTOL: f64 = 1.0e-12;
pub const XTOL: f64 = 1.0e-14;

pub const MAX_TURNS: usize = 16;
pub const MAX_PIECES: usize = MAX_TURNS + 1;
pub const MAX_COMPONENTS: usize = 16;
pub const MAX_CRITICAL: usize = MAX_TURNS + 2;

// Sweep selector codes
pub const KF_SWEEP_PRIOR: u32 = 0;
pub const KF_SWEEP_COUPLING: u32 = 1;
pub const KF_SWEEP_TANH: u32 = 2;
pub const KF_SWEEP_EXP: u32 = 3;
pub const KF_SWEEP_HILL: u32 = 4;
pub const KF_SWEEP_PRECISION: u32 = 5;

// Approach direction codes
pub const KF_APPROACH_NA_INF: u32 = 0;
pub const KF_APPROACH_ABOVE: u32 = 1;
pub const KF_APPROACH_BELOW: u32 = 2;

// Turning point kind codes
pub const KF_TURN_MIN: u32 = 0;
pub const KF_TURN_MAX: u32 = 1;

// Human-readable class name codes (matching kfclass.core.NAMES)
pub const KF_CLASS_EMPTY: u32 = 0;
pub const KF_CLASS_ALL: u32 = 1;
pub const KF_CLASS_LOWER_RAY: u32 = 2;
pub const KF_CLASS_UPPER_RAY: u32 = 3;
pub const KF_CLASS_TWO_RAYS: u32 = 4;
pub const KF_CLASS_WINDOW: u32 = 5;
pub const KF_CLASS_MULTI_WINDOW: u32 = 6;
pub const KF_CLASS_MIXED: u32 = 7;

// ============================================================================
// C-ABI / WASM32 Result Structs
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KfTurnPoint {
    pub x: f64,
    pub theta: f64,
    pub value: f64,
    pub kind: u32, // 0 = min, 1 = max
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KfPiece {
    pub lo: f64,
    pub hi: f64,
    pub a: f64,
    pub b: f64,
    pub dir: i32, // -1, 0, +1
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KfAnalysisResult {
    pub l_minus: f64,
    pub l_plus: f64,
    pub approach_minus: u32, // KF_APPROACH_*
    pub approach_plus: u32,  // KF_APPROACH_*
    pub limit_check_lo: u32, // 0 or 1
    pub limit_check_hi: u32, // 0 or 1
    pub num_turns: u32,
    pub num_pieces: u32,
    pub num_critical: u32,
    pub _pad: u32,
    pub turns: [KfTurnPoint; MAX_TURNS],
    pub pieces: [KfPiece; MAX_PIECES],
    pub critical_values: [f64; MAX_CRITICAL],
}

impl Default for KfAnalysisResult {
    fn default() -> Self {
        Self {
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
            turns: [KfTurnPoint::default(); MAX_TURNS],
            pieces: [KfPiece::default(); MAX_PIECES],
            critical_values: [0.0; MAX_CRITICAL],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KfClassifyResult {
    pub class_code: u32, // KF_CLASS_*
    pub is_all: u32,     // 1 iff "All"
    pub ell: u32,        // 0 or 1
    pub u: u32,          // 0 or 1
    pub k: u32,          // bounded interior windows
    pub num_components: u32,
    pub comp_lo: [f64; MAX_COMPONENTS],
    pub comp_hi: [f64; MAX_COMPONENTS],
    pub analysis: KfAnalysisResult,
}

impl Default for KfClassifyResult {
    fn default() -> Self {
        Self {
            class_code: 0,
            is_all: 0,
            ell: 0,
            u: 0,
            k: 0,
            num_components: 0,
            comp_lo: [0.0; MAX_COMPONENTS],
            comp_hi: [0.0; MAX_COMPONENTS],
            analysis: KfAnalysisResult::default(),
        }
    }
}

// ============================================================================
// Core Scalar OU / Kalman Filter Primitives
// ============================================================================

/// Steady-state error variance: `sigma2(G, Pi) = (sig + G^2 / (2 * Pi)) / (lam + G)`.
#[inline]
pub fn sigma2(g: f64, pi: f64, lam: f64, sig: f64) -> f64 {
    // Factor G / (2*Pi) * G to avoid premature G^2 overflow at huge G
    let noise_term = if abs_f64(g) > 1.0e150 {
        (g / (2.0 * pi)) * g
    } else {
        (g * g) / (2.0 * pi)
    };
    (sig + noise_term) / (lam + g)
}

/// Derivative of `sigma2` with respect to `G` (Holder Lemma 3.6):
/// `(G^2 + 2 * lam * G - 2 * sig * Pi) / (2 * Pi * (lam + G)^2)`.
#[inline]
pub fn dsigma2_dg(g: f64, pi: f64, lam: f64, sig: f64) -> f64 {
    let lp = lam + g;
    // Rewrite as (G*(G + 2*lam)/(2*Pi) - sig) / (lam + G)^2 to prevent 2*Pi*(lam+G)^2 overflow
    let first = (g / (2.0 * pi)) * (g + 2.0 * lam);
    (first - sig) / (lp * lp)
}

/// Optimal constant gain `g*(Pi) = -lam + sqrt(lam^2 + 2 * sig * Pi)`.
#[inline]
pub fn g_star(pi: f64, lam: f64, sig: f64) -> f64 {
    let two_sig_pi = 2.0 * sig * pi;
    let rad = sqrt_f64(lam * lam + two_sig_pi);
    // Rationalized form prevents catastrophic cancellation when 2*sig*Pi << lam^2
    if two_sig_pi < 1.0e-3 * lam * lam && lam > 0.0 {
        two_sig_pi / (lam + rad)
    } else {
        -lam + rad
    }
}

/// Class name code matching `kfclass.core.name(cls)`.
#[inline]
pub fn class_name_code(ell: u32, u: u32, k: u32, is_all: u32) -> u32 {
    if is_all != 0 {
        return KF_CLASS_ALL;
    }
    match (ell, u, k) {
        (0, 0, 0) => KF_CLASS_EMPTY,
        (1, 0, 0) => KF_CLASS_LOWER_RAY,
        (0, 1, 0) => KF_CLASS_UPPER_RAY,
        (1, 1, 0) => KF_CLASS_TWO_RAYS,
        (0, 0, 1) => KF_CLASS_WINDOW,
        (0, 0, k_val) if k_val > 1 => KF_CLASS_MULTI_WINDOW,
        _ => KF_CLASS_MIXED,
    }
}

// ============================================================================
// All 6 Built-In Gain Sweeps (Overflow-Safe up to Pi = 1e200+)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub enum CurveSpec {
    Builtin {
        sweep_id: u32,
        p1: f64,
        p2: f64,
        lam: f64,
        sig: f64,
    },
    NarrowWitness {
        base: f64,
        sigmoid_amp: f64,
        sigmoid_rate: f64,
        bump_amp: f64,
        bump_center_x: f64,
        bump_width_x: f64,
    },
}

impl CurveSpec {
    /// Evaluates `f(10^x)` directly from `x = log10(theta)` (overflow-safe across `[-250, +250]`).
    pub fn eval_f_at_x(&self, x: f64) -> f64 {
        match *self {
            CurveSpec::Builtin {
                sweep_id,
                p1,
                p2,
                lam,
                sig,
            } => {
                let th = pow10_f64(x);
                eval_builtin_f(sweep_id, th, p1, p2, lam, sig)
            }
            CurveSpec::NarrowWitness {
                base,
                sigmoid_amp,
                sigmoid_rate,
                bump_amp,
                bump_center_x,
                bump_width_x,
            } => {
                let s_arg = -sigmoid_rate * x;
                let sig_val = if s_arg > 700.0 {
                    0.0
                } else if s_arg < -700.0 {
                    1.0
                } else {
                    1.0 / (1.0 + exp_f64(s_arg))
                };
                let z = (x - bump_center_x) / bump_width_x;
                let bump = if abs_f64(z) > 30.0 {
                    0.0
                } else {
                    bump_amp * exp_f64(-(z * z))
                };
                base + sigmoid_amp * sig_val + bump
            }
        }
    }

    /// Evaluates `df/dx` (or sign-equivalent `df/dtheta * theta * ln(10)` — same sign on `theta > 0`!).
    /// Using `df/dx = df/dtheta * theta * ln(10)` eliminates `1 / theta^2` underflow at `theta = 1e80`!
    pub fn eval_df_dx_at_x(&self, x: f64) -> f64 {
        match *self {
            CurveSpec::Builtin {
                sweep_id,
                p1,
                p2,
                lam,
                sig,
            } => {
                let th = pow10_f64(x);
                eval_builtin_df_dlogtheta(sweep_id, th, p1, p2, lam, sig)
            }
            CurveSpec::NarrowWitness {
                sigmoid_amp,
                sigmoid_rate,
                bump_amp,
                bump_center_x,
                bump_width_x,
                ..
            } => {
                let s_arg = -sigmoid_rate * x;
                let d_sig = if abs_f64(s_arg) > 350.0 {
                    0.0
                } else {
                    let e = exp_f64(s_arg);
                    let denom = 1.0 + e;
                    sigmoid_amp * sigmoid_rate * e / (denom * denom)
                };
                let z = (x - bump_center_x) / bump_width_x;
                let d_bump = if abs_f64(z) > 30.0 {
                    0.0
                } else {
                    bump_amp * (-2.0 * z / bump_width_x) * exp_f64(-(z * z))
                };
                d_sig + d_bump
            }
        }
    }
}

/// Evaluates `f(theta)` for built-in sweeps `0..=5` without `Pi^2` or `p0^2` overflow.
pub fn eval_builtin_f(sweep_id: u32, th: f64, p1: f64, p2: f64, lam: f64, sig: f64) -> f64 {
    match sweep_id {
        KF_SWEEP_PRIOR => {
            // p1 = Pi, p2 = c, th = Pi0
            let pi = p1;
            let c = p2;
            let g = if th >= pi {
                c / (1.0 + th / pi)
            } else {
                c * (1.0 / (1.0 + th / pi))
            };
            sigma2(g, pi, lam, sig)
        }
        KF_SWEEP_COUPLING => {
            // p1 = Pi, p2 = Pi0, th = c
            let pi = p1;
            let pi0 = p2;
            let k = pi / (pi + pi0);
            sigma2(th * k, pi, lam, sig)
        }
        KF_SWEEP_TANH => {
            // p1 = Pi, p2 = c, th = Pi0
            let pi = p1;
            let c = p2;
            let g = c * tanh_f64(pi / th);
            sigma2(g, pi, lam, sig)
        }
        KF_SWEEP_EXP => {
            // p1 = Pi, p2 = c, th = Pi0
            let pi = p1;
            let c = p2;
            let r = pi / th;
            let g = if r > 50.0 { c } else { -c * expm1_f64(-r) };
            sigma2(g, pi, lam, sig)
        }
        KF_SWEEP_HILL => {
            // p1 = Pi, p2 = c, th = Pi0; overflow-safe ratio form for Pi = 1e80+
            let pi = p1;
            let c = p2;
            let g = if th >= pi {
                let u = pi / th;
                let u2 = u * u;
                c * u2 / (u2 + 1.0)
            } else {
                let v = th / pi;
                c / (1.0 + v * v)
            };
            sigma2(g, pi, lam, sig)
        }
        KF_SWEEP_PRECISION => {
            // p1 = Pi0, p2 = c, th = Pi
            let pi0 = p1;
            let c = p2;
            let g = if th >= pi0 {
                c / (1.0 + pi0 / th)
            } else {
                let r = th / pi0;
                c * r / (r + 1.0)
            };
            sigma2(g, th, lam, sig)
        }
        _ => f64::NAN,
    }
}

/// Evaluates `df/dtheta` for built-in sweeps `0..=5` (matching `kfclass/core.py`).
pub fn eval_builtin_df(sweep_id: u32, th: f64, p1: f64, p2: f64, lam: f64, sig: f64) -> f64 {
    if th <= 0.0 || !th.is_finite() {
        return f64::NAN;
    }
    if sweep_id == KF_SWEEP_PRECISION && th < p1 && p1 > 0.0 && p1.is_finite() {
        return eval_precision_df_scaled_by_pi0(th, p1, p2, lam, sig) / p1;
    }
    eval_builtin_df_dlogtheta(sweep_id, th, p1, p2, lam, sig) / th
}

/// Exact factored `Pi0 * (d sigma2 / dPi)` for `KF_SWEEP_PRECISION` when `0 < p < Pi0`
/// (Holder Lemma 3.7 / Proposition 5.8). Eliminates `+2F^2/lam - 2F^2/lam` catastrophic
/// cancellation at the `kappa = c / (F * Pi0) = 2` window-onset boundary (`Pi0 = 50.0`)
/// and avoids both `Pi0^2` overflow and `p^2` underflow.
#[inline]
fn eval_precision_df_scaled_by_pi0(p: f64, pi0: f64, c: f64, lam: f64, sig: f64) -> f64 {
    let v = p / pi0;
    let den = v + 1.0;
    let g = c * v / den;
    let c0_over_pi0 = if lam != 0.0 {
        let f = sig / lam;
        if pi0 <= 1.0e150 {
            lam * (c - 2.0 * f * pi0) / pi0
        } else {
            lam * (c / pi0 - 2.0 * f)
        }
    } else {
        -2.0 * sig
    };
    let num_s = c0_over_pi0 - 4.0 * sig * v - ((c * (c + lam)) / pi0 + 2.0 * sig) * (v * v);
    let den2 = den * den;
    let lp = lam + g;
    c * num_s / (2.0 * (den2 * den2) * (lp * lp))
}

/// Evaluates `theta * (df/dtheta)` (proportional to `df/dx` with strictly positive factor `theta`).
/// Prevents `1 / theta^2` underflow to `0.0` at `theta = 1e80` (`Pi = 1e80`)!
fn eval_builtin_df_dlogtheta(sweep_id: u32, th: f64, p1: f64, p2: f64, lam: f64, sig: f64) -> f64 {
    match sweep_id {
        KF_SWEEP_PRIOR => {
            let pi = p1;
            let c = p2;
            let g = c / (1.0 + th / pi);
            // theta * dG/dtheta = -c * (Pi * th) / (Pi + th)^2
            let th_dg = if th >= pi {
                let u = pi / th;
                -c * u / ((u + 1.0) * (u + 1.0))
            } else {
                let v = th / pi;
                -c * v / ((1.0 + v) * (1.0 + v))
            };
            dsigma2_dg(g, pi, lam, sig) * th_dg
        }
        KF_SWEEP_COUPLING => {
            let pi = p1;
            let pi0 = p2;
            let k = pi / (pi + pi0);
            let g = th * k;
            dsigma2_dg(g, pi, lam, sig) * g
        }
        KF_SWEEP_TANH => {
            let pi = p1;
            let c = p2;
            let u = pi / th;
            let g = c * tanh_f64(u);
            // theta * dG/dtheta = -c * sech^2(u) * u
            let th_dg = -c * sech2_f64(u) * u;
            dsigma2_dg(g, pi, lam, sig) * th_dg
        }
        KF_SWEEP_EXP => {
            let pi = p1;
            let c = p2;
            let u = pi / th;
            let g = if u > 50.0 { c } else { -c * expm1_f64(-u) };
            // theta * dG/dtheta = -c * exp(-u) * u
            let th_dg = if u > 700.0 { 0.0 } else { -c * exp_f64(-u) * u };
            dsigma2_dg(g, pi, lam, sig) * th_dg
        }
        KF_SWEEP_HILL => {
            let pi = p1;
            let c = p2;
            // G = c * u^2 / (u^2 + 1), theta * dG/dtheta = -2 * c * u^2 / (u^2 + 1)^2
            let (g, th_dg) = if th >= pi {
                let u = pi / th;
                let u2 = u * u;
                let den = u2 + 1.0;
                (c * u2 / den, -2.0 * c * u2 / (den * den))
            } else {
                let v = th / pi;
                let v2 = v * v;
                let den = 1.0 + v2;
                (c / den, -2.0 * c * v2 / (den * den))
            };
            dsigma2_dg(g, pi, lam, sig) * th_dg
        }
        KF_SWEEP_PRECISION => {
            // Exact factored derivative (Holder Lemma 3.7 / Proposition 5.8):
            //   d(sigma2)/dp = c * [lam*Pi0^2*(c - 2*F*Pi0) - 4*sig*Pi0^2*p
            //                       - (c^2 + lam*c + 2*sig*Pi0)*p^2]
            //                  / (2 * (p + Pi0)^4 * (lam + G)^2)
            // Scaled by max(p, Pi0)^4 so x in [-250, +250] and Pi0 = 1e160 never overflow,
            // and the constant term vanishes identically at kappa = c / (F * Pi0) = 2.
            let pi0 = p1;
            let c = p2;
            if pi0 < 0.0 || !pi0.is_finite() {
                return f64::NAN;
            }
            if th >= pi0 {
                let u = pi0 / th;
                let den = 1.0 + u;
                let g = c / den;
                let c0_over_th = if lam != 0.0 {
                    let f = sig / lam;
                    if pi0 <= 1.0e150 {
                        lam * (c - 2.0 * f * pi0) / th
                    } else {
                        lam * (c / th - 2.0 * f * u)
                    }
                } else {
                    -2.0 * sig * u
                };
                let u2 = u * u;
                let num_s =
                    u2 * c0_over_th - 4.0 * sig * u2 - (c * (c + lam)) / th - 2.0 * sig * u;
                let den2 = den * den;
                let lp = lam + g;
                c * num_s / (2.0 * (den2 * den2) * (lp * lp))
            } else {
                let v = th / pi0;
                v * eval_precision_df_scaled_by_pi0(th, pi0, c, lam, sig)
            }
        }
        _ => f64::NAN,
    }
}

// ============================================================================
// Pure #![no_std] Brent Root Finder & Adaptive Failure-Set Classifier
// ============================================================================

#[inline(always)]
fn fin(v: f64) -> f64 {
    if v == f64::INFINITY {
        1.0e300
    } else if v == f64::NEG_INFINITY {
        -1.0e300
    } else {
        v
    }
}

#[inline(always)]
fn approx_eq(a: f64, b: f64) -> bool {
    if !(a.is_finite() && b.is_finite()) {
        return a == b;
    }
    let scale = abs_f64(a).max(abs_f64(b));
    abs_f64(a - b) <= EQ_RTOL * scale
}

#[inline]
fn eval_lim(spec: &CurveSpec, x: f64) -> f64 {
    let v = spec.eval_f_at_x(x);
    if v.is_nan() {
        f64::NAN
    } else if v == f64::INFINITY || v > BIG {
        f64::INFINITY
    } else if v == f64::NEG_INFINITY || v < -BIG {
        f64::NEG_INFINITY
    } else {
        v
    }
}

/// Standard Brent's method (`brentq`) finding a root of `f` on `[a, b]` with `f(a)*f(b) <= 0`.
fn brentq<F: Fn(f64) -> f64>(f: F, mut a: f64, mut b: f64, xtol: f64) -> f64 {
    let mut fa = f(a);
    let mut fb = f(b);
    if fa == 0.0 {
        return a;
    }
    if fb == 0.0 {
        return b;
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return 0.5 * (a + b);
    }

    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..200 {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if abs_f64(fc) < abs_f64(fb) {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * abs_f64(b) + 0.5 * xtol;
        let xm = 0.5 * (c - b);
        if abs_f64(xm) <= tol1 || fb == 0.0 {
            return b;
        }
        if abs_f64(e) >= tol1 && abs_f64(fa) > abs_f64(fb) {
            let s = fb / fa;
            let (p, q) = if a == c {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r) - (b - a) * (r - 1.0)),
                    (q0 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let min1 = 3.0 * xm * q - abs_f64(tol1 * q);
            let min2 = abs_f64(e * q);
            if 2.0 * p < if min1 < min2 { min1 } else { min2 } {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if abs_f64(d) > tol1 {
            b += d;
        } else if xm >= 0.0 {
            b += tol1;
        } else {
            b -= tol1;
        }
        fb = f(b);
    }
    b
}

#[inline(always)]
fn sign_i8(v: f64) -> i8 {
    if !v.is_finite() || v == 0.0 {
        0
    } else if v > 0.0 {
        1
    } else {
        -1
    }
}

/// Inserts a turning point into `turns[..num_turns]` keeping sorted order by `x` and deduplicating.
fn insert_turn(turns: &mut [KfTurnPoint; MAX_TURNS], num_turns: &mut usize, tp: KfTurnPoint) {
    for i in 0..*num_turns {
        if abs_f64(turns[i].x - tp.x) <= 1.0e-9 * abs_f64(tp.x).max(1.0) {
            return;
        }
    }
    if *num_turns >= MAX_TURNS {
        return;
    }
    let mut pos = *num_turns;
    while pos > 0 && turns[pos - 1].x > tp.x {
        turns[pos] = turns[pos - 1];
        pos -= 1;
    }
    turns[pos] = tp;
    *num_turns += 1;
}

/// Scans `[lo, hi]` with `steps` uniform intervals for sign changes in `df/dx` and refines with `brentq`.
fn scan_interval_for_turns(
    spec: &CurveSpec,
    lo: f64,
    hi: f64,
    steps: usize,
    turns: &mut [KfTurnPoint; MAX_TURNS],
    num_turns: &mut usize,
) {
    if steps == 0 || hi <= lo {
        return;
    }
    let h = (hi - lo) / (steps as f64);
    let mut prev_nz_x = lo;
    let mut prev_nz_sg: i8 = 0;

    for i in 0..=steps {
        let x = if i == steps { hi } else { lo + (i as f64) * h };
        let d = spec.eval_df_dx_at_x(x);
        let sg = sign_i8(d);
        if sg != 0 {
            if prev_nz_sg != 0 && prev_nz_sg != sg {
                let root_x = brentq(|xv| fin(spec.eval_df_dx_at_x(xv)), prev_nz_x, x, XTOL);
                let val = spec.eval_f_at_x(root_x);
                if !val.is_nan() {
                    let tp = KfTurnPoint {
                        x: root_x,
                        theta: pow10_f64(root_x),
                        value: val,
                        kind: if prev_nz_sg > 0 { KF_TURN_MAX } else { KF_TURN_MIN },
                        _pad: 0,
                    };
                    insert_turn(turns, num_turns, tp);
                }
            }
            prev_nz_x = x;
            prev_nz_sg = sg;
        }
    }
}

/// Full signature analysis of `spec` across `(0, inf)` in log10 coordinates `[lim_lo, lim_hi]`.
pub fn analyse_curve(
    spec: &CurveSpec,
    grid_lo: f64,
    grid_hi: f64,
    ppd: u32,
    lim_lo: f64,
    lim_hi: f64,
) -> KfAnalysisResult {
    let mut res = KfAnalysisResult::default();
    let mut num_turns = 0usize;

    // 1. Standard pre-registered scan grid [grid_lo, grid_hi] at `ppd`
    let base_steps = (((grid_hi - grid_lo) * (ppd.max(1) as f64)) + 0.5) as usize;
    scan_interval_for_turns(spec, grid_lo, grid_hi, base_steps.min(20_000), &mut res.turns, &mut num_turns);

    // 2. Characteristic-scale adaptive windows (fixes Pi = 1e80 / extreme-scale blind spots!)
    match *spec {
        CurveSpec::Builtin {
            sweep_id,
            p1,
            p2,
            lam,
            sig,
        } => {
            // Coarse full-range sweep across [lim_lo, lim_hi]
            scan_interval_for_turns(spec, lim_lo, lim_hi, 2_000, &mut res.turns, &mut num_turns);

            // Focused high-resolution scans around characteristic log-scales
            let mut centers = [0.0f64; 4];
            let mut n_centers = 0usize;
            if p1 > 0.0 && p1.is_finite() {
                centers[n_centers] = log10_f64(p1);
                n_centers += 1;
            }
            if sweep_id == KF_SWEEP_COUPLING && p1 > 0.0 && p2 >= 0.0 {
                let gs = g_star(p1, lam, sig);
                let k = p1 / (p1 + p2);
                if gs > 0.0 && k > 0.0 {
                    centers[n_centers] = log10_f64(gs / k);
                    n_centers += 1;
                }
            }
            if sweep_id == KF_SWEEP_PRIOR || sweep_id == KF_SWEEP_TANH || sweep_id == KF_SWEEP_EXP || sweep_id == KF_SWEEP_HILL {
                let gs = g_star(p1, lam, sig);
                if gs > 0.0 && p2 > gs && p1 > 0.0 {
                    // For prior_sweep: G = c*Pi/(Pi + p0) = g* => p0 = Pi*(c/g* - 1)
                    let est = p1 * (p2 / gs - 1.0);
                    if est > 0.0 && est.is_finite() {
                        centers[n_centers] = log10_f64(est);
                        n_centers += 1;
                    }
                }
            }
            for idx in 0..n_centers {
                let xc = centers[idx];
                if xc.is_finite() {
                    let w_lo = (xc - 20.0).max(lim_lo);
                    let w_hi = (xc + 20.0).min(lim_hi);
                    scan_interval_for_turns(spec, w_lo, w_hi, 1_600, &mut res.turns, &mut num_turns);
                }
            }
        }
        CurveSpec::NarrowWitness {
            bump_center_x,
            bump_width_x,
            ..
        } => {
            // High-resolution local scan covering ±25 widths around narrow feature + mid-scale check
            let w = abs_f64(bump_width_x).max(1.0e-6);
            let w_lo = (bump_center_x - 25.0 * w).max(lim_lo);
            let w_hi = (bump_center_x + 25.0 * w).min(lim_hi);
            scan_interval_for_turns(spec, w_lo, w_hi, 2_000, &mut res.turns, &mut num_turns);
        }
    }

    res.num_turns = num_turns as u32;

    // 3. Endpoint limits and limit-check consistency
    let lm = eval_lim(spec, lim_lo);
    let lp = eval_lim(spec, lim_hi);
    res.l_minus = lm;
    res.l_plus = lp;

    // Scale limit checks consistently with [lim_lo, lim_hi] (using LIM_CHK_LO/HI when defaults match)
    let chk_lo_x = if lim_lo <= LIM_CHK_LO { LIM_CHK_LO } else { lim_lo * 0.8 };
    let chk_hi_x = if lim_hi >= LIM_CHK_HI { LIM_CHK_HI } else { lim_hi * 0.8 };
    let v_chk_lo = eval_lim(spec, chk_lo_x);
    let v_chk_hi = eval_lim(spec, chk_hi_x);
    let chk_ok = |l: f64, v: f64| -> u32 {
        let ok = approx_eq(l, v)
            || (l.is_finite() && v.is_finite() && abs_f64(l - v) <= 1.0e-9 * abs_f64(l).max(abs_f64(v)));
        if ok { 1 } else { 0 }
    };
    res.limit_check_lo = chk_ok(lm, v_chk_lo);
    res.limit_check_hi = chk_ok(lp, v_chk_hi);

    // 4. Construct monotone pieces and infer exact direction (never leaving false dir==0 when a != b!)
    let mut bounds = [0.0f64; MAX_PIECES + 1];
    let mut vals = [0.0f64; MAX_PIECES + 1];
    bounds[0] = lim_lo;
    vals[0] = lm;
    for i in 0..num_turns {
        bounds[i + 1] = res.turns[i].x;
        vals[i + 1] = res.turns[i].value;
    }
    bounds[num_turns + 1] = lim_hi;
    vals[num_turns + 1] = lp;

    let n_pieces = num_turns + 1;
    res.num_pieces = n_pieces as u32;

    for p in 0..n_pieces {
        let blo = bounds[p];
        let bhi = bounds[p + 1];
        let va = vals[p];
        let vb = vals[p + 1];

        // Determine piece direction from endpoints first (exact on monotone pieces), then probe interior.
        // Preserve dir == 0 when either endpoint is NaN so undefined curves never fabricate monotonicity.
        let mut dir: i32 = if va.is_nan() || vb.is_nan() || approx_eq(va, vb) {
            0
        } else if vb > va {
            1
        } else {
            -1
        };
        if dir == 0 && !va.is_nan() && !vb.is_nan() {
            // Probe interior points for non-zero df/dx
            for k in 1..=7 {
                let x = blo + (bhi - blo) * (k as f64) / 8.0;
                let s = sign_i8(spec.eval_df_dx_at_x(x));
                if s != 0 {
                    dir = s as i32;
                    break;
                }
            }
        }
        res.pieces[p] = KfPiece {
            lo: blo,
            hi: bhi,
            a: va,
            b: vb,
            dir,
            _pad: 0,
        };
    }

    // 5. Approach directions
    res.approach_minus = if !lm.is_finite() {
        KF_APPROACH_NA_INF
    } else if res.pieces[0].dir > 0 {
        KF_APPROACH_ABOVE
    } else {
        KF_APPROACH_BELOW
    };
    res.approach_plus = if !lp.is_finite() {
        KF_APPROACH_NA_INF
    } else if res.pieces[n_pieces - 1].dir < 0 {
        KF_APPROACH_ABOVE
    } else {
        KF_APPROACH_BELOW
    };

    // 6. Finite critical values [L_minus, L_plus, turn_values...]
    let mut n_crit = 0usize;
    if lm.is_finite() {
        res.critical_values[n_crit] = lm;
        n_crit += 1;
    }
    if lp.is_finite() {
        res.critical_values[n_crit] = lp;
        n_crit += 1;
    }
    for i in 0..num_turns {
        let tv = res.turns[i].value;
        if tv.is_finite() && n_crit < MAX_CRITICAL {
            res.critical_values[n_crit] = tv;
            n_crit += 1;
        }
    }
    res.num_critical = n_crit as u32;

    res
}

/// Classifies `F(R2) = {theta : f(theta) > R2}` via Holder (2026) Theorem 2.2 piece-joining.
/// Fail-safes to `KF_CLASS_EMPTY` (preserving `NaN` limits in `out.analysis`) if `r2` or either
/// endpoint limit is `NaN`, rather than fabricating `+inf` / `All`.
pub fn classify_curve(spec: &CurveSpec, analysis: &KfAnalysisResult, r2: f64) -> KfClassifyResult {
    let mut out = KfClassifyResult {
        analysis: *analysis,
        ..KfClassifyResult::default()
    };
    let n_pieces = analysis.num_pieces as usize;
    if n_pieces == 0
        || n_pieces > MAX_PIECES
        || r2.is_nan()
        || analysis.l_minus.is_nan()
        || analysis.l_plus.is_nan()
    {
        return out;
    }

    let mut part_tl = [false; MAX_PIECES];
    let mut part_tr = [false; MAX_PIECES];
    let mut part_xc = [0.0f64; MAX_PIECES];

    for p in 0..n_pieces {
        let piece = &analysis.pieces[p];
        if piece.a.is_nan() || piece.b.is_nan() {
            part_tl[p] = false;
            part_tr[p] = false;
            continue;
        }
        let (lo_v, hi_v, eff_dir) = if piece.dir > 0 || (piece.dir == 0 && piece.b > piece.a) {
            (piece.a, piece.b, 1i32)
        } else {
            (piece.b, piece.a, -1i32)
        };
        if approx_eq(r2, hi_v) || r2 > hi_v {
            part_tl[p] = false;
            part_tr[p] = false;
        } else if approx_eq(r2, lo_v) || r2 < lo_v {
            part_tl[p] = true;
            part_tr[p] = true;
        } else {
            let xc = brentq(|xv| fin(spec.eval_f_at_x(xv)) - r2, piece.lo, piece.hi, XTOL);
            part_tl[p] = eff_dir < 0;
            part_tr[p] = eff_dir > 0;
            part_xc[p] = xc;
        }
    }

    let mut comp_touch_lo = [false; MAX_COMPONENTS];
    let mut comp_touch_hi = [false; MAX_COMPONENTS];
    let mut n_comps = 0usize;

    let mut in_comp = false;
    let mut cur_touch_lo = false;
    let mut cur_lo = 0.0f64;

    for j in 0..n_pieces {
        let tl = part_tl[j];
        let tr = part_tr[j];
        let xc = part_xc[j];

        if tl && in_comp {
            // continues across joint
        } else if tl || tr {
            in_comp = true;
            cur_touch_lo = j == 0 && tl;
            cur_lo = if tl { analysis.pieces[j].lo } else { xc };
        }

        if !in_comp {
            continue;
        }

        let joins = tr
            && (j + 1 < n_pieces)
            && part_tl[j + 1]
            && analysis.turns[j].value > r2
            && !approx_eq(analysis.turns[j].value, r2);

        if !joins {
            if n_comps < MAX_COMPONENTS {
                comp_touch_lo[n_comps] = cur_touch_lo;
                comp_touch_hi[n_comps] = (j == n_pieces - 1) && tr;
                out.comp_lo[n_comps] = cur_lo;
                out.comp_hi[n_comps] = if tr { analysis.pieces[j].hi } else { xc };
                n_comps += 1;
            }
            in_comp = false;
        }
    }

    let mut ell = 0u32;
    let mut u = 0u32;
    let mut k = 0u32;
    for i in 0..n_comps {
        if comp_touch_lo[i] {
            ell = 1;
        }
        if comp_touch_hi[i] {
            u = 1;
        }
        if !comp_touch_lo[i] && !comp_touch_hi[i] {
            k += 1;
        }
    }
    let is_all = if n_comps == 1 && ell == 1 && u == 1 { 1 } else { 0 };
    out.is_all = is_all;
    out.ell = ell;
    out.u = u;
    out.k = k;
    out.num_components = n_comps as u32;
    out.class_code = class_name_code(ell, u, k, is_all);
    out
}
