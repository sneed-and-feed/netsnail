//! Zero-allocation `#![no_std]` `#![forbid(unsafe_code)]` Monte Carlo & MARE accelerators
//! for intermittent-observation Kalman filters:
//! - Mo & Sinopoli (2008), IEEE CDC Sec. V (`A = diag(2, -2)`, `Q = R = Sigma_0 = I`, arbitrary 2x2 `C`)
//! - Censi (2009), arXiv:0906.1637 Prop. 1 (scalar LGB intermittent-KF error & covariance)
//!
//! Uses a deterministic `0-ULP` portable Xoshiro256** PRNG + closed-form 2x2 symmetric inversion
//! keeping per-trajectory state purely in CPU/WASM registers (zero heap allocations).

#![forbid(unsafe_code)]

use crate::math64::{abs_f64, exp_f64, ln_f64, sqrt_f64};
use crate::ziggurat::{ZIG_INV_R, ZIG_K, ZIG_R, ZIG_W, ZIG_Y};

// ============================================================================
// Portable 0-ULP Deterministic PRNG (SplitMix64 Seeder + Xoshiro256**)
// ============================================================================

struct DetRng {
    s: [u64; 4],
}

impl DetRng {
    fn from_seed(mut seed: u64) -> Self {
        let mut sm = || -> u64 {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [sm(), sm(), sm(), sm()],
        }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Exact 53-bit uniform float in `[0, 1)`.
    #[inline(always)]
    fn next_f64_unit(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / 9_007_199_254_740_992.0; // 2^-53
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Exact `N(0, 1)` variate via 128-layer Marsaglia & Tsang (2000) Ziggurat.
    /// 98.9% of draws resolve in a single integer compare + floating-point multiply
    /// with zero transcendental calls (`#![no_std]`, `0-ULP` portable).
    #[inline(always)]
    fn next_normal(&mut self) -> f64 {
        loop {
            let u = self.next_u64();
            let idx = (u & 127) as usize;
            let neg = ((u >> 7) & 1) != 0;
            let u53 = u >> 11;
            if u53 < ZIG_K[idx] {
                let val = (u53 as f64) * ZIG_W[idx];
                return if neg { -val } else { val };
            }
            if idx == 0 {
                // Marsaglia tail sampler for |x| >= ZIG_R
                loop {
                    let u1 = self.next_f64_unit().max(1.0e-300);
                    let u2 = self.next_f64_unit().max(1.0e-300);
                    let xx = -ln_f64(u1) * ZIG_INV_R;
                    let yy = -ln_f64(u2);
                    if 2.0 * yy > xx * xx {
                        let val = ZIG_R + xx;
                        return if neg { -val } else { val };
                    }
                }
            }
            let xx = (u53 as f64) * ZIG_W[idx];
            let y_lo = ZIG_Y[idx];
            let y_hi = if idx == 127 { 1.0 } else { ZIG_Y[idx + 1] };
            let uy = self.next_f64_unit();
            if y_lo + uy * (y_hi - y_lo) < exp_f64(-0.5 * xx * xx) {
                return if neg { -xx } else { xx };
            }
        }
    }
}

// ============================================================================
// C-ABI / WASM32 Output Structs
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KfSinopoli2x2Result {
    pub late_window_mean_trace: f64,
    pub frac_above_cap_final: f64,
    pub final_mean_trace: f64,
    pub checkpoints_mean_trace: [f64; 4], // traces at t = 100, 300, 600, T (or clamped)
    pub checkpoints_t: [u32; 4],
    pub t_steps: u32,
    pub ntraj: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KfCensi1dResult {
    pub mean_abs_late: f64,
    pub mean_sq_late: f64,
    pub mean_abs_last_quarter: f64,
    pub mean_sq_last_quarter: f64,
    pub mean_p_end: f64,
    pub t_steps: u32,
    pub ntraj: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KfMareResult {
    pub trace_or_value: f64,
    pub p00: f64,
    pub p01: f64,
    pub p11: f64,
    pub iterations: u32,
    pub converged: u32,    // 1 if converged
    pub exceeded_cap: u32, // 1 if exceeded cap
    pub _pad: u32,
}

// ============================================================================
// Mo & Sinopoli (2008) 2x2 Closed-Form Matrix Covariance & MARE
// ============================================================================

/// Closed-form 2x2 symmetric drop map `h(P) = A P A^T + Q` for `A = diag(2, -2)`, `Q = I`.
/// Returns `(h00, h01, h11)`.
#[inline(always)]
fn h_2x2_diag2(p00: f64, p01: f64, p11: f64) -> (f64, f64, f64) {
    (4.0 * p00 + 1.0, -4.0 * p01, 4.0 * p11 + 1.0)
}

/// Precomputed symmetric `B = C^T C` and `det(C)^2` for exact cancellation-free 2x2 Woodbury update.
#[derive(Clone, Copy)]
struct ObsGram2x2 {
    b00: f64,
    b01: f64,
    b11: f64,
    det_c2: f64,
}

impl ObsGram2x2 {
    #[inline(always)]
    fn from_c(c00: f64, c01: f64, c10: f64, c11: f64) -> Self {
        let det_c = c00 * c11 - c01 * c10;
        Self {
            b00: c00 * c00 + c10 * c10,
            b01: c00 * c01 + c10 * c11,
            b11: c01 * c01 + c11 * c11,
            det_c2: det_c * det_c,
        }
    }
}

/// Closed-form 2x2 symmetric arrival map `g(P) = A (P^{-1} + C^T C)^{-1} A^T + Q`
/// for `A = diag(2, -2)`, `Q = R = I`, and general 2x2 `C` (rank-0, rank-1, or rank-2).
///
/// Uses the exact 2x2 Woodbury identity:
///   `det_s = 1 + tr(P B) + det(C)^2 * det(P)` where `B = C^T C`
///   `P_post = (P + det(P) * adj(B)) / det_s`
///   `g(P) = A P_post A^T + Q`
///
/// Compared to `h(P) - K S^{-1} K^T`, this avoids ALL subtractive cancellation on rank-1 `C`
/// even when `||P|| > 1e16`, preserves positive definiteness, and handles `||P|| > 1e100`
/// via automatic scale normalization without overflow.
#[inline(always)]
fn g_2x2_diag2_woodbury(p00: f64, p01: f64, p11: f64, gram: ObsGram2x2) -> (f64, f64, f64) {
    let scale = p00.max(p11);
    let (pp00, pp01, pp11) = if scale <= 1.0e100 {
        let det_p = (p00 * p11 - p01 * p01).max(0.0);
        let tr_pb = (p00 * gram.b00 + 2.0 * p01 * gram.b01 + p11 * gram.b11).max(0.0);
        let det_s = 1.0 + tr_pb + gram.det_c2 * det_p;
        let inv_s = 1.0 / det_s;
        (
            (p00 + det_p * gram.b11) * inv_s,
            (p01 - det_p * gram.b01) * inv_s,
            (p11 + det_p * gram.b00) * inv_s,
        )
    } else if scale.is_finite() {
        // Scale-normalized Woodbury for extreme covariance (1e100 < ||P|| < 1e308)
        let inv_sc = 1.0 / scale;
        let q00 = p00 * inv_sc;
        let q01 = p01 * inv_sc;
        let q11 = p11 * inv_sc;
        let det_q = (q00 * q11 - q01 * q01).max(0.0);
        let tr_qb = (q00 * gram.b00 + 2.0 * q01 * gram.b01 + q11 * gram.b11).max(0.0);
        if gram.det_c2 > 0.0 && det_q > 0.0 {
            // Divide numerator & denominator by scale^2
            let denom = (inv_sc + tr_qb) * inv_sc + gram.det_c2 * det_q;
            let inv_d = 1.0 / denom;
            (
                (q00 * inv_sc + det_q * gram.b11) * inv_d,
                (q01 * inv_sc - det_q * gram.b01) * inv_d,
                (q11 * inv_sc + det_q * gram.b00) * inv_d,
            )
        } else {
            // Rank-1 or rank-0 C: divide numerator & denominator by scale
            let denom = inv_sc + tr_qb;
            let inv_d = 1.0 / denom;
            let s_det_q = scale * det_q;
            (
                (q00 + s_det_q * gram.b11) * inv_d,
                (q01 - s_det_q * gram.b01) * inv_d,
                (q11 + s_det_q * gram.b00) * inv_d,
            )
        }
    } else {
        return h_2x2_diag2(p00, p01, p11);
    };
    (4.0 * pp00 + 1.0, -4.0 * pp01, 4.0 * pp11 + 1.0)
}

/// Register-resident Monte Carlo probe replacing `mo_sinopoli2008.mc_probe`.
pub fn mc_sinopoli_2x2(
    c00: f64,
    c01: f64,
    c10: f64,
    c11: f64,
    p: f64,
    t_steps: u32,
    ntraj: u32,
    seed: u64,
    cap: f64,
) -> Result<KfSinopoli2x2Result, i32> {
    if !(p > 0.0 && p < 1.0)
        || t_steps == 0
        || ntraj == 0
        || !cap.is_finite()
        || !c00.is_finite()
        || !c01.is_finite()
        || !c10.is_finite()
        || !c11.is_finite()
    {
        return Err(-1);
    }

    let t = t_steps as usize;
    let n = ntraj as usize;
    let late_start = (3 * t) / 4; // t_step > late_start matches Python `t > 3 * T // 4`

    // Standard checkpoints matching mo_sinopoli2008.py (100, 300, 600, 1200) clamped to T
    let cp_targets: [usize; 4] = [
        100usize.min(t),
        300usize.min(t),
        600usize.min(t),
        t,
    ];
    let mut cp_sums = [0.0f64; 4];
    let mut late_total = 0.0f64;
    let mut above_cap_count = 0usize;

    let gram = ObsGram2x2::from_c(c00, c01, c10, c11);
    let mut rng = DetRng::from_seed(seed);

    // Trajectory-outer, step-inner keeps (p00, p01, p11) purely in 3 scalar registers!
    for _ in 0..n {
        let mut p00 = 1.0f64;
        let mut p01 = 0.0f64;
        let mut p11 = 1.0f64;
        let mut traj_late = 0.0f64;

        for step in 1..=t {
            if rng.next_f64_unit() < p {
                let (g00, g01, g11) = g_2x2_diag2_woodbury(p00, p01, p11, gram);
                p00 = g00;
                p01 = g01;
                p11 = g11;
            } else {
                let (h00, h01, h11) = h_2x2_diag2(p00, p01, p11);
                p00 = h00;
                p01 = h01;
                p11 = h11;
            }
            let tr = p00 + p11;
            if step > late_start {
                traj_late += tr;
            }
            if step == cp_targets[0] {
                cp_sums[0] += tr;
            }
            if step == cp_targets[1] {
                cp_sums[1] += tr;
            }
            if step == cp_targets[2] {
                cp_sums[2] += tr;
            }
            if step == cp_targets[3] {
                cp_sums[3] += tr;
                if tr > cap {
                    above_cap_count += 1;
                }
            }
        }
        late_total += traj_late;
    }

    let inv_n = 1.0 / (n as f64);
    let late_steps = (t - late_start).max(1) as f64;
    Ok(KfSinopoli2x2Result {
        late_window_mean_trace: (late_total * inv_n) / late_steps,
        frac_above_cap_final: (above_cap_count as f64) * inv_n,
        final_mean_trace: cp_sums[3] * inv_n,
        checkpoints_mean_trace: [
            cp_sums[0] * inv_n,
            cp_sums[1] * inv_n,
            cp_sums[2] * inv_n,
            cp_sums[3] * inv_n,
        ],
        checkpoints_t: [
            cp_targets[0] as u32,
            cp_targets[1] as u32,
            cp_targets[2] as u32,
            cp_targets[3] as u32,
        ],
        t_steps,
        ntraj,
    })
}

/// Deterministic 2x2 matrix MARE fixed point iteration matching `mo_sinopoli2008.mare_fixed_point_mat`.
pub fn mare_sinopoli_2x2(
    c00: f64,
    c01: f64,
    c10: f64,
    c11: f64,
    p: f64,
    tol: f64,
    max_iter: u32,
    cap: f64,
) -> Result<KfMareResult, i32> {
    if !(p > 0.0 && p < 1.0) || tol <= 0.0 || !tol.is_finite() || max_iter == 0 || !cap.is_finite() {
        return Err(-1);
    }
    let gram = ObsGram2x2::from_c(c00, c01, c10, c11);
    let mut p00 = 1.0f64;
    let mut p01 = 0.0f64;
    let mut p11 = 1.0f64;
    let omp = 1.0 - p;

    for iter in 1..=max_iter {
        let (h00, h01, h11) = h_2x2_diag2(p00, p01, p11);
        let (g00, g01, g11) = g_2x2_diag2_woodbury(p00, p01, p11, gram);
        let y00 = omp * h00 + p * g00;
        let y01 = omp * h01 + p * g01;
        let y11 = omp * h11 + p * g11;
        let tr = y00 + y11;

        if !tr.is_finite() || tr > cap {
            return Ok(KfMareResult {
                trace_or_value: tr,
                p00: y00,
                p01: y01,
                p11: y11,
                iterations: iter,
                converged: 0,
                exceeded_cap: 1,
                _pad: 0,
            });
        }
        let max_diff = abs_f64(y00 - p00)
            .max(abs_f64(y01 - p01))
            .max(abs_f64(y11 - p11));
        let max_y = abs_f64(y00).max(abs_f64(y01)).max(abs_f64(y11)).max(1.0);
        if max_diff <= tol * max_y {
            return Ok(KfMareResult {
                trace_or_value: tr,
                p00: y00,
                p01: y01,
                p11: y11,
                iterations: iter,
                converged: 1,
                exceeded_cap: 0,
                _pad: 0,
            });
        }
        p00 = y00;
        p01 = y01;
        p11 = y11;
    }

    Ok(KfMareResult {
        trace_or_value: p00 + p11,
        p00,
        p01,
        p11,
        iterations: max_iter,
        converged: 0,
        exceeded_cap: 0,
        _pad: 0,
    })
}

// ============================================================================
// Censi (2009) Scalar Error-Only Monte Carlo & Generalized MARE
// ============================================================================

/// Register-resident Monte Carlo error simulation replacing `censi2009.mc_error_run`.
pub fn mc_censi_1d(
    gamma_bar: f64,
    a: f64,
    q: f64,
    r: f64,
    t_steps: u32,
    ntraj: u32,
    seed: u64,
) -> Result<KfCensi1dResult, i32> {
    if !(gamma_bar > 0.0 && gamma_bar < 1.0)
        || !a.is_finite()
        || !q.is_finite()
        || q < 0.0
        || !r.is_finite()
        || r <= 0.0
        || t_steps == 0
        || ntraj == 0
    {
        return Err(-1);
    }

    let t = t_steps as usize;
    let n = ntraj as usize;
    let half_t = t / 2;
    let qtr_t = (3 * t) / 4;
    let a2 = a * a;
    let sqrt_q = sqrt_f64(q);
    let sqrt_r = sqrt_f64(r);

    let mut abs_late_sum = 0.0f64;
    let mut sq_late_sum = 0.0f64;
    let mut abs_q_sum = 0.0f64;
    let mut sq_q_sum = 0.0f64;
    let mut p_end_sum = 0.0f64;

    let mut rng = DetRng::from_seed(seed);

    for _ in 0..n {
        let mut e = rng.next_normal();
        let mut p_cov = 1.0f64;

        let mut t_abs_late = 0.0f64;
        let mut t_sq_late = 0.0f64;
        let mut t_abs_q = 0.0f64;
        let mut t_sq_q = 0.0f64;

        for k in 1..=t {
            let zw = rng.next_normal();
            let e_pred = a * e + zw * sqrt_q;
            let p_pred = a2 * p_cov + q;
            if rng.next_f64_unit() < gamma_bar {
                let zv = rng.next_normal();
                let gain = p_pred / (p_pred + r);
                let one_minus_k = 1.0 - gain;
                e = one_minus_k * e_pred - gain * (zv * sqrt_r);
                p_cov = one_minus_k * p_pred;
            } else {
                e = e_pred;
                p_cov = p_pred;
            }

            if k > half_t {
                let ae = abs_f64(e);
                let e2 = e * e;
                t_abs_late += ae;
                t_sq_late += e2;
                if k > qtr_t {
                    t_abs_q += ae;
                    t_sq_q += e2;
                }
            }
        }

        abs_late_sum += t_abs_late;
        sq_late_sum += t_sq_late;
        abs_q_sum += t_abs_q;
        sq_q_sum += t_sq_q;
        p_end_sum += p_cov;
    }

    let inv_n = 1.0 / (n as f64);
    let n_late = (t - half_t).max(1) as f64;
    let n_q = (t - qtr_t).max(1) as f64;
    Ok(KfCensi1dResult {
        mean_abs_late: (abs_late_sum * inv_n) / n_late,
        mean_sq_late: (sq_late_sum * inv_n) / n_late,
        mean_abs_last_quarter: (abs_q_sum * inv_n) / n_q,
        mean_sq_last_quarter: (sq_q_sum * inv_n) / n_q,
        mean_p_end: p_end_sum * inv_n,
        t_steps,
        ntraj,
    })
}

/// Deterministic scalar MARE fixed point iteration matching `censi2009.mare_fixed_point`.
pub fn mare_censi_1d(
    gamma_bar: f64,
    a: f64,
    q: f64,
    r: f64,
    tol: f64,
    max_iter: u32,
    cap: f64,
) -> Result<KfMareResult, i32> {
    if !(gamma_bar > 0.0 && gamma_bar < 1.0)
        || !a.is_finite()
        || !q.is_finite()
        || q < 0.0
        || !r.is_finite()
        || r <= 0.0
        || tol <= 0.0
        || max_iter == 0
        || !cap.is_finite()
    {
        return Err(-1);
    }
    let a2 = a * a;
    let mut x = 0.0f64;
    for iter in 1..=max_iter {
        let hx = a2 * x + q;
        let gx = hx - (a2 * x * x) / (x + r);
        let y = (1.0 - gamma_bar) * hx + gamma_bar * gx;
        if !y.is_finite() || y > cap {
            return Ok(KfMareResult {
                trace_or_value: y,
                p00: y,
                p01: 0.0,
                p11: 0.0,
                iterations: iter,
                converged: 0,
                exceeded_cap: 1,
                _pad: 0,
            });
        }
        if abs_f64(y - x) <= tol * abs_f64(y).max(1.0) {
            return Ok(KfMareResult {
                trace_or_value: y,
                p00: y,
                p01: 0.0,
                p11: 0.0,
                iterations: iter,
                converged: 1,
                exceeded_cap: 0,
                _pad: 0,
            });
        }
        x = y;
    }

    Ok(KfMareResult {
        trace_or_value: x,
        p00: x,
        p01: 0.0,
        p11: 0.0,
        iterations: max_iter,
        converged: 0,
        exceeded_cap: 0,
        _pad: 0,
    })
}
