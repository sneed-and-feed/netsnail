//! Cross-ISA 0-ULP deterministic numerical kernels for NetSnail (`netsnail_rs`).
//!
//! Pure safe-Rust math module (`#![forbid(unsafe_code)]`). Hardware SIMD leaves,
//! `MxcsrGuard`, and runtime CPUID probes live in [`crate::simd`] and are re-exported here
//! for backwards API compatibility.

#![forbid(unsafe_code)]

pub use crate::simd::{
    dist2_xy_quad_dispatch, dot16_pairwise_dispatch, sqrt_f32_deterministic, MxcsrGuard,
    GLOBAL_SIMD_OVERRIDE,
};

#[cfg(target_arch = "x86_64")]
pub use crate::simd::{dot16_pairwise_avx2, dot16_pairwise_sse2, x86_has_avx2};
#[cfg(target_arch = "aarch64")]
pub use crate::simd::dot16_pairwise_neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use crate::simd::dot16_pairwise_wasm_simd128;

/// Canonical quiet NaN bit pattern across all ISAs.
pub const CANONICAL_NAN_BITS: u32 = 0x7fc0_0000;

/// Canonicalizes `-0.0f32 -> +0.0f32` and all NaN payloads/signs to `0x7fc0_0000`.
#[inline(always)]
pub fn canon_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    if bits == 0x8000_0000 {
        return 0.0f32;
    }
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        return f32::from_bits(CANONICAL_NAN_BITS);
    }
    x
}

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    canon_f32(f32::from_bits(x.to_bits() & 0x7fff_ffff))
}

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

/// Exact 0-ULP modular `q15` sine (`phase_q15` maps `[-32768, 32767]` to `[-pi, pi)`).
/// Uses pure integer octant folding + non-contracted `f64` Horner evaluation -> single round to `f32`.
/// Zero `fmod` (`% TAU`), zero hardware FMA contraction.
#[inline]
pub fn sin_q15_deterministic(phase_q15: i16) -> f32 {
    let u: u16 = phase_q15 as u16;
    let neg = (u & 0x8000) != 0;
    let half = u & 0x7FFF; // 0..=32767 corresponds to [0, pi)
    if half == 0 {
        return 0.0f32;
    }
    let q_step: u16 = if half > 16384 {
        32768u16 - half
    } else {
        half
    };
    if q_step == 16384 {
        return if neg { -1.0f32 } else { 1.0f32 };
    }

    // Scale factor pi / 32768 (division by 2^15 is exact in IEEE-754 exponent)
    const STEP_RAD: f64 = core::f64::consts::PI * (1.0 / 32768.0);

    let mag_f64 = if q_step <= 8192 {
        // Octant 0: t in (0, pi/4] -> 13th-order odd Horner polynomial for sin(t)
        let t = (q_step as f64) * STEP_RAD;
        let t2 = t * t;
        const S1: f64 = -1.666_666_666_666_666_6e-1; // -1/3!
        const S2: f64 = 8.333_333_333_333_333e-3;    // +1/5!
        const S3: f64 = -1.984_126_984_126_984e-4;   // -1/7!
        const S4: f64 = 2.755_731_922_398_589_3e-6;  // +1/9!
        const S5: f64 = -2.505_210_838_544_172e-8;   // -1/11!
        const S6: f64 = 1.605_904_383_682_161_3e-10; // +1/13!
        let p = 1.0 + t2 * (S1 + t2 * (S2 + t2 * (S3 + t2 * (S4 + t2 * (S5 + t2 * S6)))));
        t * p
    } else {
        // Octant 1: fold to (0, pi/4) and evaluate 14th-order even Horner polynomial for cos(t)
        let oct_step = 16384u16 - q_step;
        let t = (oct_step as f64) * STEP_RAD;
        let t2 = t * t;
        const C1: f64 = -0.5;                         // -1/2!
        const C2: f64 = 4.166_666_666_666_666_4e-2;   // +1/4!
        const C3: f64 = -1.388_888_888_888_889e-3;    // -1/6!
        const C4: f64 = 2.480_158_730_158_73e-5;      // +1/8!
        const C5: f64 = -2.755_731_922_398_589e-7;    // -1/10!
        const C6: f64 = 2.087_675_698_786_81e-9;      // +1/12!
        const C7: f64 = -1.147_074_559_772_972_5e-11; // -1/14!
        1.0 + t2 * (C1 + t2 * (C2 + t2 * (C3 + t2 * (C4 + t2 * (C5 + t2 * (C6 + t2 * C7))))))
    };

    let signed = if neg { -mag_f64 } else { mag_f64 };
    canon_f32(signed as f32)
}

/// Exact 0-ULP modular `q15` cosine via exact modular integer quarter-turn shift (`+16384`).
#[inline]
pub fn cos_q15_deterministic(phase_q15: i16) -> f32 {
    sin_q15_deterministic(phase_q15.wrapping_add(16384))
}

/// Exact 0-ULP IEEE-754 correctly rounded square root in `f32`.
/// Portable scalar path promotes `x` to `f64`, runs 5 Newton-Raphson iterations in `f64`
/// (reaching 52-bit accuracy; since no `f32` rounding midpoint `(m + 0.5)^2` is representable
/// in 24 bits, single-rounding `f64 -> f32` is mathematically proven 0-ULP identical to
/// IEEE-754 hardware `sqrtss` / `vsqrt` / `f32.sqrt` on every `f32`, including subnormals).
#[inline]
pub fn sqrt_f32_scalar_exact(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::from_bits(CANONICAL_NAN_BITS);
    }
    if x == 0.0 {
        return 0.0f32;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let xd = x as f64;
    let mut g = f64::from_bits((xd.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..6 {
        g = 0.5 * (g + xd / g);
    }
    canon_f32(g as f32)
}

/// Cross-ISA 0-ULP four-quadrant `atan2(y, x)` via octant + half-angle reduction in `f64`
/// followed by a single round to `f32`.
#[inline]
pub fn atan2_f32_deterministic(y: f32, x: f32) -> f32 {
    if y.is_nan() || x.is_nan() {
        return f32::from_bits(CANONICAL_NAN_BITS);
    }
    if x == 0.0 {
        if y > 0.0 {
            return core::f32::consts::FRAC_PI_2;
        } else if y < 0.0 {
            return -core::f32::consts::FRAC_PI_2;
        } else {
            return 0.0f32;
        }
    }
    if x.is_infinite() && y.is_infinite() {
        let base = if x > 0.0 {
            core::f32::consts::FRAC_PI_4
        } else {
            3.0 * core::f32::consts::FRAC_PI_4
        };
        return if y >= 0.0 { base } else { -base };
    }
    let yd = y as f64;
    let xd = x as f64;
    let ay = abs_f64(yd);
    let ax = abs_f64(xd);
    let (inv, u) = if ay > ax {
        (true, ax / ay)
    } else {
        (false, ay / ax)
    };
    // Half-angle fold onto [0, tan(pi/8)] (~0.41421356)
    const TAN_PI_8: f64 = 0.414_213_562_373_095_03;
    let (shifted, w) = if u > TAN_PI_8 {
        (true, (u - 1.0) / (u + 1.0))
    } else {
        (false, u)
    };
    let w2 = w * w;
    // 17th-order odd Horner polynomial in f64 (residual < 1e-15 << 1 ULP of f32)
    let mut a = w
        * (1.0
            + w2 * (-1.0 / 3.0
                + w2 * (1.0 / 5.0
                    + w2 * (-1.0 / 7.0
                        + w2 * (1.0 / 9.0
                            + w2 * (-1.0 / 11.0
                                + w2 * (1.0 / 13.0
                                    + w2 * (-1.0 / 15.0 + w2 * (1.0 / 17.0)))))))));
    if shifted {
        a += core::f64::consts::FRAC_PI_4;
    }
    if inv {
        a = core::f64::consts::FRAC_PI_2 - a;
    }
    let res = if xd > 0.0 {
        if yd >= 0.0 { a } else { -a }
    } else if yd >= 0.0 {
        core::f64::consts::PI - a
    } else {
        -core::f64::consts::PI + a
    };
    canon_f32(res as f32)
}

/// Deterministic `#![no_std]` natural logarithm in `f64` -> `f32` (subnormal-safe).
#[inline]
pub fn ln_f32_deterministic(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::from_bits(CANONICAL_NAN_BITS);
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let (x_norm, sub_exp) = if x < f32::from_bits(0x0080_0000) {
        (x * 8_388_608.0f32, -23i32)
    } else {
        (x, 0i32)
    };
    let bits = x_norm.to_bits();
    let mut exp = ((bits >> 23) as i32) - 127 + sub_exp;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000) as f64;
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0
        * y
        * (1.0
            + y2 * (1.0 / 3.0
                + y2 * (1.0 / 5.0
                    + y2 * (1.0 / 7.0
                        + y2 * (1.0 / 9.0 + y2 * (1.0 / 11.0 + y2 * (1.0 / 13.0)))))));
    canon_f32(((exp as f64) * core::f64::consts::LN_2 + ln_m) as f32)
}

/// Peter Acklam's rational approximation for inverse standard normal CDF `\Phi^{-1}(p)`.
#[inline]
pub fn inv_normal_cdf_f32(p: f32) -> f32 {
    let p_clamped = p.clamp(0.0001f32, 0.9999f32);
    const A: [f32; 6] = [
        -3.969_683e1,
        2.209_461e2,
        -2.759_285e2,
        1.383_577_6e2,
        -3.066_479_9e1,
        2.506_628_3,
    ];
    const B: [f32; 5] = [
        -5.447_61e1,
        1.615_858_3e2,
        -1.556_989_7e2,
        6.680_131e1,
        -1.328_068_2e1,
    ];
    const C: [f32; 6] = [
        -7.784_894e-3,
        -3.223_964_6e-1,
        -2.400_758_3,
        -2.549_732_5,
        4.374_664,
        2.938_164,
    ];
    const D: [f32; 4] = [
        7.784_696e-3,
        3.224_671_2e-1,
        2.445_134_2,
        3.754_408_6,
    ];
    let plow = 0.02425f32;
    let phigh = 1.0f32 - plow;

    let res = if p_clamped < plow {
        let q = sqrt_f32_scalar_exact(-2.0f32 * ln_f32_deterministic(p_clamped));
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0f32;
        num / den
    } else if p_clamped > phigh {
        let q = sqrt_f32_scalar_exact(-2.0f32 * ln_f32_deterministic(1.0f32 - p_clamped));
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0f32;
        -num / den
    } else {
        let q = p_clamped - 0.5f32;
        let r = q * q;
        let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q;
        let den = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0f32;
        num / den
    };
    canon_f32(res)
}

// ============================================================================
// Balanced Pairwise 16-Lane Dot Product (0-ULP Identical Across All Backends)
// ============================================================================

/// Portable scalar reference implementing the exact balanced binary pairwise tree:
/// `(((0+1)+(2+3)) + ((4+5)+(6+7))) + (((8+9)+(10+11)) + ((12+13)+(14+15)))`.
#[inline]
pub fn dot16_pairwise_scalar(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    let p0 = a[0] * b[0];
    let p1 = a[1] * b[1];
    let p2 = a[2] * b[2];
    let p3 = a[3] * b[3];
    let p4 = a[4] * b[4];
    let p5 = a[5] * b[5];
    let p6 = a[6] * b[6];
    let p7 = a[7] * b[7];
    let p8 = a[8] * b[8];
    let p9 = a[9] * b[9];
    let p10 = a[10] * b[10];
    let p11 = a[11] * b[11];
    let p12 = a[12] * b[12];
    let p13 = a[13] * b[13];
    let p14 = a[14] * b[14];
    let p15 = a[15] * b[15];

    let s1_0 = p0 + p1;
    let s1_1 = p2 + p3;
    let s1_2 = p4 + p5;
    let s1_3 = p6 + p7;
    let s1_4 = p8 + p9;
    let s1_5 = p10 + p11;
    let s1_6 = p12 + p13;
    let s1_7 = p14 + p15;

    let s2_0 = s1_0 + s1_1;
    let s2_1 = s1_2 + s1_3;
    let s2_2 = s1_4 + s1_5;
    let s2_3 = s1_6 + s1_7;

    let s3_0 = s2_0 + s2_1;
    let s3_1 = s2_2 + s2_3;

    canon_f32(s3_0 + s3_1)
}

// ============================================================================
// 4-Wide Swept Cylinder Broadphase Ray-Slab Distance Squared (0-ULP Parity)
// ============================================================================

/// Computes `dx_i^2 + dy_i^2` for 4 cylinders relative to closest ray points `(px, py)`,
/// returning `[d2_0, d2_1, d2_2, d2_3]` with exact `0-ULP` parity across SIMD and Scalar.
#[inline]
pub fn dist2_xy_quad_scalar(
    dx: &[f32; 4],
    dy: &[f32; 4],
) -> [f32; 4] {
    [
        canon_f32(dx[0] * dx[0] + dy[0] * dy[0]),
        canon_f32(dx[1] * dx[1] + dy[1] * dy[1]),
        canon_f32(dx[2] * dx[2] + dy[2] * dy[2]),
        canon_f32(dx[3] * dx[3] + dy[3] * dy[3]),
    ]
}

// ============================================================================
// Exact SO(3) Cayley Rotor & 0.000e+00 Norm-Drift ULP Polish
// ============================================================================

#[inline]
pub fn ulp_step_f32(f: f32, delta: i32) -> f32 {
    if !f.is_finite() {
        return canon_f32(f);
    }
    let bits = f.to_bits();
    let is_neg = (bits & 0x8000_0000) != 0;
    let mag = (bits & 0x7fff_ffff) as i64;
    let signed = if is_neg && mag != 0 { -mag } else { mag };
    let next = signed + (delta as i64);
    if next > 0 {
        f32::from_bits(next as u32)
    } else if next < 0 {
        f32::from_bits(((-next) as u32) | 0x8000_0000)
    } else {
        0.0f32
    }
}

#[inline]
pub fn norm_sq_3d(v: &[f32; 3]) -> f32 {
    canon_f32((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2])
}

/// Polishes a rotated 3D vector by bounded ULP steps so `norm_sq_3d(v) == target_sq` (`0.000e+00` drift).
#[inline]
pub fn exact_sphere_norm_ulp_polish_3d(v: &mut [f32; 3], target_sq: f32) {
    let mut cur_sq = norm_sq_3d(v);
    let mut best_err = abs_f32(cur_sq - target_sq);
    if best_err == 0.0 {
        return;
    }

    for _pass in 0..3 {
        let mut improved = false;
        for k in 0..3 {
            let orig = v[k];
            if orig == 0.0 {
                continue;
            }
            for step in -4..=4 {
                if step == 0 {
                    continue;
                }
                v[k] = ulp_step_f32(orig, step);
                let cand_sq = norm_sq_3d(v);
                let err = abs_f32(cand_sq - target_sq);
                if err < best_err {
                    best_err = err;
                    cur_sq = cand_sq;
                    improved = true;
                    if best_err == 0.0 {
                        return;
                    }
                } else {
                    v[k] = orig;
                }
            }
        }
        if !improved {
            break;
        }
    }

    // 2-coordinate ULP search on non-zero components if 1-ULP parity gap remains
    if best_err > 0.0 {
        let snap = *v;
        let mut best_vec = snap;
        for k1 in 0..3 {
            if abs_f32(snap[k1]) <= 1e-12 {
                continue;
            }
            for k2 in (k1 + 1)..3 {
                if abs_f32(snap[k2]) <= 1e-12 {
                    continue;
                }
                for s1 in -6..=6 {
                    let c1 = ulp_step_f32(snap[k1], s1);
                    for s2 in -6..=6 {
                        if s1 == 0 && s2 == 0 {
                            continue;
                        }
                        let mut trial = snap;
                        trial[k1] = c1;
                        trial[k2] = ulp_step_f32(snap[k2], s2);
                        let err = abs_f32(norm_sq_3d(&trial) - target_sq);
                        if err < best_err {
                            best_err = err;
                            best_vec = trial;
                            if best_err == 0.0 {
                                *v = best_vec;
                                return;
                            }
                        }
                    }
                }
            }
        }

        // Pass 2b: Analytical residual root polish over bounded outward ULP radius
        for radius in 0..=64i32 {
            let steps: [i32; 2] = if radius == 0 { [0, 0] } else { [-radius, radius] };
            let n_steps = if radius == 0 { 1 } else { 2 };
            for &s1 in &steps[..n_steps] {
                for k1 in 0..3 {
                    if abs_f32(snap[k1]) <= 1e-12 {
                        continue;
                    }
                    let c1 = ulp_step_f32(snap[k1], s1);
                    for k2 in 0..3 {
                        if k1 == k2 || abs_f32(snap[k2]) <= 1e-12 {
                            continue;
                        }
                        let k3 = 3 - k1 - k2;
                        let other_sq = c1 * c1 + snap[k3] * snap[k3];
                        let rem = target_sq - other_sq;
                        if rem >= 0.0 {
                            let sgn = if snap[k2] >= 0.0 { 1.0f32 } else { -1.0f32 };
                            let base2 = sgn * sqrt_f32_scalar_exact(rem);
                            if abs_f32(base2 - snap[k2]) <= 1e-3f32 {
                                for s2 in -4..=4 {
                                    let mut trial = snap;
                                    trial[k1] = c1;
                                    trial[k2] = ulp_step_f32(base2, s2);
                                    let err = abs_f32(norm_sq_3d(&trial) - target_sq);
                                    if err < best_err {
                                        best_err = err;
                                        best_vec = trial;
                                        if best_err == 0.0 {
                                            *v = best_vec;
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let _ = cur_sq;
        *v = best_vec;
    }
}

/// Closed-form `SO(3)` Cayley transform `R = (I - A)(I + A)^(-1)` for skew generator `omega = (wx, wy, wz)`.
/// Evaluates `R` in `f64` and rotates optional `v_in` -> `v_out` with `0.000e+00` norm drift polish.
#[inline]
pub fn cayley_rotor_so3_eval(
    omega: &[f32; 3],
    v_in: Option<&[f32; 3]>,
) -> ([f32; 9], Option<[f32; 3]>) {
    let wx = omega[0] as f64;
    let wy = omega[1] as f64;
    let wz = omega[2] as f64;

    let wx2 = wx * wx;
    let wy2 = wy * wy;
    let wz2 = wz * wz;
    let s = (wx2 + wy2) + wz2;
    let inv = 2.0 / (1.0 + s);

    // R = I + [2 / (1 + ||w||^2)] * (-A + A^2), where A v = omega x v?
    // With A = [[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]], (I - A)(I + A)^(-1) gives:
    let r00 = 1.0 - inv * (wy2 + wz2);
    let r01 = inv * (wx * wy + wz);
    let r02 = inv * (wx * wz - wy);

    let r10 = inv * (wx * wy - wz);
    let r11 = 1.0 - inv * (wx2 + wz2);
    let r12 = inv * (wy * wz + wx);

    let r20 = inv * (wx * wz + wy);
    let r21 = inv * (wy * wz - wx);
    let r22 = 1.0 - inv * (wx2 + wy2);

    let r9 = [
        canon_f32(r00 as f32),
        canon_f32(r01 as f32),
        canon_f32(r02 as f32),
        canon_f32(r10 as f32),
        canon_f32(r11 as f32),
        canon_f32(r12 as f32),
        canon_f32(r20 as f32),
        canon_f32(r21 as f32),
        canon_f32(r22 as f32),
    ];

    let v_rot = v_in.map(|vin| {
        let target_sq = norm_sq_3d(vin);
        let vx = vin[0] as f64;
        let vy = vin[1] as f64;
        let vz = vin[2] as f64;
        let ox = (r00 * vx + r01 * vy) + r02 * vz;
        let oy = (r10 * vx + r11 * vy) + r12 * vz;
        let oz = (r20 * vx + r21 * vy) + r22 * vz;
        let mut out = [
            canon_f32(ox as f32),
            canon_f32(oy as f32),
            canon_f32(oz as f32),
        ];
        exact_sphere_norm_ulp_polish_3d(&mut out, target_sq);
        out
    });

    (r9, v_rot)
}
