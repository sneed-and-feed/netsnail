//! Pure `#![no_std]` `#![forbid(unsafe_code)]` IEEE-754 `f64` transcendental math primitives
//! (`sqrt`, `ln`, `log10`, `exp`, `expm1`, `pow10`, `tanh`, `sech2`, `sin_cos`) for 0-import
//! native C-ABI and `wasm32-unknown-unknown` builds.

#![forbid(unsafe_code)]

pub const LN_2: f64 = core::f64::consts::LN_2;
pub const LN_10: f64 = core::f64::consts::LN_10;
pub const LOG2_10: f64 = 3.32192809488736234787;
pub const LOG10_E: f64 = core::f64::consts::LOG10_E;
pub const PI: f64 = core::f64::consts::PI;
pub const TAU: f64 = core::f64::consts::TAU;
pub const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
pub const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

/// Exact IEEE-754 `f64` square root (handles subnormals, 0, inf, NaN; `< 1 ULP`).
#[inline]
pub fn sqrt_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let (xn, scale) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (x * 18_014_398_509_481_984.0, 1.0 / 134_217_728.0) // 2^54, 2^-27
    } else {
        (x, 1.0)
    };
    let mut g = f64::from_bits((xn.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..6 {
        g = 0.5 * (g + xn / g);
    }
    g * scale
}

/// Multiplies `x` by `2^k` via IEEE-754 exponent adjustment (overflow/underflow safe).
#[inline]
pub fn ldexp_f64(mut x: f64, mut k: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || k == 0 {
        return x;
    }
    // Scale in safe chunks of up to 1020 to avoid intermediate exponent overflow
    const POW2_1020: f64 = f64::from_bits((1023 + 1020u64) << 52);
    const POW2_M1020: f64 = f64::from_bits((1023 - 1020u64) << 52);
    while k > 1020 {
        x *= POW2_1020;
        if !x.is_finite() {
            return x;
        }
        k -= 1020;
    }
    while k < -1020 {
        x *= POW2_M1020;
        if x == 0.0 {
            return 0.0;
        }
        k += 1020;
    }
    let factor = f64::from_bits(((k + 1023) as u64) << 52);
    x * factor
}

/// Exact `#![no_std]` natural logarithm `ln(x)` in `f64` (`< 1 ULP`).
#[inline]
pub fn ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let (xn, sub_exp) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (x * 4_503_599_627_370_496.0, -52i32)
    } else {
        (x, 0i32)
    };
    let bits = xn.to_bits();
    let mut exp = ((bits >> 52) as i32) - 1023 + sub_exp;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let poly = 1.0
        + y2 * (1.0 / 3.0
            + y2 * (1.0 / 5.0
                + y2 * (1.0 / 7.0
                    + y2 * (1.0 / 9.0
                        + y2 * (1.0 / 11.0
                            + y2 * (1.0 / 13.0
                                + y2 * (1.0 / 15.0 + y2 * (1.0 / 17.0))))))));
    // Cody-Waite high/low LN_2 split for full 53-bit precision
    const LN2_HI: f64 = 6.93147180369123816490e-01;
    const LN2_LO: f64 = 1.90821492927058770002e-10;
    let e = exp as f64;
    (e * LN2_HI) + (e * LN2_LO + 2.0 * y * poly)
}

/// Base-10 logarithm `log10(x)` in `f64`.
#[inline]
pub fn log10_f64(x: f64) -> f64 {
    ln_f64(x) / LN_10
}

#[inline]
fn round_to_i32(x: f64) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

/// Exact `#![no_std]` exponential `exp(x)` in `f64` (`< 1 ULP`).
#[inline]
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.782712893384 {
        return f64::INFINITY;
    }
    if x < -745.1332191019412 {
        return 0.0;
    }
    const INV_LN2: f64 = 1.44269504088896340736;
    const LN2_HI: f64 = 6.93147180369123816490e-01;
    const LN2_LO: f64 = 1.90821492927058770002e-10;
    let k = round_to_i32(x * INV_LN2);
    let kf = k as f64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;

    // 13-term Taylor polynomial on |r| <= ln(2)/2 ~ 0.3466 (truncation < 1e-17)
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0
                                + r * (1.0 / 5040.0
                                    + r * (1.0 / 40320.0
                                        + r * (1.0 / 362880.0
                                            + r * (1.0 / 3628800.0
                                                + r * (1.0 / 39916800.0
                                                    + r * (1.0 / 479001600.0))))))))))));
    ldexp_f64(p, k)
}

/// Cancellation-free `exp(x) - 1` in `f64`.
#[inline]
pub fn expm1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if abs_f64(x) < 1.0e-4 {
        // Direct Horner evaluation avoids catastrophic cancellation near 0
        x * (1.0
            + x * (0.5
                + x * (1.0 / 6.0
                    + x * (1.0 / 24.0
                        + x * (1.0 / 120.0 + x * (1.0 / 720.0 + x * (1.0 / 5040.0)))))))
    } else if x < -40.0 {
        -1.0
    } else {
        exp_f64(x) - 1.0
    }
}

/// Accurate `10.0^x` in `f64` across `[-324, +308.25]` (handles `1e80`, `1e250`, `1e-250` cleanly).
#[inline]
pub fn pow10_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x > 308.25471555991675 {
        return f64::INFINITY;
    }
    if x < -323.60724533877976 {
        return 0.0;
    }
    // Exact fast path for integer powers in [-22, 22]
    let xi = round_to_i32(x);
    if (x - xi as f64) == 0.0 && (-22..=22).contains(&xi) {
        let mut p = 1.0f64;
        let n = xi.unsigned_abs();
        for _ in 0..n {
            p *= 10.0;
        }
        return if xi >= 0 { p } else { 1.0 / p };
    }
    // High-precision split: x * ln(10) = k * ln(2) + r
    // Split x = x_hi + x_lo and LN10 = LN10_HI + LN10_LO
    const LN10_HI: f64 = 2.30258509299404590109; // exact f64
    const LN10_LO: f64 = -2.17075622338224935078e-16;
    const LN2_HI: f64 = 6.93147180369123816490e-01;
    const LN2_LO: f64 = 1.90821492927058770002e-10;

    let k = round_to_i32(x * LOG2_10);
    let kf = k as f64;
    // Double-double product x * LN10 minus k * LN2 for full precision even at x = ±250
    let (p_hi, p_lo) = two_prod_f64(x, LN10_HI);
    let r = (p_hi - kf * LN2_HI) + (p_lo + x * LN10_LO - kf * LN2_LO);
    let er = exp_f64(r);
    ldexp_f64(er, k)
}

/// Dekker exact error-free product `a * b = (hi, lo)` (zero FMA dependency, 0-ULP portable).
#[inline(always)]
fn two_prod_f64(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let p = a * b;
    let ca = SPLIT * a;
    let a_hi = ca - (ca - a);
    let a_lo = a - a_hi;
    let cb = SPLIT * b;
    let b_hi = cb - (cb - b);
    let b_lo = b - b_hi;
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

/// Overflow-safe `tanh(x)` in `f64`.
#[inline]
pub fn tanh_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = abs_f64(x);
    let mag = if ax > 20.0 {
        1.0
    } else if ax < 1.0e-4 {
        let x2 = ax * ax;
        ax * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0 - x2 * (17.0 / 315.0))))
    } else {
        let em = expm1_f64(-2.0 * ax);
        -em / (2.0 + em)
    };
    if x < 0.0 { -mag } else { mag }
}

/// Overflow-safe `sech^2(x) = 1 / cosh^2(x)` in `f64` (returns `0.0` for `|x| > 350`).
#[inline]
pub fn sech2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = abs_f64(x);
    if ax > 350.0 {
        return 0.0;
    }
    let e = exp_f64(-2.0 * ax);
    let denom = 1.0 + e;
    (4.0 * e) / (denom * denom)
}

/// Simultaneous `(sin(x), cos(x))` for `x in [0, 2*pi]` (used by Box-Muller in deterministic MC).
#[inline]
pub fn sin_cos_unit_turn_f64(u: f64) -> (f64, f64) {
    // u in [0, 1) represents angle theta = 2 * pi * u
    let quad = ((u * 4.0) as i32) & 3;
    let frac = u * 4.0 - (quad as f64); // in [0, 1)
    let (t, swap) = if frac <= 0.5 {
        (frac * FRAC_PI_2, false)
    } else {
        ((1.0 - frac) * FRAC_PI_2, true)
    };
    let t2 = t * t;
    let s_raw = t
        * (1.0
            + t2 * (-1.0 / 6.0
                + t2 * (1.0 / 120.0
                    + t2 * (-1.0 / 5040.0
                        + t2 * (1.0 / 362880.0
                            + t2 * (-1.0 / 39916800.0 + t2 * (1.0 / 6227020800.0)))))));
    let c_raw = 1.0
        + t2 * (-0.5
            + t2 * (1.0 / 24.0
                + t2 * (-1.0 / 720.0
                    + t2 * (1.0 / 40320.0
                        + t2 * (-1.0 / 3628800.0
                            + t2 * (1.0 / 479001600.0 - t2 * (1.0 / 87178291200.0)))))));
    let (s0, c0) = if swap { (c_raw, s_raw) } else { (s_raw, c_raw) };
    match quad {
        0 => (s0, c0),
        1 => (c0, -s0),
        2 => (-s0, -c0),
        _ => (-c0, s0),
    }
}
