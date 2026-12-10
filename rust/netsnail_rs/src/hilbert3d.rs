// SPDX-License-Identifier: CC0-1.0
//! Clean-room textbook Skilling (2004) 3D Hilbert curve encoder/decoder and anisotropic
//! `128x128x16` voxel-brick Hilbert locality mapper (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Reference: John Skilling, "Programming the Hilbert curve", *AIP Conference Proceedings*
//! 707, pp. 381–387 (2004).
//!
//! Guarantees:
//! - Exact bijection between `[0, 2^bits)^3` and `[0, 2^(3*bits))` for `1 <= bits <= 21`.
//! - Strict unit-step Manhattan adjacency: `L1(decode(h), decode(h + 1)) == 1` for every `h`.
//! - Exact compact bijection between `netsnail`'s `128x128x16` (`262,144`) voxel grid and
//!   `[0, 262_144)` via an `8x8` 2D Hilbert macro-tile of `16x16x16` 3D Skilling Hilbert cubes
//!   (each 64-bit word holds a complete `4x4x4` spatial voxel brick; each 64-byte cache line
//!   holds a complete `8x8x8` spatial octant).

#![forbid(unsafe_code)]

use crate::map_bvh::{VOXEL_NX, VOXEL_NY, VOXEL_NZ};

/// Maximum bits per axis supported by 64-bit 3D Hilbert index (`3 * 21 = 63` bits).
pub const HILBERT3D_MAX_BITS: u32 = 21;

/// Textbook Skilling (2004) 3D axes-to-transpose transform (`N = 3`).
#[inline]
pub fn axes_to_transpose_3d(mut x: [u32; 3], bits: u32) -> [u32; 3] {
    if bits == 0 || bits > HILBERT3D_MAX_BITS {
        return [0, 0, 0];
    }
    let m: u32 = 1u32 << (bits - 1);

    // Inverse undo excess work from MSB down to bit 1
    let mut q = m;
    while q > 1 {
        let p = q - 1;
        for i in 0..3 {
            if (x[i] & q) != 0 {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
        q >>= 1;
    }

    // Gray encode across the 3 axes
    x[1] ^= x[0];
    x[2] ^= x[1];

    let mut t = 0u32;
    let mut q2 = m;
    while q2 > 1 {
        if (x[2] & q2) != 0 {
            t ^= q2 - 1;
        }
        q2 >>= 1;
    }
    x[0] ^= t;
    x[1] ^= t;
    x[2] ^= t;
    x
}

/// Textbook Skilling (2004) 3D transpose-to-axes inverse transform (`N = 3`).
#[inline]
pub fn transpose_to_axes_3d(mut x: [u32; 3], bits: u32) -> [u32; 3] {
    if bits == 0 || bits > HILBERT3D_MAX_BITS {
        return [0, 0, 0];
    }
    // Undo Gray code across the 3 axes
    let t = x[2] >> 1;
    x[2] ^= x[1];
    x[1] ^= x[0];
    x[0] ^= t;

    // Undo excess work from bit 1 up to bit (bits - 1)
    let n: u32 = 1u32 << bits;
    let mut q = 2u32;
    while q != n {
        let p = q - 1;
        for i in (0..3).rev() {
            if (x[i] & q) != 0 {
                x[0] ^= p;
            } else {
                let sw = (x[0] ^ x[i]) & p;
                x[0] ^= sw;
                x[i] ^= sw;
            }
        }
        q <<= 1;
    }
    x
}

/// Encodes 3D integer coordinates `(x, y, z) in [0, 2^bits)^3` into a 64-bit Skilling 3D
/// Hilbert curve index `h in [0, 2^(3*bits))` (`1 <= bits <= 21`).
#[inline]
pub fn hilbert3d_encode(x: u32, y: u32, z: u32, bits: u32) -> u64 {
    if bits == 0 || bits > HILBERT3D_MAX_BITS {
        return 0;
    }
    let mask = (1u32 << bits) - 1;
    let tx = axes_to_transpose_3d([x & mask, y & mask, z & mask], bits);
    let mut h = 0u64;
    let mut k = 0u32;
    while k < bits {
        let shift = 3 * k;
        h |= (((tx[0] >> k) & 1) as u64) << (shift + 2);
        h |= (((tx[1] >> k) & 1) as u64) << (shift + 1);
        h |= (((tx[2] >> k) & 1) as u64) << shift;
        k += 1;
    }
    h
}

/// Decodes a 64-bit Skilling 3D Hilbert curve index `h in [0, 2^(3*bits))` back to `[x, y, z]`
/// (`1 <= bits <= 21`).
#[inline]
pub fn hilbert3d_decode(h: u64, bits: u32) -> [u32; 3] {
    if bits == 0 || bits > HILBERT3D_MAX_BITS {
        return [0, 0, 0];
    }
    let mut tx = [0u32; 3];
    let mut k = 0u32;
    while k < bits {
        let shift = 3 * k;
        tx[0] |= (((h >> (shift + 2)) & 1) as u32) << k;
        tx[1] |= (((h >> (shift + 1)) & 1) as u32) << k;
        tx[2] |= (((h >> shift) & 1) as u32) << k;
        k += 1;
    }
    transpose_to_axes_3d(tx, bits)
}

/// Textbook Skilling (2004) 2D Hilbert encoder (`N = 2`, `1 <= bits <= 16`) used for macro-tile
/// ordering of the `8x8` (`3`-bit) columns of `16x16x16` voxel bricks.
#[inline]
pub fn hilbert2d_encode(x: u32, y: u32, bits: u32) -> u32 {
    if bits == 0 || bits > 16 {
        return 0;
    }
    let mask = (1u32 << bits) - 1;
    let mut a = [x & mask, y & mask];
    let m = 1u32 << (bits - 1);
    let mut q = m;
    while q > 1 {
        let p = q - 1;
        for i in 0..2 {
            if (a[i] & q) != 0 {
                a[0] ^= p;
            } else {
                let t = (a[0] ^ a[i]) & p;
                a[0] ^= t;
                a[i] ^= t;
            }
        }
        q >>= 1;
    }
    a[1] ^= a[0];
    let mut t = 0u32;
    let mut q2 = m;
    while q2 > 1 {
        if (a[1] & q2) != 0 {
            t ^= q2 - 1;
        }
        q2 >>= 1;
    }
    a[0] ^= t;
    a[1] ^= t;

    let mut h = 0u32;
    let mut k = 0u32;
    while k < bits {
        let shift = 2 * k;
        h |= ((a[0] >> k) & 1) << (shift + 1);
        h |= ((a[1] >> k) & 1) << shift;
        k += 1;
    }
    h
}

/// Textbook Skilling (2004) 2D Hilbert decoder (`N = 2`, `1 <= bits <= 16`).
#[inline]
pub fn hilbert2d_decode(h: u32, bits: u32) -> [u32; 2] {
    if bits == 0 || bits > 16 {
        return [0, 0];
    }
    let mut a = [0u32; 2];
    let mut k = 0u32;
    while k < bits {
        let shift = 2 * k;
        a[0] |= ((h >> (shift + 1)) & 1) << k;
        a[1] |= ((h >> shift) & 1) << k;
        k += 1;
    }
    let t = a[1] >> 1;
    a[1] ^= a[0];
    a[0] ^= t;
    let n = 1u32 << bits;
    let mut q = 2u32;
    while q != n {
        let p = q - 1;
        for i in (0..2).rev() {
            if (a[i] & q) != 0 {
                a[0] ^= p;
            } else {
                let sw = (a[0] ^ a[i]) & p;
                a[0] ^= sw;
                a[i] ^= sw;
            }
        }
        q <<= 1;
    }
    a
}

/// Compact bijective 3D Hilbert locality index for `netsnail`'s anisotropic `128x128x16`
/// voxel grid (`[0, 262_144)`).
///
/// Decomposes `(ix, iy, iz)` into:
/// - `tile_h = hilbert2d_encode(ix >> 4, iy >> 4, 3)` (`8x8` macro-columns -> 6 bits)
/// - `local_h = hilbert3d_encode(ix & 15, iy & 15, iz & 15, 4)` (`16x16x16` cube -> 12 bits)
///
/// Returns `(tile_h << 12) | local_h` in `0..262_144`.
///
/// Each 64-bit word (`index >> 6`) packs a `4x4x4` spatial voxel brick; each 64-byte cache line
/// (`8` `u64` words) packs a full `8x8x8` spatial octant.
#[inline]
pub fn voxel_hilbert3d_index(ix: usize, iy: usize, iz: usize) -> Option<usize> {
    if ix >= VOXEL_NX || iy >= VOXEL_NY || iz >= VOXEL_NZ {
        return None;
    }
    let tile_h = hilbert2d_encode((ix >> 4) as u32, (iy >> 4) as u32, 3) as usize;
    let local_h = hilbert3d_encode((ix & 15) as u32, (iy & 15) as u32, (iz & 15) as u32, 4) as usize;
    Some((tile_h << 12) | local_h)
}

/// Exact inverse of [`voxel_hilbert3d_index`] mapping `idx in 0..262_144` back to `[ix, iy, iz]`.
#[inline]
pub fn voxel_hilbert3d_decode(idx: usize) -> Option<[usize; 3]> {
    if idx >= VOXEL_NX * VOXEL_NY * VOXEL_NZ {
        return None;
    }
    let tile_h = (idx >> 12) as u32;
    let local_h = (idx & 0xFFF) as u64;
    let [tx, ty] = hilbert2d_decode(tile_h, 3);
    let [lx, ly, lz] = hilbert3d_decode(local_h, 4);
    Some([
        ((tx as usize) << 4) | (lx as usize),
        ((ty as usize) << 4) | (ly as usize),
        lz as usize,
    ])
}
