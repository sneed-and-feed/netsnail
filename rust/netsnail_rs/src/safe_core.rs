//! Pure safe-Rust computational and state-machine core (`#![forbid(unsafe_code)]`) for `netsnail_rs`.
//!
//! Provides bounds-checked, typed-reference entry points for every NetSnail causal twin kernel,
//! delegating hardware SIMD leaf operations exclusively to [`crate::simd`]. Every domain module
//! (`math`, `jitter_morse`, `kinematics`, `map_bvh`, `ballistics`, `replication`) also compiles
//! under `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use crate::arena::{
    hash_arena_canonical, AcousticImpulse, ClientInputCmd, HitRecordOut, NetTwinArena,
    PlayerPoseSnapshot, PlayerTickState, QuantizedEntityState, TierACylinder, NT_MAX_PLAYERS,
    NT_STANCE_ACTIVE, NT_STANCE_GROUNDED,
};
use crate::ballistics::{
    default_plate_material_bits_u64, resolve_subtick_fire_impl, DEFAULT_INTACT_PLATE_MASK,
};
use crate::jitter_morse::{compute_effective_rewind_ticks, ingest_client_cmd_impl};
use crate::kinematics::{
    client_reconcile_impl, push_server_acoustic_emitter, quantize_player_state,
    state_to_pose_snapshot, step_arena_kinematics,
};
use crate::map_bvh::populate_default_raid_map;
use crate::math::{canon_f32, cayley_rotor_so3_eval};
use crate::replication::{
    pack_client_datagram_impl, pack_client_datagram_readonly_impl, unpack_client_datagram_impl,
};
use crate::simd::dot16_pairwise_dispatch;

// Re-export pure mathematical & domain primitives for direct PBT and Rust callers.
pub use crate::ballistics::{
    intersect_ray_subtick_capsule, lerp_yaw_q15_shortest, map_hit_to_30_plate_zone,
    resolve_30_plate_zone, weapon_profile,
};
pub use crate::hilbert3d::{
    axes_to_transpose_3d, hilbert2d_decode, hilbert2d_encode, hilbert3d_decode, hilbert3d_encode,
    transpose_to_axes_3d, voxel_hilbert3d_decode, voxel_hilbert3d_index, HILBERT3D_MAX_BITS,
};
pub use crate::jitter_morse::{circular_tick_age, circular_tick_is_newer};
pub use crate::kinematics::{clip_velocity_plane, collide_and_slide_3d, step_single_player_kinematics};
pub use crate::map_bvh::{
    add_brush_aabb, add_portal_aperture, compute_anonymous_acoustic_arrival, get_voxel_bit,
    get_voxel_bit_hilbert3d, has_line_of_sight, is_capsule_100pct_occluded,
    is_reachability_ball_visible, pack_voxel_grid_hilbert3d, raycast_hard_cover,
    raycast_hard_cover_bvh, rebuild_static_bvh, safe_inv_dir, set_voxel_bit,
    voxel_dda_any_occupied,
};
pub use crate::math::{
    abs_f32, abs_f64, atan2_f32_deterministic, cos_q15_deterministic, dist2_xy_quad_scalar,
    dot16_pairwise_scalar, exact_sphere_norm_ulp_polish_3d, inv_normal_cdf_f32,
    ln_f32_deterministic, norm_sq_3d, sin_q15_deterministic, sqrt_f32_deterministic,
    sqrt_f32_scalar_exact, ulp_step_f32,
};

/// Safe Rust entry point for `nt_load_default_raid_map`.
pub fn load_default_raid_map(arena: &mut NetTwinArena) -> i32 {
    populate_default_raid_map(&mut arena.static_voxel_bvh);
    arena.telemetry_and_header.state_digest_u64 = hash_arena_canonical(arena);
    0
}

/// Safe Rust entry point for `nt_spawn_player`.
/// Rejects out-of-range `player_id` (`>= 64`) or non-finite coordinates `(x, y, z)`.
pub fn spawn_player(
    arena: &mut NetTwinArena,
    player_id: u32,
    x: f32,
    y: f32,
    z: f32,
    yaw_q15: i16,
) -> i32 {
    let pid = player_id as usize;
    if pid >= NT_MAX_PLAYERS || !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return -1;
    }
    let cur_slot = (arena.telemetry_and_header.server_tick as usize) & 63;

    let clean_x = canon_f32(x);
    let clean_y = canon_f32(y);
    let clean_z = canon_f32(z.max(0.0f32));

    let pstate = PlayerTickState {
        pos: [clean_x, clean_y, clean_z],
        vel: [0.0f32; 3],
        yaw_q15,
        pitch_q15: 0,
        lean_q15: 0,
        stance_flags: NT_STANCE_ACTIVE | NT_STANCE_GROUNDED,
        cayley_gen_q15: [0; 3],
        stamina_q15: 32767,
        health_q8: 25600, // 100.0 HP in Q8.8
        team_id: (pid & 1) as u8,
        weapon_id: 0,
        plate_intact_mask: DEFAULT_INTACT_PLATE_MASK,
        plate_material_bits: default_plate_material_bits_u64(),
        plate_hp_pools_q8: [12800, 20480, 17920, 10240],
    };
    let cyl = TierACylinder {
        x: clean_x,
        y: clean_y,
        z_base: clean_z,
        rad_height: TierACylinder::pack_rad_height(350, 1800),
    };
    let qstate: QuantizedEntityState = quantize_player_state(&pstate);

    arena.tier_b_poses_plates[cur_slot][pid] = pstate;
    arena.tier_a_cylinders[cur_slot][pid] = cyl;
    arena.client_baseline_snapshots.quantized_ring[cur_slot][pid] = qstate;
    arena.telemetry_and_header.active_player_mask |= 1u64 << pid;
    arena.telemetry_and_header.state_digest_u64 = hash_arena_canonical(arena);
    0
}

/// Safe Rust entry point for `nt_get_player_pose`.
pub fn get_player_pose(arena: &NetTwinArena, player_id: u32) -> Result<PlayerPoseSnapshot, i32> {
    let pid = player_id as usize;
    if pid >= NT_MAX_PLAYERS {
        return Err(-1);
    }
    let cur_slot = (arena.telemetry_and_header.server_tick as usize) & 63;
    if (arena.telemetry_and_header.active_player_mask & (1u64 << pid)) == 0 {
        return Ok(PlayerPoseSnapshot::default());
    }
    Ok(state_to_pose_snapshot(&arena.tier_b_poses_plates[cur_slot][pid]))
}

/// Safe Rust entry point for `nt_set_player_rtt_ticks`.
pub fn set_player_rtt_ticks(arena: &mut NetTwinArena, player_id: u32, rtt_ticks: u32) -> i32 {
    let pid = player_id as usize;
    if pid >= NT_MAX_PLAYERS {
        return -1;
    }
    let clamped = rtt_ticks.clamp(1, 64);
    let g = &mut arena.client_jitter_gates[pid];
    g.est_rtt_ticks = clamped;
    g.clamped_rewind_max_ticks = compute_effective_rewind_ticks(
        clamped,
        g.morse_impulse_last,
        g.quarantine_ticks_remaining > 0,
        32,
    );
    0
}

/// Safe Rust entry point for `nt_emit_acoustic_event`.
pub fn emit_acoustic_event(
    arena: &mut NetTwinArena,
    source_player_id: u32,
    pos: [f32; 3],
    bands: [u8; 4],
) -> i32 {
    if (source_player_id as usize) >= NT_MAX_PLAYERS
        || !pos[0].is_finite()
        || !pos[1].is_finite()
        || !pos[2].is_finite()
    {
        return -1;
    }
    push_server_acoustic_emitter(arena, source_player_id, pos, 24.0f32, bands);
    0
}

/// Safe Rust entry point for `nt_ingest_client_cmd`.
pub fn ingest_client_cmd(arena: &mut NetTwinArena, player_id: u32, cmd: &ClientInputCmd) -> i32 {
    ingest_client_cmd_impl(arena, player_id, cmd)
}

/// Safe Rust entry point for `nt_step_kinematics`.
pub fn step_kinematics(arena: &mut NetTwinArena) -> i32 {
    step_arena_kinematics(arena)
}

/// Safe Rust entry point for `nt_client_reconcile`.
pub fn client_reconcile(
    arena: &mut NetTwinArena,
    player_id: u32,
    auth_pose: &PlayerPoseSnapshot,
    pending_cmds: &[ClientInputCmd],
) -> Result<PlayerPoseSnapshot, i32> {
    if (player_id as usize) >= NT_MAX_PLAYERS
        || !auth_pose.x.is_finite()
        || !auth_pose.y.is_finite()
        || !auth_pose.z.is_finite()
        || !auth_pose.vx.is_finite()
        || !auth_pose.vy.is_finite()
        || !auth_pose.vz.is_finite()
    {
        return Err(-1);
    }
    let n = pending_cmds.len().min(256);
    Ok(client_reconcile_impl(
        arena,
        player_id,
        auth_pose,
        &pending_cmds[..n],
    ))
}

/// Safe Rust entry point for `nt_resolve_subtick_fire`.
pub fn resolve_subtick_fire(
    arena: &mut NetTwinArena,
    shooter_id: u32,
    fire_cmd: &ClientInputCmd,
) -> Result<HitRecordOut, i32> {
    if (shooter_id as usize) >= NT_MAX_PLAYERS {
        return Err(-1);
    }
    Ok(resolve_subtick_fire_impl(arena, shooter_id, fire_cmd))
}

/// Safe Rust entry point for `nt_pack_client_datagram`.
pub fn pack_client_datagram(
    arena: &mut NetTwinArena,
    observer_id: u32,
    baseline_ack_tick: u32,
    out_mtu_buf: &mut [u8],
) -> i32 {
    pack_client_datagram_impl(arena, observer_id, baseline_ack_tick, out_mtu_buf)
}

/// Safe Rust read-only entry point for `nt_pack_client_datagram_readonly`.
/// Operates purely on `&NetTwinArena` with zero mutation (enables parallel multi-core fan-out).
/// Returns `(packed_bytes, vis_mask)`.
pub fn pack_client_datagram_readonly(
    arena: &NetTwinArena,
    observer_id: u32,
    baseline_ack_tick: u32,
    out_mtu_buf: &mut [u8],
) -> (i32, u64) {
    let (bytes, vis_mask, _, _) =
        pack_client_datagram_readonly_impl(arena, observer_id, baseline_ack_tick, out_mtu_buf);
    (bytes, vis_mask)
}

/// Safe Rust entry point for `nt_unpack_client_datagram`.
pub fn unpack_client_datagram(
    client_arena: &mut NetTwinArena,
    in_mtu_buf: &[u8],
    out_acoustics: Option<&mut [AcousticImpulse]>,
) -> (i32, u32) {
    unpack_client_datagram_impl(client_arena, in_mtu_buf, out_acoustics)
}

/// Safe Rust entry point for `nt_hash_arena_deterministic`.
pub fn hash_arena_deterministic(arena: &NetTwinArena) -> u64 {
    hash_arena_canonical(arena)
}

/// Safe Rust entry point for `nt_dot16_pairwise_f32`.
pub fn dot16_pairwise_f32(a: &[f32; 16], b: &[f32; 16], force_scalar: bool) -> f32 {
    dot16_pairwise_dispatch(a, b, force_scalar)
}

/// Safe Rust entry point for `nt_cayley_rotor_so3_f32`.
/// Rejects non-finite generator `omega` or non-finite input vector `v_in`.
pub fn cayley_rotor_so3_f32(
    omega: &[f32; 3],
    v_in: Option<&[f32; 3]>,
) -> Result<([f32; 9], Option<[f32; 3]>), i32> {
    if !omega[0].is_finite() || !omega[1].is_finite() || !omega[2].is_finite() {
        return Err(-1);
    }
    if let Some(v) = v_in {
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
            return Err(-1);
        }
    }
    Ok(cayley_rotor_so3_eval(omega, v_in))
}
