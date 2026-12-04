//! Property-Based Testing (PBT) suite encoding all Lean 4 theorems from
//! `formalization/NetSnail.lean` (Sections 1–6) directly against `netsnail_rs`
//! (`safe_core` + C-ABI `nt_*` entry points).
//!
//! Designed to pass under debug, `--release`, and `cargo +nightly miri test`
//! with 0 UB (`cfg(miri)` scales case counts cleanly; non-panicking `prop_assert!`
//! ensures shrinking works under `panic = "abort"`).

use core::mem::{align_of, offset_of, size_of};
use std::alloc::{alloc_zeroed, dealloc, Layout};

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use netsnail_rs::arena::{
    ClientJitterGate, PlayerTickState, TelemetryAndHeader, TierACylinder, NT_ARENA_ALIGN,
    NT_ARENA_BYTES, NT_BTN_CROUCH, NT_BTN_FIRE, NT_BTN_LEAN_L, NT_BTN_LEAN_R, NT_BTN_SPRINT,
    NT_GATE_GLINT_REJECTED, NT_GATE_LAG_SWITCH_QUARANTINED, NT_GATE_NOMINAL,
    NT_GATE_PENDING_IMPULSE, NT_GATE_STEP_MANEUVER, NT_HIT_FLAG_HIT,
    NT_HIT_FLAG_OCCLUDER_CUTOFF_REJECTED, NT_MAX_PLAYERS, NT_MTU_CEILING_BYTES, NT_STANCE_ACTIVE,
    NT_STANCE_MASK_7BIT,
};
use netsnail_rs::ballistics::sweep_cylinders_quad_mask;
use netsnail_rs::jitter_morse::compute_effective_rewind_ticks;
use netsnail_rs::replication::pvs_horiz_dist2_quad;
use netsnail_rs::{
    nt_arena_init, nt_atan2_f32, nt_cayley_rotor_so3_f32, nt_client_reconcile, nt_cos_q15,
    nt_dot16_pairwise_f32, nt_emit_acoustic_event, nt_get_player_pose,
    nt_hash_arena_deterministic, nt_ingest_client_cmd, nt_load_default_raid_map,
    nt_pack_client_datagram, nt_resolve_subtick_fire, nt_set_player_rtt_ticks,
    nt_set_simd_backend_override, nt_sin_q15, nt_spawn_player, nt_sqrt_f32, nt_step_kinematics,
    nt_unpack_client_datagram, safe_core, AcousticImpulse, ClientInputCmd, HitRecordOut,
    NetTwinArena, PlayerPoseSnapshot,
};

fn pbt_config(native_cases: u32, miri_cases: u32) -> Config {
    Config {
        cases: if cfg!(miri) { miri_cases } else { native_cases },
        failure_persistence: None,
        ..Config::default()
    }
}

struct OwnedArena {
    ptr: *mut NetTwinArena,
    layout: Layout,
}

impl OwnedArena {
    fn new_initialized() -> Self {
        let layout = Layout::from_size_align(NT_ARENA_BYTES, NT_ARENA_ALIGN).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) as *mut NetTwinArena };
        assert!(!ptr.is_null());
        assert_eq!(unsafe { nt_arena_init(ptr) }, 0);
        Self { ptr, layout }
    }

    fn as_ref(&self) -> &NetTwinArena {
        unsafe { &*self.ptr }
    }

    fn as_mut(&mut self) -> &mut NetTwinArena {
        unsafe { &mut *self.ptr }
    }
}

impl Drop for OwnedArena {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr as *mut u8, self.layout);
        }
    }
}

// ============================================================================
// Section 1: Circular Tick Epoch Wraparound & `ack_mask_u64` Window Safety
// ============================================================================

#[test]
fn sec1_circular_tick_antisymmetry_and_ring64_injectivity() {
    let mut runner = TestRunner::new(pbt_config(512, 16));
    let strat = (any::<u32>(), any::<u32>(), 0u32..64u32, 0u32..64u32);
    runner
        .run(&strat, |(t_a, t_b, age1, age2)| {
            // 1. circular_tick_window_antisymmetric (including u32::MAX -> 0 epoch wraparound & exact antipode 2^31)
            prop_assert!(!safe_core::circular_tick_is_newer(t_a, t_a));
            let t_antipode = t_a.wrapping_add(0x8000_0000);
            prop_assert!(!safe_core::circular_tick_is_newer(t_a, t_antipode));
            prop_assert!(!safe_core::circular_tick_is_newer(t_antipode, t_a));
            prop_assert_eq!(safe_core::circular_tick_age(t_a, t_antipode), None);
            prop_assert_eq!(safe_core::circular_tick_age(t_antipode, t_a), None);
            if safe_core::circular_tick_is_newer(t_a, t_b) {
                prop_assert!(!safe_core::circular_tick_is_newer(t_b, t_a));
                prop_assert_eq!(safe_core::circular_tick_age(t_a, t_b), Some(t_a.wrapping_sub(t_b)));
                prop_assert_eq!(safe_core::circular_tick_age(t_b, t_a), None);
            } else if t_a != t_b && t_a.wrapping_sub(t_b) != 0x8000_0000 {
                prop_assert!(safe_core::circular_tick_is_newer(t_b, t_a));
            }

            // 2. ring64_window_injective: distinct ticks in active 64-tick window map to distinct slots
            let t_server = t_a;
            let t1 = t_server.wrapping_sub(age1);
            let t2 = t_server.wrapping_sub(age2);
            let slot1 = (t1 as usize) & 63;
            let slot2 = (t2 as usize) & 63;
            prop_assert_eq!(slot1 == slot2, t1 == t2);
            if t1 != t2 {
                prop_assert_ne!(slot1, slot2);
            }
            Ok(())
        })
        .unwrap();

    // 3. ack_mask_u64_baseline_in_ring across u32::MAX -> 0 wraparound in real NetTwinArena
    let mut arena = OwnedArena::new_initialized();
    let base_tick = u32::MAX.wrapping_sub(10);
    arena.as_mut().telemetry_and_header.server_tick = base_tick;
    assert_eq!(safe_core::spawn_player(arena.as_mut(), 0, 0.0, 0.0, 0.0, 0), 0);

    let offsets: [u32; 5] = [0, 3, 7, 15, 22];
    for &off in &offsets {
        let srv = base_tick.wrapping_add(off);
        arena.as_mut().telemetry_and_header.server_tick = srv;
        let cmd = ClientInputCmd {
            cmd_tick: srv.wrapping_sub(2),
            ..Default::default()
        };
        let rc = safe_core::ingest_client_cmd(arena.as_mut(), 0, &cmd);
        assert!(rc >= 0);
    }
    let gate = &arena.as_ref().client_jitter_gates[0];
    let head = gate.latest_cmd_tick;
    let mask = gate.ack_mask_u64;
    // Bit 0 (head) and every ingested offset difference < 64 must be set and map to unique ring slots
    let mut seen_slots = 0u64;
    for b in 0..64u32 {
        if ((mask >> b) & 1) != 0 {
            let t_base = head.wrapping_sub(b);
            let slot = (t_base as usize) & 63;
            assert_eq!((seen_slots >> slot) & 1, 0, "duplicate ring64 slot");
            seen_slots |= 1u64 << slot;
        }
    }
    assert_eq!(seen_slots.count_ones(), offsets.len() as u32);
}

// ============================================================================
// Section 2: Morse Arrival-Jitter Gate & Lag-Switch Rewind Non-Amplification
// ============================================================================

#[test]
fn sec2_morse_jitter_spike_ramp_plateau_and_lag_switch_non_amplification() {
    let mut runner = TestRunner::new(pbt_config(256, 12));
    let strat = (
        2u32..32u32,         // rtt_ticks
        0.0f32..80.0f32,     // i1
        0.0f32..80.0f32,     // delta_i >= 0 -> i2 = i1 + delta_i
        4u32..64u32,         // w_max
        5.0f32..25.0f32,     // spike/step magnitude delta
    );
    runner
        .run(&strat, |(rtt, i1, di, w_max, delta)| {
            // 1. lag_switch_rewind_non_amplification (exact Lean monotonicity & strict reduction)
            let i2 = i1 + di;
            let w0 = compute_effective_rewind_ticks(rtt, 0.0, false, w_max);
            let w1 = compute_effective_rewind_ticks(rtt, i1, false, w_max);
            let w2 = compute_effective_rewind_ticks(rtt, i2, false, w_max);
            prop_assert!(w2 <= w1 && w1 <= w0 && w0 <= w_max);

            // Quarantine always clamps to <= min(2, w_max)
            let w_q = compute_effective_rewind_ticks(rtt, i1, true, w_max);
            prop_assert!(w_q <= 2.min(w_max));

            // Negative Morse impulse (monotone ramp) must NOT penalize rewind horizon
            let w_neg = compute_effective_rewind_ticks(rtt, -(delta * delta), false, w_max);
            prop_assert_eq!(w_neg, w0);

            // Large positive Morse impulse strictly reduces rewind horizon when base >= 2
            let base = (rtt + 4).min(w_max);
            if base >= 2 {
                let w_pen = compute_effective_rewind_ticks(rtt, 16.0, false, w_max);
                prop_assert!(w_pen < w0);
            }
            Ok(())
        })
        .unwrap();

    // 2. 3-point Morse gate classification on real NetTwinArena (spike glint vs ramp vs exact flat plateau vs damped plateau)
    let arena_cell = core::cell::RefCell::new(OwnedArena::new_initialized());
    let initial_gate = arena_cell.borrow().as_ref().client_jitter_gates[0];
    let mut runner_gate = TestRunner::new(pbt_config(64, 4));
    let gate_strat = (
        6u32..14u32,     // base_one_way transit ticks
        5u32..9u32,      // impulse jump (< 10 so H_clock burst quarantine doesn't override Morse status)
        1u32..5u32,      // ramp extra step
        0.1f32..0.35f32, // damped plateau fraction
    );
    runner_gate
        .run(&gate_strat, |(base_ow, jump, ramp_extra, damp_frac)| {
            let mut arena = arena_cell.borrow_mut();
            // Helper to reset player 0's jitter gate and warm up steady nominal one-way transit = base_ow
            let init_steady = |arena: &mut OwnedArena| -> u32 {
                {
                    let a = arena.as_mut();
                    a.telemetry_and_header.server_tick = 0;
                    a.client_jitter_gates[0] = initial_gate;
                }
                assert_eq!(safe_core::spawn_player(arena.as_mut(), 0, 0.0, 0.0, 0.0, 0), 0);
                let mut srv = 100u32;
                for _ in 0..8 {
                    arena.as_mut().telemetry_and_header.server_tick = srv;
                    let cmd = ClientInputCmd {
                        cmd_tick: srv - base_ow,
                        ..Default::default()
                    };
                    let st = safe_core::ingest_client_cmd(arena.as_mut(), 0, &cmd);
                    assert_eq!(st as u32, NT_GATE_NOMINAL);
                    srv += 1;
                }
                srv
            };

            // Case A: Isolated single-packet spike (base_ow -> base_ow + jump -> base_ow) => PENDING(1) then GLINT_REJECTED(3)
            {
                let srv = init_steady(&mut arena);
                arena.as_mut().telemetry_and_header.server_tick = srv;
                let cmd_spike = ClientInputCmd {
                    cmd_tick: srv - (base_ow + jump),
                    ..Default::default()
                };
                let s1 = safe_core::ingest_client_cmd(arena.as_mut(), 0, &cmd_spike);
                prop_assert_eq!(s1 as u32, NT_GATE_PENDING_IMPULSE);

                arena.as_mut().telemetry_and_header.server_tick = srv + 1;
                let cmd_ret = ClientInputCmd {
                    cmd_tick: (srv + 1) - base_ow,
                    ..Default::default()
                };
                let s2 = safe_core::ingest_client_cmd(arena.as_mut(), 0, &cmd_ret);
                prop_assert_eq!(s2 as u32, NT_GATE_GLINT_REJECTED);
                let expected_i = (jump as f32) * (jump as f32);
                prop_assert!((arena.as_ref().client_jitter_gates[0].morse_impulse_last - expected_i).abs() < 1e-4);
            }

            // Case B1: Monotone ramp (base_ow -> base_ow + jump -> base_ow + jump + ramp_extra) => PENDING(1) then STEP_MANEUVER(2)
            {
                let srv = init_steady(&mut arena);
                arena.as_mut().telemetry_and_header.server_tick = srv;
                let s1 = safe_core::ingest_client_cmd(
                    arena.as_mut(),
                    0,
                    &ClientInputCmd {
                        cmd_tick: srv - (base_ow + jump),
                        ..Default::default()
                    },
                );
                prop_assert_eq!(s1 as u32, NT_GATE_PENDING_IMPULSE);

                arena.as_mut().telemetry_and_header.server_tick = srv + 1;
                let s2 = safe_core::ingest_client_cmd(
                    arena.as_mut(),
                    0,
                    &ClientInputCmd {
                        cmd_tick: (srv + 1) - (base_ow + jump + ramp_extra),
                        ..Default::default()
                    },
                );
                prop_assert_eq!(s2 as u32, NT_GATE_STEP_MANEUVER);
                prop_assert!(arena.as_ref().client_jitter_gates[0].morse_impulse_last <= 0.0);
            }

            // Case B2: Exact flat step plateau (base_ow -> base_ow + jump -> base_ow + jump, I_Morse == 0.0) => STEP_MANEUVER(2)
            {
                let srv = init_steady(&mut arena);
                arena.as_mut().telemetry_and_header.server_tick = srv;
                let s1 = safe_core::ingest_client_cmd(
                    arena.as_mut(),
                    0,
                    &ClientInputCmd {
                        cmd_tick: srv - (base_ow + jump),
                        ..Default::default()
                    },
                );
                prop_assert_eq!(s1 as u32, NT_GATE_PENDING_IMPULSE);

                arena.as_mut().telemetry_and_header.server_tick = srv + 1;
                let s2 = safe_core::ingest_client_cmd(
                    arena.as_mut(),
                    0,
                    &ClientInputCmd {
                        cmd_tick: (srv + 1) - (base_ow + jump),
                        ..Default::default()
                    },
                );
                prop_assert_eq!(s2 as u32, NT_GATE_STEP_MANEUVER);
                prop_assert_eq!(arena.as_ref().client_jitter_gates[0].morse_impulse_last, 0.0);
            }

            // Case B3: Damped step plateau (base_ow -> base_ow + jump -> base_ow + jump - damp, return_diff > 2.5, I_Morse > 0) => STEP_MANEUVER(2)
            {
                let damp = ((jump as f32) * damp_frac).round().clamp(1.0, (jump as f32) - 3.0).max(1.0) as u32;
                if jump > damp + 2 {
                    let srv = init_steady(&mut arena);
                    arena.as_mut().telemetry_and_header.server_tick = srv;
                    let s1 = safe_core::ingest_client_cmd(
                        arena.as_mut(),
                        0,
                        &ClientInputCmd {
                            cmd_tick: srv - (base_ow + jump),
                            ..Default::default()
                        },
                    );
                    prop_assert_eq!(s1 as u32, NT_GATE_PENDING_IMPULSE);

                    arena.as_mut().telemetry_and_header.server_tick = srv + 1;
                    let s2 = safe_core::ingest_client_cmd(
                        arena.as_mut(),
                        0,
                        &ClientInputCmd {
                            cmd_tick: (srv + 1) - (base_ow + jump - damp),
                            ..Default::default()
                        },
                    );
                    prop_assert_eq!(s2 as u32, NT_GATE_STEP_MANEUVER);
                    prop_assert!(arena.as_ref().client_jitter_gates[0].morse_impulse_last > 0.0);
                }
            }

            Ok(())
        })
        .unwrap();
}

#[test]
fn sec2_mutual_occluder_cutoff_and_subtick_shortest_arc() {
    // 1. Shortest modular i16 yaw interpolation across ±pi seam
    let mut runner_yaw = TestRunner::new(pbt_config(256, 16));
    let yaw_strat = (any::<i16>(), -16000i16..16000i16, 0u8..=255u8);
    runner_yaw
        .run(&yaw_strat, |(y0, delta, sub_u8)| {
            let y1 = y0.wrapping_add(delta);
            let alpha = (sub_u8 as f32) * (1.0 / 256.0);
            let mid = safe_core::lerp_yaw_q15_shortest(y0, y1, alpha);
            // Distance along modular circle from y0 to mid must have same sign as delta and <= |delta|
            let d_mid = mid.wrapping_sub(y0) as i32;
            let d_tot = delta as i32;
            if d_tot >= 0 {
                prop_assert!(d_mid >= 0 && d_mid <= d_tot + 1);
            } else {
                prop_assert!(d_mid <= 0 && d_mid >= d_tot - 1);
            }
            Ok(())
        })
        .unwrap();

    // 2. Mutual Occluder Horizon Cutoff eliminates behind-pillar wall-bangs across randomized rewind ages
    let mut runner = TestRunner::new(pbt_config(16, 1));
    let occ_strat = (-0.8f32..0.8f32, 0u8..=255u8);
    runner
        .run(&occ_strat, |(y_behind, sub_u8)| {
            let mut arena = OwnedArena::new_initialized();
            prop_assert_eq!(safe_core::load_default_raid_map(arena.as_mut()), 0);
            // Shooter at (-5.0, 0.0), Victim initially exposed at (2.2, -2.5), then deep behind pillar at (2.5, y_behind)
            prop_assert_eq!(safe_core::spawn_player(arena.as_mut(), 0, -5.0, 0.0, 0.0, 0), 0);
            prop_assert_eq!(safe_core::spawn_player(arena.as_mut(), 1, 2.2, -2.5, 0.0, 16384), 0);
            prop_assert_eq!(safe_core::set_player_rtt_ticks(arena.as_mut(), 0, 24), 0);
            prop_assert_eq!(safe_core::set_player_rtt_ticks(arena.as_mut(), 1, 4), 0); // tau_fair = 2 ticks

            let exposed_tick = arena.as_ref().telemetry_and_header.server_tick;
            // Advance 12 ticks with Victim placed strictly behind central pillar [-1.5, 1.5]^2 x [0, 3.5]
            for _ in 0..12 {
                safe_core::step_kinematics(arena.as_mut());
                let cur_slot = (arena.as_ref().telemetry_and_header.server_tick as usize) & 63;
                let a = arena.as_mut();
                a.tier_b_poses_plates[cur_slot][1].pos = [2.5, y_behind, 0.0];
                a.tier_a_cylinders[cur_slot][1].x = 2.5;
                a.tier_a_cylinders[cur_slot][1].y = y_behind;
            }

            // Shooter rewinds to exposed_tick (age 12 > tau_fair=2) and fires at Victim's old exposed position
            let aim_rad = safe_core::atan2_f32_deterministic(-2.5, 2.2 - (-5.0));
            let aim_yaw = ((aim_rad / core::f32::consts::PI) * 32768.0) as i16;
            let cmd = ClientInputCmd {
                cmd_tick: exposed_tick,
                buttons_stance: NT_BTN_FIRE,
                move_xy_q15: [0, 0],
                yaw_pitch_q15: [aim_yaw, -300],
                fire_subtick_u8: sub_u8,
                weapon_slot_u8: 1,
            };
            let hit = safe_core::resolve_subtick_fire(arena.as_mut(), 0, &cmd).unwrap();
            prop_assert!((hit.subtick_alpha - (sub_u8 as f32) / 256.0).abs() < 1e-6);
            if hit.victim_id == 1 {
                prop_assert_ne!(hit.outcome_flags & NT_HIT_FLAG_OCCLUDER_CUTOFF_REJECTED, 0);
                prop_assert_eq!(hit.outcome_flags & NT_HIT_FLAG_HIT, 0);
                prop_assert_eq!(hit.damage_applied, 0.0);
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn sec2b_voxel_dda_vs_pure_bvh_exact_equivalence() {
    let mut arena = OwnedArena::new_initialized();
    assert_eq!(safe_core::load_default_raid_map(arena.as_mut()), 0);
    let map = &arena.as_ref().static_voxel_bvh;

    let mut runner = TestRunner::new(pbt_config(512, 24));
    let strat = (
        -30.0f32..30.0f32,
        -30.0f32..30.0f32,
        0.1f32..3.8f32,
        -1.0f32..1.0f32,
        -1.0f32..1.0f32,
        -0.35f32..0.35f32,
        0.5f32..55.0f32,
    );
    runner
        .run(&strat, |(ox, oy, oz, rx, ry, rz, max_dist)| {
            let len = safe_core::sqrt_f32_deterministic((rx * rx + ry * ry) + rz * rz, false);
            if len < 1e-3 {
                return Ok(());
            }
            let origin = [ox, oy, oz];
            let dir = [rx / len, ry / len, rz / len];
            let inv_dir = safe_core::safe_inv_dir(&dir);

            let dda = safe_core::raycast_hard_cover(map, &origin, &dir, max_dist);
            let bvh = safe_core::raycast_hard_cover_bvh(map, &origin, &inv_dir, max_dist);
            match (dda, bvh) {
                (Some((t1, n1)), Some((t2, n2))) => {
                    prop_assert_eq!(t1.to_bits(), t2.to_bits());
                    prop_assert_eq!(n1, n2);
                }
                (None, None) => {}
                _ => {
                    prop_assert!(false, "Voxel DDA vs BVH mismatch: {:?} vs {:?}", dda, bvh);
                }
            }
            Ok(())
        })
        .unwrap();
}

// ============================================================================
// Section 3: Minkowski Reachability PVS & Anti-DMA Observational Non-Interference
// ============================================================================

#[test]
fn sec3_minkowski_pvs_completeness_and_anti_dma_non_interference() {
    let mut runner = TestRunner::new(pbt_config(32, 1));
    let strat = (
        -28.0f32..-15.0f32,  // occluded enemy X behind solid west wall x = -10.5..-9.5
        15.0f32..28.0f32,    // occluded enemy Y behind solid north wall y = 11.5..12.5
        -5.0f32..5.0f32,     // occluded vx
        -5.0f32..5.0f32,     // occluded vy
        any::<i16>(),        // occluded yaw
        0u16..25600u16,      // occluded hp
        any::<u32>(),        // occluded armor mask
        0u8..3u8,            // occluded weapon
    );
    runner
        .run(&strat, |(ox, oy, vx, vy, yaw, hp, mask, weapon)| {
            let mut srv_a = OwnedArena::new_initialized();
            let mut srv_b = OwnedArena::new_initialized();
            let mut cli_a = OwnedArena::new_initialized();
            let mut cli_b = OwnedArena::new_initialized();

            for a in [&mut srv_a, &mut srv_b, &mut cli_a, &mut cli_b] {
                prop_assert_eq!(safe_core::load_default_raid_map(a.as_mut()), 0);
            }

            // Observer 0 in central hall (-5, 0), Visible Enemy 1 at (-5, 4)
            for s in [&mut srv_a, &mut srv_b] {
                prop_assert_eq!(safe_core::spawn_player(s.as_mut(), 0, -5.0, 0.0, 0.0, 16384), 0);
                prop_assert_eq!(safe_core::spawn_player(s.as_mut(), 1, -5.0, 4.0, 0.0, -16384), 0);
            }

            // Verify Minkowski PVS zero-pop-in completeness: target within reach_radius of visible corridor is visible
            let obs_eye = [-5.0f32, 0.0, 1.55];
            let visible_pos = [-5.0f32, 4.0, 0.0];
            prop_assert!(safe_core::is_reachability_ball_visible(
                &srv_a.as_ref().static_voxel_bvh,
                &obs_eye,
                &visible_pos,
                0.5,
                false,
            ));

            // Spawn occluded Enemy 2 in srv_a at (-24, 24) and in srv_b at mutated (ox, oy) with randomized state!
            prop_assert_eq!(safe_core::spawn_player(srv_a.as_mut(), 2, -24.0, 24.0, 0.0, 0), 0);
            prop_assert_eq!(safe_core::spawn_player(srv_b.as_mut(), 2, ox, oy, 0.0, yaw), 0);
            {
                let st = &mut srv_b.as_mut().tier_b_poses_plates[0][2];
                st.vel = [vx, vy, 0.0];
                st.health_q8 = hp;
                st.plate_intact_mask = mask & 0x3FFF_FFFF;
                st.weapon_id = weapon;
                st.stance_flags |= NT_BTN_CROUCH;
            }

            // Confirm both positions are outside observer 0's Minkowski reachability ball
            prop_assert!(!safe_core::is_reachability_ball_visible(
                &srv_a.as_ref().static_voxel_bvh,
                &obs_eye,
                &[-24.0, 24.0, 0.0],
                0.5,
                false,
            ));
            prop_assert!(!safe_core::is_reachability_ball_visible(
                &srv_b.as_ref().static_voxel_bvh,
                &obs_eye,
                &[ox, oy, 0.0],
                0.5,
                false,
            ));

            let mut mtu_a = [0xAAu8; NT_MTU_CEILING_BYTES];
            let mut mtu_b = [0x55u8; NT_MTU_CEILING_BYTES];
            let len_a = safe_core::pack_client_datagram(srv_a.as_mut(), 0, 0, &mut mtu_a);
            let len_b = safe_core::pack_client_datagram(srv_b.as_mut(), 0, 0, &mut mtu_b);

            prop_assert!(len_a > 16 && (len_a as usize) < NT_MTU_CEILING_BYTES);
            prop_assert_eq!(len_a, len_b);
            prop_assert_eq!(mtu_a, mtu_b);

            // Unpack into cli_a & cli_b and confirm identical client digest + scrubbed occluded slot 2
            let (vis_a, nac_a) = safe_core::unpack_client_datagram(cli_a.as_mut(), &mtu_a[..len_a as usize], None);
            let (vis_b, nac_b) = safe_core::unpack_client_datagram(cli_b.as_mut(), &mtu_b[..len_b as usize], None);
            prop_assert_eq!(vis_a, 2);
            prop_assert_eq!(vis_b, 2);
            prop_assert_eq!(nac_a, 0);
            prop_assert_eq!(nac_b, 0);
            prop_assert_eq!(
                safe_core::hash_arena_deterministic(cli_a.as_ref()),
                safe_core::hash_arena_deterministic(cli_b.as_ref()),
            );
            let pose2 = safe_core::get_player_pose(cli_a.as_ref(), 2).unwrap();
            prop_assert_eq!(pose2, PlayerPoseSnapshot::default());
            Ok(())
        })
        .unwrap();
}

// ============================================================================
// Section 4: 3D SO(3) Cayley Attitude Rotor & Swept-Capsule Collide-and-Slide
// ============================================================================

#[test]
fn sec4_cayley_so3_orthogonality_equation_and_zero_norm_drift() {
    let mut runner = TestRunner::new(pbt_config(256, 16));
    let strat = (
        (-5.0f32..5.0f32, -5.0f32..5.0f32, -5.0f32..5.0f32),
        (-10.0f32..10.0f32, -10.0f32..10.0f32, -10.0f32..10.0f32),
    );
    runner
        .run(&strat, |((wx, wy, wz), (vx, vy, vz))| {
            let omega = [wx, wy, wz];
            let vin = [vx, vy, vz];
            let (r9, vrot_opt) = safe_core::cayley_rotor_so3_f32(&omega, Some(&vin)).unwrap();
            let vrot = vrot_opt.unwrap();

            // 1. Skew matrix A(omega) and exact Cayley equation: (I + A) * R == (I - A)
            let a = [
                [0.0f64, -(wz as f64), wy as f64],
                [wz as f64, 0.0, -(wx as f64)],
                [-(wy as f64), wx as f64, 0.0],
            ];
            let eye = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let r = [
                [r9[0] as f64, r9[1] as f64, r9[2] as f64],
                [r9[3] as f64, r9[4] as f64, r9[5] as f64],
                [r9[6] as f64, r9[7] as f64, r9[8] as f64],
            ];
            let scale = 1.0 + (wx as f64).abs() + (wy as f64).abs() + (wz as f64).abs();
            for i in 0..3 {
                for k in 0..3 {
                    let mut lhs = 0.0f64;
                    for j in 0..3 {
                        lhs += (eye[i][j] + a[i][j]) * r[j][k];
                    }
                    let rhs = eye[i][k] - a[i][k];
                    prop_assert!(
                        (lhs - rhs).abs() < 2e-5 * scale,
                        "Cayley equation mismatch ({},{}): {} vs {}",
                        i,
                        k,
                        lhs,
                        rhs
                    );
                }
            }

            // 2. Orthogonality R^T R == I_3 and det(R) == +1
            for j in 0..3 {
                for k in 0..3 {
                    let dot = r[0][j] * r[0][k] + r[1][j] * r[1][k] + r[2][j] * r[2][k];
                    prop_assert!((dot - eye[j][k]).abs() < 1e-5);
                }
            }
            let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
                - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
                + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
            prop_assert!((det - 1.0).abs() < 1e-5);

            // 3. Inverse symmetry: R(-omega) == R(omega)^T
            let neg_omega = [-wx, -wy, -wz];
            let (r_inv, _) = safe_core::cayley_rotor_so3_f32(&neg_omega, None).unwrap();
            for i in 0..3 {
                for j in 0..3 {
                    prop_assert!((r_inv[i * 3 + j] - r9[j * 3 + i]).abs() < 1e-6);
                }
            }

            // 4. Norm conservation ||R v||^2 == ||v||^2 (0-ULP polished in f32)
            let n_in = safe_core::norm_sq_3d(&vin);
            let n_out = safe_core::norm_sq_3d(&vrot);
            prop_assert!((n_out - n_in).abs() <= 1e-5 * n_in.max(1.0));
            Ok(())
        })
        .unwrap();
}

#[test]
fn sec4_collide_and_slide_single_plane_and_two_plane_crease() {
    let mut runner = TestRunner::new(pbt_config(512, 24));
    let strat = (
        (-20.0f32..20.0f32, -20.0f32..20.0f32, -20.0f32..20.0f32),
        (-1.0f32..1.0f32, -1.0f32..1.0f32, -1.0f32..1.0f32),
    );
    runner
        .run(&strat, |((vx, vy, vz), (nx, ny, nz))| {
            let n_sq = (nx * nx + ny * ny) + nz * nz;
            if n_sq < 1e-4 {
                return Ok(());
            }
            let inv_n = 1.0 / safe_core::sqrt_f32_deterministic(n_sq, false);
            let n = [nx * inv_n, ny * inv_n, nz * inv_n];
            let v_orig = [vx, vy, vz];
            let mut v_clipped = v_orig;
            safe_core::clip_velocity_plane(&mut v_clipped, &n);

            let vn_orig = (v_orig[0] * n[0] + v_orig[1] * n[1]) + v_orig[2] * n[2];
            let vn_clip = (v_clipped[0] * n[0] + v_clipped[1] * n[1]) + v_clipped[2] * n[2];

            // 1. Unilateral non-penetration: <v', n> >= 0 and <v', n> ≈ max(0, <v, n>)
            prop_assert!(vn_clip >= -1e-5);
            prop_assert!((vn_clip - vn_orig.max(0.0)).abs() <= 2e-5 * (1.0 + safe_core::norm_sq_3d(&v_orig).sqrt()));

            // 2. Tangential velocity preserved for any t orthogonal to n
            let raw_t = if n[0].abs() < 0.8 {
                [1.0f32, 0.0, 0.0]
            } else {
                [0.0f32, 1.0, 0.0]
            };
            let tn = (raw_t[0] * n[0] + raw_t[1] * n[1]) + raw_t[2] * n[2];
            let t = [raw_t[0] - tn * n[0], raw_t[1] - tn * n[1], raw_t[2] - tn * n[2]];
            let vt_orig = (v_orig[0] * t[0] + v_orig[1] * t[1]) + v_orig[2] * t[2];
            let vt_clip = (v_clipped[0] * t[0] + v_clipped[1] * t[1]) + v_clipped[2] * t[2];
            prop_assert!((vt_clip - vt_orig).abs() <= 2e-5 * (1.0 + safe_core::norm_sq_3d(&v_orig).sqrt()));

            // 3. Kinetic energy non-amplification: ||v'||^2 <= ||v||^2
            let e_orig = safe_core::norm_sq_3d(&v_orig);
            let e_clip = safe_core::norm_sq_3d(&v_clipped);
            prop_assert!(e_clip <= e_orig + 2e-4 * (1.0 + e_orig));
            Ok(())
        })
        .unwrap();

    // Two-plane corner crease non-penetration in collide_and_slide_3d against East (x=9.5) + North (y=11.5) walls
    let mut arena = OwnedArena::new_initialized();
    assert_eq!(safe_core::load_default_raid_map(arena.as_mut()), 0);
    let map = &arena.as_ref().static_voxel_bvh;
    let mut pos = [8.9f32, 10.9, 0.0];
    let mut vel = [6.5f32, 6.5, 0.0];
    for _ in 0..40 {
        safe_core::collide_and_slide_3d(map, &mut pos, &mut vel, 0.35, 1.80, 1.0 / 128.0, false);
        assert!(pos[0] <= 9.5 - 0.34, "Penetrated East wall: x={}", pos[0]);
        assert!(pos[1] <= 11.5 - 0.34, "Penetrated North wall: y={}", pos[1]);
    }
}

// ============================================================================
// Section 5: `NetTwinArena` 1.50 MB Layout, Disjointness & L2 Bound
// ============================================================================

#[test]
fn sec5_net_twin_arena_layout_disjointness_and_l2_bound() {
    assert_eq!(size_of::<NetTwinArena>(), 1_572_864);
    assert_eq!(align_of::<NetTwinArena>(), 64);
    assert!(size_of::<NetTwinArena>() < 2_097_152); // < 2.0 MB BCM2712 shared L3

    let partitions: [(usize, usize); 8] = [
        (offset_of!(NetTwinArena, tier_a_cylinders), 65_536),
        (offset_of!(NetTwinArena, tier_b_poses_plates), 262_144),
        (offset_of!(NetTwinArena, static_voxel_bvh), 262_144),
        (offset_of!(NetTwinArena, client_jitter_gates), 65_536),
        (offset_of!(NetTwinArena, projectiles_acoustic_slab), 65_536),
        (offset_of!(NetTwinArena, client_baseline_snapshots), 524_288),
        (offset_of!(NetTwinArena, triad_cascade_scratch), 262_144),
        (offset_of!(NetTwinArena, telemetry_and_header), 65_536),
    ];

    let mut sum_bytes = 0usize;
    for (idx, &(off, sz)) in partitions.iter().enumerate() {
        assert_eq!(off % 64, 0, "Partition {} not 64B-aligned", idx);
        assert_eq!(sz % 64, 0, "Partition {} size not 64B multiple", idx);
        sum_bytes += sz;
        if idx + 1 < partitions.len() {
            assert_eq!(off + sz, partitions[idx + 1].0, "Partition {} overlap/gap", idx);
        } else {
            assert_eq!(off + sz, NT_ARENA_BYTES);
        }
    }
    assert_eq!(sum_bytes, NT_ARENA_BYTES);
    // 320 KB L2 rewind ring bound (Tier-A + Tier-B <= 512 KB Cortex-A76 private L2)
    assert_eq!(partitions[0].1 + partitions[1].1, 327_680);
    assert!(partitions[0].1 + partitions[1].1 <= 524_288);

    // Exact frozen wire struct sizes
    assert_eq!(size_of::<ClientInputCmd>(), 16);
    assert_eq!(size_of::<HitRecordOut>(), 32);
    assert_eq!(size_of::<AcousticImpulse>(), 12);
    assert_eq!(size_of::<PlayerPoseSnapshot>(), 32);
    assert_eq!(size_of::<TierACylinder>(), 16);
    assert_eq!(size_of::<PlayerTickState>(), 64);
    assert_eq!(size_of::<ClientJitterGate>(), 1024);
    assert_eq!(size_of::<TelemetryAndHeader>(), 65_536);

    let arena = OwnedArena::new_initialized();
    let h = safe_core::hash_arena_deterministic(arena.as_ref());
    assert_eq!(h, arena.as_ref().telemetry_and_header.state_digest_u64);
    assert_ne!(h, 0);
}

// ============================================================================
// Section 6: Modular Delta Chains & 30-Plate Armor Durability Monotonicity
// ============================================================================

#[test]
fn sec6_modular_delta_chain_exact_reconstruction() {
    let mut runner = TestRunner::new(pbt_config(32, 1));
    let hop_strat = prop::collection::vec(
        (
            -0.6f32..0.6f32,   // dx (covers both <= 0.254m short 0x80 and > 0.254m wide 0xC0 deltas)
            -0.6f32..0.6f32,   // dy
            -2.0f32..2.0f32,   // vz
            any::<i16>(),      // yaw
            -12000i16..12000i16, // pitch
            -4096i16..4096i16, // lean
            0u16..64u16,       // stance bits
        ),
        3..6,
    );
    runner
        .run(&hop_strat, |hops| {
            let mut srv = OwnedArena::new_initialized();
            let mut cli = OwnedArena::new_initialized();
            prop_assert_eq!(safe_core::load_default_raid_map(srv.as_mut()), 0);
            prop_assert_eq!(safe_core::load_default_raid_map(cli.as_mut()), 0);

            prop_assert_eq!(safe_core::spawn_player(srv.as_mut(), 0, -5.0, 0.0, 0.0, 16384), 0);
            prop_assert_eq!(safe_core::spawn_player(srv.as_mut(), 1, -5.0, 4.0, 0.0, -16384), 0);

            let mut mtu = [0u8; NT_MTU_CEILING_BYTES];
            let len0 = safe_core::pack_client_datagram(srv.as_mut(), 0, 0, &mut mtu);
            prop_assert!(len0 > 16);
            let (vis0, _) = safe_core::unpack_client_datagram(cli.as_mut(), &mtu[..len0 as usize], None);
            prop_assert_eq!(vis0, 2);

            for &(dx, dy, vz, yaw, pitch, lean, stance) in &hops {
                let prev_tick = srv.as_ref().telemetry_and_header.server_tick;
                safe_core::step_kinematics(srv.as_mut());
                let cur_tick = srv.as_ref().telemetry_and_header.server_tick;
                let cur_slot = (cur_tick as usize) & 63;

                // Apply bounded visible motion to Player 1 in open corridor around (-5, 4)
                {
                    let st = &mut srv.as_mut().tier_b_poses_plates[cur_slot][1];
                    st.pos[0] = (st.pos[0] + dx).clamp(-8.0, -2.5);
                    st.pos[1] = (st.pos[1] + dy).clamp(2.5, 8.0);
                    st.vel[2] = vz;
                    st.yaw_q15 = yaw;
                    st.pitch_q15 = pitch;
                    st.lean_q15 = lean;
                    st.stance_flags = (stance & NT_STANCE_MASK_7BIT) | NT_STANCE_ACTIVE;
                }

                let dlen = safe_core::pack_client_datagram(srv.as_mut(), 0, prev_tick, &mut mtu);
                prop_assert!(dlen > 16 && (dlen as usize) < NT_MTU_CEILING_BYTES);
                let (vis, _) = safe_core::unpack_client_datagram(cli.as_mut(), &mtu[..dlen as usize], None);
                prop_assert_eq!(vis, 2);

                let q_srv = srv.as_ref().client_baseline_snapshots.quantized_ring[cur_slot][1];
                let q_cli = cli.as_ref().client_baseline_snapshots.quantized_ring[cur_slot][1];
                prop_assert_eq!(q_cli, q_srv);
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn sec6_multi_plate_30_zone_durability_monotone_bounded() {
    // 1. All 30 anatomical zones map to valid (zone in 0..30, pool in 0..4)
    let mut runner_map = TestRunner::new(pbt_config(512, 32));
    runner_map
        .run(&(-0.5f32..1.5f32, -1.0f32..1.0f32, -1.0f32..1.0f32), |(u_z, fc, rc)| {
            let (zone, pool) = safe_core::map_hit_to_30_plate_zone(u_z, fc, rc);
            prop_assert!(zone < 30);
            prop_assert!(pool < 4);
            Ok(())
        })
        .unwrap();

    // 2. Sequential shots monotonically decrease health and hit armor pool without touching other pools
    let mut runner_hits = TestRunner::new(pbt_config(24, 1));
    let shots_strat = prop::collection::vec((0u8..3u8, -700i16..100i16, 0u8..=255u8), 2..8);
    runner_hits
        .run(&shots_strat, |shots| {
            let mut arena = OwnedArena::new_initialized();
            prop_assert_eq!(safe_core::load_default_raid_map(arena.as_mut()), 0);
            prop_assert_eq!(safe_core::spawn_player(arena.as_mut(), 0, -6.0, -5.0, 0.0, 0), 0);
            prop_assert_eq!(safe_core::spawn_player(arena.as_mut(), 1, 2.0, -5.0, 0.0, -32768), 0);

            for &(wslot, pitch, sub_u8) in &shots {
                let slot = (arena.as_ref().telemetry_and_header.server_tick as usize) & 63;
                let before = arena.as_ref().tier_b_poses_plates[slot][1];

                let cmd = ClientInputCmd {
                    cmd_tick: arena.as_ref().telemetry_and_header.server_tick,
                    buttons_stance: NT_BTN_FIRE,
                    move_xy_q15: [0, 0],
                    yaw_pitch_q15: [0, pitch],
                    fire_subtick_u8: sub_u8,
                    weapon_slot_u8: wslot,
                };
                let hit = safe_core::resolve_subtick_fire(arena.as_mut(), 0, &cmd).unwrap();
                let after = arena.as_ref().tier_b_poses_plates[slot][1];

                prop_assert!(after.health_q8 <= before.health_q8);
                for p in 0..4 {
                    prop_assert!(after.plate_hp_pools_q8[p] <= before.plate_hp_pools_q8[p]);
                }
                // Monotone intact mask: broken plates never self-repair
                prop_assert_eq!(after.plate_intact_mask & !before.plate_intact_mask, 0);

                if (hit.outcome_flags & NT_HIT_FLAG_HIT) != 0 {
                    prop_assert!(hit.plate_zone_id < 30);
                    // Only the impacted armor pool can change
                    let mut changed_pools = 0usize;
                    for p in 0..4 {
                        if after.plate_hp_pools_q8[p] != before.plate_hp_pools_q8[p] {
                            changed_pools += 1;
                        }
                    }
                    prop_assert!(changed_pools <= 1);
                }
            }
            Ok(())
        })
        .unwrap();
}

// ============================================================================
// Tier-0 Cross-ISA 0-ULP Parity & Safe Core <-> C-ABI Hardening
// ============================================================================

#[test]
fn tier0_deterministic_math_and_simd_vs_scalar_zero_ulp() {
    let mut runner = TestRunner::new(pbt_config(256, 16));
    let strat = (
        any::<i16>(),
        0.0f32..1e12f32,
        prop::array::uniform16(-100.0f32..100.0f32),
        prop::array::uniform16(-100.0f32..100.0f32),
        prop::array::uniform4(-50.0f32..50.0f32),
        prop::array::uniform4(-50.0f32..50.0f32),
        prop::array::uniform4(0.1f32..2500.0f32),
    );
    runner
        .run(&strat, |(phase, x_pos, a16, b16, dx4, dy4, r2_4)| {
            // 1. q15 trig exact quarter-turn identity, unit circle, no -0.0
            let s = nt_sin_q15(phase);
            let c = nt_cos_q15(phase);
            prop_assert_eq!(c.to_bits(), nt_sin_q15(phase.wrapping_add(16384)).to_bits());
            prop_assert!(((s * s + c * c) - 1.0).abs() < 2.5e-7);
            prop_assert_ne!(s.to_bits(), (-0.0f32).to_bits());
            prop_assert_ne!(c.to_bits(), (-0.0f32).to_bits());

            // 2. 0-ULP bit identity: sqrt SIMD vs Scalar
            let sq_simd = safe_core::sqrt_f32_deterministic(x_pos, false);
            let sq_scal = safe_core::sqrt_f32_deterministic(x_pos, true);
            prop_assert_eq!(sq_simd.to_bits(), sq_scal.to_bits());
            prop_assert_eq!(nt_sqrt_f32(x_pos).to_bits(), sq_scal.to_bits());

            // 3. 0-ULP bit identity: dot16 pairwise SIMD vs Scalar vs C-ABI
            let d_simd = safe_core::dot16_pairwise_f32(&a16, &b16, false);
            let d_scal = safe_core::dot16_pairwise_f32(&a16, &b16, true);
            let d_cabi = unsafe { nt_dot16_pairwise_f32(a16.as_ptr(), b16.as_ptr()) };
            prop_assert_eq!(d_simd.to_bits(), d_scal.to_bits());
            prop_assert_eq!(d_cabi.to_bits(), d_scal.to_bits());

            // 4. 0-ULP bit identity: 4-wide cylinder sweep & PVS dist2 SIMD vs Scalar
            prop_assert_eq!(
                sweep_cylinders_quad_mask(&dx4, &dy4, &r2_4, false),
                sweep_cylinders_quad_mask(&dx4, &dy4, &r2_4, true),
            );
            let p_simd = pvs_horiz_dist2_quad(&dx4, &dy4, dx4[0], dy4[0], false);
            let p_scal = pvs_horiz_dist2_quad(&dx4, &dy4, dx4[0], dy4[0], true);
            for lane in 0..4 {
                prop_assert_eq!(p_simd[lane].to_bits(), p_scal[lane].to_bits());
            }

            // 5. atan2 quadrant antisymmetry: atan2(-y, x) == -atan2(y, x) for finite non-zero x
            let ax = dx4[0];
            let ay = dy4[0];
            if ax > 1e-3 && ay.abs() > 1e-3 {
                let a_pos = nt_atan2_f32(ay, ax);
                let a_neg = nt_atan2_f32(-ay, ax);
                prop_assert!((a_pos + a_neg).abs() < 1e-6);
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn safe_core_matches_c_abi_and_defensive_boundaries() {
    // 1. Bit-exact parity between safe_core and C-ABI across full pipeline
    let mut a_safe = OwnedArena::new_initialized();
    let a_cabi = OwnedArena::new_initialized();

    assert_eq!(safe_core::load_default_raid_map(a_safe.as_mut()), 0);
    assert_eq!(unsafe { nt_load_default_raid_map(a_cabi.ptr) }, 0);

    assert_eq!(safe_core::spawn_player(a_safe.as_mut(), 0, -4.0, -3.0, 0.0, 2048), 0);
    assert_eq!(unsafe { nt_spawn_player(a_cabi.ptr, 0, -4.0, -3.0, 0.0, 2048) }, 0);
    assert_eq!(safe_core::spawn_player(a_safe.as_mut(), 1, 3.0, -3.0, 0.0, -30000), 0);
    assert_eq!(unsafe { nt_spawn_player(a_cabi.ptr, 1, 3.0, -3.0, 0.0, -30000) }, 0);

    assert_eq!(safe_core::set_player_rtt_ticks(a_safe.as_mut(), 0, 8), 0);
    assert_eq!(unsafe { nt_set_player_rtt_ticks(a_cabi.ptr, 0, 8) }, 0);

    let bands = [180u8, 150, 110, 70];
    assert_eq!(
        safe_core::emit_acoustic_event(a_safe.as_mut(), 1, [3.0, -3.0, 0.0], bands),
        0
    );
    assert_eq!(unsafe { nt_emit_acoustic_event(a_cabi.ptr, 1, 3.0, -3.0, 0.0, bands.as_ptr()) }, 0);

    let cmd = ClientInputCmd {
        cmd_tick: 1,
        buttons_stance: NT_BTN_SPRINT | NT_BTN_LEAN_L | NT_BTN_LEAN_R,
        move_xy_q15: [24000, -8000],
        yaw_pitch_q15: [2048, -100],
        fire_subtick_u8: 64,
        weapon_slot_u8: 0,
    };
    assert_eq!(
        safe_core::ingest_client_cmd(a_safe.as_mut(), 0, &cmd),
        unsafe { nt_ingest_client_cmd(a_cabi.ptr, 0, &cmd) }
    );
    assert_eq!(safe_core::step_kinematics(a_safe.as_mut()), 0);
    assert_eq!(unsafe { nt_step_kinematics(a_cabi.ptr) }, 0);

    let pose_s = safe_core::get_player_pose(a_safe.as_ref(), 0).unwrap();
    let mut pose_c = PlayerPoseSnapshot::default();
    assert_eq!(unsafe { nt_get_player_pose(a_cabi.ptr, 0, &mut pose_c) }, 0);
    assert_eq!(pose_s, pose_c);

    let rec_s = safe_core::client_reconcile(a_safe.as_mut(), 0, &pose_s, &[cmd]).unwrap();
    let mut rec_c = PlayerPoseSnapshot::default();
    assert_eq!(unsafe { nt_client_reconcile(a_cabi.ptr, 0, &pose_c, &cmd, 1, &mut rec_c) }, 0);
    assert_eq!(rec_s, rec_c);

    let hit_s = safe_core::resolve_subtick_fire(a_safe.as_mut(), 0, &cmd).unwrap();
    let mut hit_c = HitRecordOut::default();
    assert_eq!(unsafe { nt_resolve_subtick_fire(a_cabi.ptr, 0, &cmd, &mut hit_c) }, 0);
    assert_eq!(hit_s, hit_c);

    let mut buf_s = [0u8; 1200];
    let mut buf_c = [0u8; 1200];
    let ls = safe_core::pack_client_datagram(a_safe.as_mut(), 0, 0, &mut buf_s);
    let lc = unsafe { nt_pack_client_datagram(a_cabi.ptr, 0, 0, buf_c.as_mut_ptr(), 1200) };
    assert_eq!(ls, lc);
    assert_eq!(buf_s, buf_c);
    assert_eq!(
        safe_core::hash_arena_deterministic(a_safe.as_ref()),
        unsafe { nt_hash_arena_deterministic(a_cabi.ptr) }
    );

    // 2. Defensive null, bounds, alignment, overlap, and NaN/Inf checks on C-ABI
    #[repr(align(64))]
    struct AlignedScratch([u8; 128]);
    let mut raw = AlignedScratch([0u8; 128]);
    let base = raw.0.as_mut_ptr();
    let mis_arena = unsafe { base.add(1) as *mut NetTwinArena };
    let mis_f32 = unsafe { base.add(1) as *mut f32 };
    unsafe {
        assert_eq!(nt_arena_init(core::ptr::null_mut()), -1);
        assert_eq!(nt_arena_init(mis_arena), -1);
        assert_eq!(nt_set_simd_backend_override(mis_arena, 1), -1);
        assert_eq!(nt_load_default_raid_map(core::ptr::null_mut()), -1);
        assert_eq!(nt_spawn_player(a_cabi.ptr, NT_MAX_PLAYERS as u32, 0.0, 0.0, 0.0, 0), -1);
        assert_eq!(nt_spawn_player(a_cabi.ptr, 0, f32::NAN, 0.0, 0.0, 0), -1);
        assert_eq!(nt_spawn_player(a_cabi.ptr, 0, 0.0, 0.0, f32::NEG_INFINITY, 0), -1);
        assert_eq!(nt_get_player_pose(core::ptr::null(), 0, &mut pose_c), -1);
        assert_eq!(nt_get_player_pose(a_cabi.ptr, NT_MAX_PLAYERS as u32, &mut pose_c), -1);
        assert_eq!(nt_set_player_rtt_ticks(core::ptr::null_mut(), 0, 10), -1);
        assert_eq!(nt_emit_acoustic_event(a_cabi.ptr, 0, f32::INFINITY, 0.0, 0.0, bands.as_ptr()), -1);
        assert_eq!(nt_ingest_client_cmd(a_cabi.ptr, 0, core::ptr::null()), -1);
        assert_eq!(nt_step_kinematics(core::ptr::null_mut()), -1);
        assert_eq!(nt_client_reconcile(a_cabi.ptr, 0, &pose_c, core::ptr::null(), 4, &mut rec_c), -1);
        // Explicit overlap guard: aligned pending_cmds inside arena must be rejected (-1)
        let overlap_cmds = (a_cabi.ptr as *const u8).add(64) as *const ClientInputCmd;
        assert_eq!(nt_client_reconcile(a_cabi.ptr, 0, &pose_c, overlap_cmds, 1, &mut rec_c), -1);
        let overlap_mtu = (a_cabi.ptr as *mut u8).add(64);
        assert_eq!(nt_pack_client_datagram(a_cabi.ptr, 0, 0, overlap_mtu, 1200), -1);
        assert_eq!(
            nt_unpack_client_datagram(a_cabi.ptr, overlap_mtu as *const u8, 64, core::ptr::null_mut(), 0, core::ptr::null_mut()),
            -1
        );
        assert_eq!(nt_resolve_subtick_fire(a_cabi.ptr, 0, &cmd, core::ptr::null_mut()), -1);
        assert_eq!(nt_pack_client_datagram(a_cabi.ptr, 0, 0, buf_c.as_mut_ptr(), 8), -1);
        assert_eq!(
            nt_unpack_client_datagram(a_cabi.ptr, buf_c.as_ptr(), 8, core::ptr::null_mut(), 0, core::ptr::null_mut()),
            -1
        );
        assert_eq!(nt_hash_arena_deterministic(core::ptr::null()), 0);
        assert!(nt_dot16_pairwise_f32(core::ptr::null(), core::ptr::null()).is_nan());
        assert_eq!(nt_cayley_rotor_so3_f32(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), core::ptr::null_mut()), -1);
        assert_eq!(nt_cayley_rotor_so3_f32(mis_f32, core::ptr::null(), core::ptr::null_mut(), core::ptr::null_mut()), -1);
        let bad_w = [f32::NAN, 0.0, 0.0];
        assert_eq!(nt_cayley_rotor_so3_f32(bad_w.as_ptr(), core::ptr::null(), core::ptr::null_mut(), core::ptr::null_mut()), -1);
    }

    // Verify lag-switch quarantine status constant reachable via burst clumping
    let mut q_arena = OwnedArena::new_initialized();
    assert_eq!(safe_core::spawn_player(q_arena.as_mut(), 0, 0.0, 0.0, 0.0, 0), 0);
    for t in 10..20u32 {
        q_arena.as_mut().telemetry_and_header.server_tick = t;
        safe_core::ingest_client_cmd(
            q_arena.as_mut(),
            0,
            &ClientInputCmd {
                cmd_tick: t - 5,
                ..Default::default()
            },
        );
    }
    q_arena.as_mut().telemetry_and_header.server_tick = 45;
    let mut last_st = 0;
    for k in 0..8u32 {
        last_st = safe_core::ingest_client_cmd(
            q_arena.as_mut(),
            0,
            &ClientInputCmd {
                cmd_tick: 16 + k,
                ..Default::default()
            },
        );
    }
    assert_eq!(last_st as u32, NT_GATE_LAG_SWITCH_QUARANTINED);
}
