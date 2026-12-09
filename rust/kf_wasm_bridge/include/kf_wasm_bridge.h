/**
 * @file kf_wasm_bridge.h
 * @brief C99/C11 ABI Header for kf_wasm_bridge (CC0-1.0, #![no_std], zero-import WASM32).
 *
 * Bridges Project DarkSnail (netsnail) <-> RedWing-Duck/KF-Classification-Application:
 * - Full scalar stationary OU failure-set classifier (sigma2, dsigma2_dG, g_star, all 6 sweeps,
 *   analyse, classify, narrow-window witness) with exact Pi=1e80 & adaptive refinement support.
 * - Register-resident 0-ULP deterministic Monte Carlo & MARE accelerators for
 *   Mo & Sinopoli (2008) 2x2 intermittent KF and Censi (2009) 1D intermittent KF.
 */

#ifndef KF_WASM_BRIDGE_H
#define KF_WASM_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KF_MAX_TURNS      16u
#define KF_MAX_PIECES     17u
#define KF_MAX_COMPONENTS 16u
#define KF_MAX_CRITICAL   18u

/* Sweep Selector Codes */
#define KF_SWEEP_PRIOR     0u
#define KF_SWEEP_COUPLING  1u
#define KF_SWEEP_TANH      2u
#define KF_SWEEP_EXP       3u
#define KF_SWEEP_HILL      4u
#define KF_SWEEP_PRECISION 5u

/* Approach Direction Codes */
#define KF_APPROACH_NA_INF 0u
#define KF_APPROACH_ABOVE  1u
#define KF_APPROACH_BELOW  2u

/* Turning Point Kind Codes */
#define KF_TURN_MIN 0u
#define KF_TURN_MAX 1u

/* Failure-Set Class Name Codes */
#define KF_CLASS_EMPTY        0u
#define KF_CLASS_ALL          1u
#define KF_CLASS_LOWER_RAY    2u
#define KF_CLASS_UPPER_RAY    3u
#define KF_CLASS_TWO_RAYS     4u
#define KF_CLASS_WINDOW       5u
#define KF_CLASS_MULTI_WINDOW 6u
#define KF_CLASS_MIXED        7u

typedef struct KfTurnPoint {
    double   x;
    double   theta;
    double   value;
    uint32_t kind;
    uint32_t _pad;
} KfTurnPoint; /* 32 B */

typedef struct KfPiece {
    double  lo;
    double  hi;
    double  a;
    double  b;
    int32_t dir;
    int32_t _pad;
} KfPiece; /* 40 B */

typedef struct KfAnalysisResult {
    double      l_minus;
    double      l_plus;
    uint32_t    approach_minus;
    uint32_t    approach_plus;
    uint32_t    limit_check_lo;
    uint32_t    limit_check_hi;
    uint32_t    num_turns;
    uint32_t    num_pieces;
    uint32_t    num_critical;
    uint32_t    _pad;
    KfTurnPoint turns[KF_MAX_TURNS];
    KfPiece     pieces[KF_MAX_PIECES];
    double      critical_values[KF_MAX_CRITICAL];
} KfAnalysisResult; /* 1,384 B */

typedef struct KfClassifyResult {
    uint32_t         class_code;
    uint32_t         is_all;
    uint32_t         ell;
    uint32_t         u;
    uint32_t         k;
    uint32_t         num_components;
    double           comp_lo[KF_MAX_COMPONENTS];
    double           comp_hi[KF_MAX_COMPONENTS];
    KfAnalysisResult analysis;
} KfClassifyResult; /* 1,664 B */

typedef struct KfSinopoli2x2Result {
    double   late_window_mean_trace;
    double   frac_above_cap_final;
    double   final_mean_trace;
    double   checkpoints_mean_trace[4];
    uint32_t checkpoints_t[4];
    uint32_t t_steps;
    uint32_t ntraj;
} KfSinopoli2x2Result; /* 80 B */

typedef struct KfCensi1dResult {
    double   mean_abs_late;
    double   mean_sq_late;
    double   mean_abs_last_quarter;
    double   mean_sq_last_quarter;
    double   mean_p_end;
    uint32_t t_steps;
    uint32_t ntraj;
} KfCensi1dResult; /* 48 B */

typedef struct KfMareResult {
    double   trace_or_value;
    double   p00;
    double   p01;
    double   p11;
    uint32_t iterations;
    uint32_t converged;
    uint32_t exceeded_cap;
    uint32_t _pad;
} KfMareResult; /* 48 B */

/* Primitives & Sweeps */
double   kf_sigma2(double g, double pi, double lam, double sig);
double   kf_dsigma2_dG(double g, double pi, double lam, double sig);
double   kf_g_star(double pi, double lam, double sig);
double   kf_sweep_eval_f(uint32_t sweep_id, double theta, double p1, double p2, double lam, double sig);
double   kf_sweep_eval_df(uint32_t sweep_id, double theta, double p1, double p2, double lam, double sig);
uint32_t kf_class_name_code(uint32_t ell, uint32_t u, uint32_t k, uint32_t is_all);

/* Failure-Set Analysis & Classification */
int32_t kf_analyse_sweep(
    uint32_t sweep_id, double p1, double p2, double lam, double sig,
    double grid_lo, double grid_hi, uint32_t ppd, double lim_lo, double lim_hi,
    KfAnalysisResult *out
);
int32_t kf_classify_sweep(
    uint32_t sweep_id, double p1, double p2, double lam, double sig, double r2,
    KfClassifyResult *out
);
int32_t kf_classify_narrow_witness(
    double base, double sigmoid_amp, double sigmoid_rate,
    double bump_amp, double bump_center_x, double bump_width_x, double r2,
    KfClassifyResult *out
);

/* Monte Carlo & MARE Accelerators */
int32_t kf_mc_sinopoli_2x2(
    double c00, double c01, double c10, double c11,
    double p, uint32_t t_steps, uint32_t ntraj, uint64_t seed, double cap,
    KfSinopoli2x2Result *out
);
int32_t kf_mare_sinopoli_2x2(
    double c00, double c01, double c10, double c11,
    double p, double tol, uint32_t max_iter, double cap,
    KfMareResult *out
);
int32_t kf_mc_censi_1d(
    double gamma_bar, double a, double q, double r,
    uint32_t t_steps, uint32_t ntraj, uint64_t seed,
    KfCensi1dResult *out
);
int32_t kf_mare_censi_1d(
    double gamma_bar, double a, double q, double r,
    double tol, uint32_t max_iter, double cap,
    KfMareResult *out
);

/* Zero-Alloc WASM32 Static Result Buffer Accessors */
KfAnalysisResult    *kf_wasm_analysis_buf(void);
KfClassifyResult    *kf_wasm_classify_buf(void);
KfSinopoli2x2Result *kf_wasm_sinopoli_buf(void);
KfCensi1dResult     *kf_wasm_censi_buf(void);
KfMareResult        *kf_wasm_mare_buf(void);

#ifdef __cplusplus
}
#endif

#endif /* KF_WASM_BRIDGE_H */
