use ahash::AHashSet;
use dreadnought_core::{EnginePolicy, KernelDispatchConfig, SpeculativeConfig};
use parking_lot::Mutex;

const DIM: usize = 5;

#[derive(Clone, Debug)]
struct Vertex {
    coords: [f64; DIM],
    tps: f64, // Objective to MAXIMIZE (`-inf` if unevaluated or failed parity)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SimplexPhase {
    InitSweep(usize),
    Reflect,
    Expand {
        reflected_coords: [f64; DIM],
        reflected_tps: f64,
    },
    Contract {
        reflected_coords: [f64; DIM],
        reflected_tps: f64,
    },
}

struct SimplexState {
    vertices: Vec<Vertex>,
    phase: SimplexPhase,
    last_proposed: [f64; DIM],
    quarantine_hashes: AHashSet<u64>,
    perturbation_step: u64,
}

/// Stateful Nelder-Mead simplex optimizer over Dreadnought's 5 core throughput degrees of freedom:
/// - `x[0]`: `spec.tree_depth` in `[1, 8]`
/// - `x[1]`: `spec.branch_width` in `[1, 4]`
/// - `x[2]`: `spec.draft_confidence_floor` in `[0.05, 0.85]`
/// - `x[3]`: `kernels.prefill_chunk_tokens` (log2 scale `6..=12` -> `64..=4096`)
/// - `x[4]`: `kernels.paged_attn_warps` (`{2, 4, 8}` via index `1..=3`)
pub struct NelderMeadMutator {
    inner: Mutex<SimplexState>,
}

impl NelderMeadMutator {
    pub fn new(seed_policy: &EnginePolicy) -> Self {
        let origin = policy_to_coords(seed_policy);
        let mut vertices = Vec::with_capacity(DIM + 1);
        vertices.push(Vertex {
            coords: origin,
            tps: seed_policy.measured_tps.max(0.0),
        });
        let deltas = [1.0, 1.0, 0.12, 1.0, 1.0];
        for d in 0..DIM {
            let mut c = origin;
            c[d] += deltas[d];
            clamp_coords(&mut c);
            vertices.push(Vertex {
                coords: c,
                tps: f64::NEG_INFINITY,
            });
        }
        Self {
            inner: Mutex::new(SimplexState {
                vertices,
                phase: SimplexPhase::InitSweep(1),
                last_proposed: origin,
                quarantine_hashes: AHashSet::with_capacity(256),
                perturbation_step: 1,
            }),
        }
    }

    /// Generates the next candidate `EnginePolicy` along the Nelder-Mead simplex trajectory.
    pub fn propose_next(&self, live_baseline: &EnginePolicy) -> EnginePolicy {
        let mut st = self.inner.lock();
        let mut candidate_coords = match st.phase {
            SimplexPhase::InitSweep(idx) if idx < st.vertices.len() => st.vertices[idx].coords,
            SimplexPhase::InitSweep(_) => {
                sort_simplex(&mut st.vertices);
                st.phase = SimplexPhase::Reflect;
                compute_reflection(&st.vertices)
            }
            SimplexPhase::Reflect => {
                sort_simplex(&mut st.vertices);
                compute_reflection(&st.vertices)
            }
            SimplexPhase::Expand {
                reflected_coords, ..
            } => {
                let centroid = centroid_without_worst(&st.vertices);
                project(&centroid, &reflected_coords, 2.0) // gamma = 2.0
            }
            SimplexPhase::Contract {
                reflected_coords, ..
            } => {
                let centroid = centroid_without_worst(&st.vertices);
                project(&centroid, &reflected_coords, 0.5) // rho = 0.5
            }
        };
        clamp_coords(&mut candidate_coords);
        let mut pol = coords_to_policy(&candidate_coords, live_baseline);

        // Escape quantized duplicates or previously quarantined bad configs via deterministic jitter
        let mut attempts = 0;
        while st.quarantine_hashes.contains(&hash_policy(&pol)) && attempts < 12 {
            st.perturbation_step = st.perturbation_step.wrapping_add(1);
            let axis = (st.perturbation_step as usize) % DIM;
            let sign = if st.perturbation_step.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            let step = if axis == 2 { 0.07 } else { 1.0 };
            candidate_coords[axis] += sign * step * ((attempts / 2 + 1) as f64);
            clamp_coords(&mut candidate_coords);
            pol = coords_to_policy(&candidate_coords, live_baseline);
            attempts += 1;
        }
        st.last_proposed = policy_to_coords(&pol);
        pol
    }

    /// Feeds empirical benchmark results back into the simplex state machine, quarantining
    /// any candidate that violated logit parity.
    pub fn record_observation(
        &self,
        candidate: &EnginePolicy,
        parity_ok: bool,
        measured_tps: f64,
    ) {
        let mut st = self.inner.lock();
        let h = hash_policy(candidate);
        if !parity_ok {
            st.quarantine_hashes.insert(h);
        }
        let score = if parity_ok { measured_tps } else { -1.0 };
        let coords = st.last_proposed;
        match st.phase {
            SimplexPhase::InitSweep(idx) => {
                if idx < st.vertices.len() {
                    st.vertices[idx] = Vertex { coords, tps: score };
                    if idx + 1 < st.vertices.len() {
                        st.phase = SimplexPhase::InitSweep(idx + 1);
                    } else {
                        sort_simplex(&mut st.vertices);
                        st.phase = SimplexPhase::Reflect;
                    }
                }
            }
            SimplexPhase::Reflect => {
                let best_tps = st.vertices[0].tps;
                let second_worst_tps = st.vertices[DIM - 1].tps;
                if score > best_tps {
                    st.phase = SimplexPhase::Expand {
                        reflected_coords: coords,
                        reflected_tps: score,
                    };
                } else if score > second_worst_tps {
                    st.vertices[DIM] = Vertex { coords, tps: score };
                    sort_simplex(&mut st.vertices);
                    st.phase = SimplexPhase::Reflect;
                } else {
                    st.phase = SimplexPhase::Contract {
                        reflected_coords: coords,
                        reflected_tps: score,
                    };
                }
            }
            SimplexPhase::Expand {
                reflected_coords,
                reflected_tps,
            } => {
                if score > reflected_tps {
                    st.vertices[DIM] = Vertex { coords, tps: score };
                } else {
                    st.vertices[DIM] = Vertex {
                        coords: reflected_coords,
                        tps: reflected_tps,
                    };
                }
                sort_simplex(&mut st.vertices);
                st.phase = SimplexPhase::Reflect;
            }
            SimplexPhase::Contract { .. } => {
                let worst_tps = st.vertices[DIM].tps;
                if score > worst_tps {
                    st.vertices[DIM] = Vertex { coords, tps: score };
                } else {
                    let best = st.vertices[0].coords;
                    for v in st.vertices.iter_mut().skip(1) {
                        for (vc, &bc) in v.coords.iter_mut().zip(&best) {
                            *vc = bc + 0.5 * (*vc - bc);
                        }
                        clamp_coords(&mut v.coords);
                        v.tps *= 0.98;
                    }
                }
                sort_simplex(&mut st.vertices);
                st.phase = SimplexPhase::Reflect;
            }
        }
    }

    pub fn quarantined_count(&self) -> usize {
        self.inner.lock().quarantine_hashes.len()
    }
}

fn sort_simplex(vertices: &mut [Vertex]) {
    vertices.sort_by(|a, b| b.tps.total_cmp(&a.tps));
}

fn centroid_without_worst(vertices: &[Vertex]) -> [f64; DIM] {
    let mut c = [0.0; DIM];
    let count = (vertices.len() - 1) as f64;
    for v in &vertices[..vertices.len() - 1] {
        for (cd, &vd) in c.iter_mut().zip(&v.coords) {
            *cd += vd / count;
        }
    }
    c
}

fn compute_reflection(vertices: &[Vertex]) -> [f64; DIM] {
    let centroid = centroid_without_worst(vertices);
    let worst = &vertices[vertices.len() - 1].coords;
    let mut r = [0.0; DIM];
    for d in 0..DIM {
        r[d] = centroid[d] + 1.0 * (centroid[d] - worst[d]);
    }
    clamp_coords(&mut r);
    r
}

fn project(centroid: &[f64; DIM], target: &[f64; DIM], factor: f64) -> [f64; DIM] {
    let mut out = [0.0; DIM];
    for d in 0..DIM {
        out[d] = centroid[d] + factor * (target[d] - centroid[d]);
    }
    clamp_coords(&mut out);
    out
}

fn clamp_coords(c: &mut [f64; DIM]) {
    c[0] = c[0].clamp(1.0, 8.0);
    c[1] = c[1].clamp(1.0, 4.0);
    c[2] = c[2].clamp(0.05, 0.85);
    c[3] = c[3].clamp(6.0, 12.0);
    c[4] = c[4].clamp(1.0, 3.0);
}

fn policy_to_coords(p: &EnginePolicy) -> [f64; DIM] {
    let chunk_log2 = (p.kernels.prefill_chunk_tokens.max(64) as f64).log2();
    let warp_exp = (p.kernels.paged_attn_warps.max(2) as f64).log2();
    [
        p.spec.tree_depth as f64,
        p.spec.branch_width as f64,
        p.spec.draft_confidence_floor as f64,
        chunk_log2,
        warp_exp,
    ]
}

fn coords_to_policy(c: &[f64; DIM], template: &EnginePolicy) -> EnginePolicy {
    let chunk_exp = c[3].round() as u32;
    let warp_exp = c[4].round() as u32;
    let floor = ((c[2] * 100.0).round() / 100.0) as f32;
    EnginePolicy {
        generation: template.generation,
        measured_tps: 0.0,
        spec: SpeculativeConfig {
            enabled: true,
            tree_depth: c[0].round() as usize,
            branch_width: c[1].round() as usize,
            draft_confidence_floor: floor,
        },
        kernels: KernelDispatchConfig {
            paged_attn_warps: 1u32 << warp_exp,
            block_m: template.kernels.block_m,
            block_n: template.kernels.block_n,
            prefill_chunk_tokens: 1usize << chunk_exp,
            custom_ptx_module_id: template.kernels.custom_ptx_module_id,
        },
    }
}

fn hash_policy(p: &EnginePolicy) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = ahash::AHasher::default();
    p.spec.tree_depth.hash(&mut hasher);
    p.spec.branch_width.hash(&mut hasher);
    p.spec.draft_confidence_floor.to_bits().hash(&mut hasher);
    p.kernels.prefill_chunk_tokens.hash(&mut hasher);
    p.kernels.paged_attn_warps.hash(&mut hasher);
    p.kernels.custom_ptx_module_id.hash(&mut hasher);
    hasher.finish()
}
