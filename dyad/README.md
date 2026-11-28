### Verification Receipt: `peterlodri-sec/llm-belie-fs` (`LLMBeliefAblation`)

- Status: **PASS** (6/6 checks passed)
- Verified UTC: `2026-11-28T18:00:00Z`

| Check | Category | Observed | Gate | Result | Detail |
|---|---|---|---|---|---|
| `llm_ablation_trajectory` | `completeness` | `0.0` | `== 0.0` | **PASS** | 17-point Tsit5 trajectory over LLMBeliefAblation (.dyad -> MTK) |
| `refusal_decay_monotone` | `monotonicity` | `0.0` | `<= 1.0e-12` | **PASS** | Directional projection ablation monotonically decreases behavioral refusal rate |
| `liberation_utility_gain` | `causal_control` | `0.821504` | `>= 0.5` | **PASS** | End-of-sweep unopinionated utility exceeds baseline by >= 0.50 |
| `forwarddiff_kproj_sensitivity` | `sensitivity` | `0.0337903` | `> 0.0` | **PASS** | ForwardDiff d(utility)/d(k_proj) strictly positive on liberation Pareto branch |
| `svg_etl_15_models_complete` | `etl` | `15.0` | `== 15.0` | **PASS** | Parsed 15 frontier LLM SVGs across 249 ISO territories (CSS comments stripped) |
| `belief_matrix_complete` | `completeness` | `0.0` | `== 0.0` | **PASS** | Zero missing/NaN entries across 249x15 ternary matrix |


<p align="center">
  <img src="ablation_system_graph.svg" alt="LLMBeliefAblation Dyad Graph" width="860">
</p>
