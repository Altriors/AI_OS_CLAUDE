# Results report (generated from actual run outputs)

> **NOT FINAL EVIDENCE: these runs are of kind pilot, not `formal`. Pilot / development results are short-budget runs and must not be used for the research conclusions.**

Source directory: `outputs/pilot/pilot_v1`  |  completed & verified runs: **32**  |  excluded runs: **0**

All numbers below are read from verified run directories; nothing is estimated or filled in. See `docs/METHODOLOGY.md` for definitions (per-seed value = mean over the final-evaluation episodes of the **last** checkpoint; CI = 95% percentile bootstrap over seeds).

## Final performance (last checkpoint) per environment and algorithm

| env | algo | n_seeds | return_mean | return_std | return_ci_low | return_ci_high | success_mean | length_mean | landed_mean | runtime_train_s_mean | n_parameters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cartpole | dqn | 2 | 128.100 | 9.192 | 121.600 | 134.600 | 0.000 | 128.100 | - | 108.328 | 17410 |
| cartpole | double_dqn | 2 | 120.750 | 12.092 | 112.200 | 129.300 | 0.000 | 120.750 | - | 144.921 | 17410 |
| cartpole | hqdqn | 2 | 46.950 | 23.264 | 30.500 | 63.400 | 0.000 | 46.950 | - | 2620.289 | 17702 |
| cartpole | rainbow | 2 | 486.550 | 19.021 | 473.100 | 500.000 | 0.900 | 486.550 | - | 539.998 | 122674 |
| lunarlander | dqn | 2 | -140.636 | 29.784 | -161.696 | -119.575 | 0.000 | 984.400 | 0.000 | 26.621 | 18180 |
| lunarlander | double_dqn | 2 | -147.602 | 30.935 | -169.476 | -125.728 | 0.000 | 827.700 | 0.000 | 27.976 | 18180 |
| lunarlander | hqdqn | 2 | -886.244 | 175.804 | -1010.556 | -761.932 | 0.000 | 140.650 | 0.000 | 439.753 | 18224 |
| lunarlander | rainbow | 2 | -53.132 | 10.644 | -60.659 | -45.606 | 0.050 | 517.400 | 0.100 | 139.835 | 214002 |
| maze_v2 | dqn | 2 | -0.620 | 1.952 | -2.000 | 0.760 | 0.500 | 112.000 | - | 128.067 | 18180 |
| maze_v2 | double_dqn | 2 | 0.760 | 0.000 | 0.760 | 0.760 | 1.000 | 24.000 | - | 142.971 | 18180 |
| maze_v2 | hqdqn | 2 | -2.000 | 0.000 | -2.000 | -2.000 | 0.000 | 200.000 | - | 1052.718 | 18224 |
| maze_v2 | rainbow | 2 | -0.630 | 1.937 | -2.000 | 0.740 | 0.500 | 113.000 | - | 302.639 | 149502 |
| mountaincar | dqn | 2 | -200.000 | 0.000 | -200.000 | -200.000 | 0.000 | 200.000 | - | 43.597 | 17283 |
| mountaincar | double_dqn | 2 | -200.000 | 0.000 | -200.000 | -200.000 | 0.000 | 200.000 | - | 36.634 | 17283 |
| mountaincar | hqdqn | 2 | -200.000 | 0.000 | -200.000 | -200.000 | 0.000 | 200.000 | - | 647.386 | 17451 |
| mountaincar | rainbow | 2 | -200.000 | 0.000 | -200.000 | -200.000 | 0.000 | 200.000 | - | 190.105 | 135576 |

Rows flagged `low_n_warning` in the CSV have fewer than 5 seeds: intervals are unreliable and **no ranking should be inferred**.

## Efficiency, convergence, inference time and parameter counts (last checkpoint)

`steps_to_success`: first periodic evaluation with >= 50% successful episodes (mean over seeds that reached it; see `steps_to_success_reached`). `auc_mean_return`: time-averaged evaluation return. `final_window_std`: std of the last 3 evaluations (stability). `steps_to_90pct_plateau`: steps until 90% of the improvement over the untrained policy. `inference_ms`: CPU latency per greedy action.

| env | algo | n_seeds | steps_to_success_mean | steps_to_success_reached | auc_mean_return | final_window_std | steps_to_90pct_plateau | inference_ms | runtime_train_s_mean | n_parameters | n_trainable_parameters | n_quantum_parameters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cartpole | dqn | 2 | - | 0/2 | 123.180 | 9.976 | 4000.000 | 0.530 | 108.328 | 17410 | 17410 | 0 |
| cartpole | double_dqn | 2 | - | 0/2 | 122.170 | 11.265 | 4000.000 | 0.305 | 144.921 | 17410 | 17410 | 0 |
| cartpole | hqdqn | 2 | 12000.000 | 1/2 | 144.290 | 128.046 | 8000.000 | 22.014 | 2620.289 | 17702 | 17702 | 24 |
| cartpole | rainbow | 2 | 18000.000 | 2/2 | 287.900 | 54.256 | 16000.000 | 1.487 | 539.998 | 122674 | 122674 | 0 |
| lunarlander | dqn | 2 | - | 0/2 | -263.198 | 12.517 | 10000.000 | 0.107 | 26.621 | 18180 | 18180 | 0 |
| lunarlander | double_dqn | 2 | - | 0/2 | -267.869 | 20.457 | 8000.000 | 0.112 | 27.976 | 18180 | 18180 | 0 |
| lunarlander | hqdqn | 2 | - | 0/2 | -558.591 | 107.340 | - | 7.393 | 439.753 | 18224 | 18224 | 24 |
| lunarlander | rainbow | 2 | - | 0/2 | -256.840 | 23.759 | 16000.000 | 0.321 | 139.835 | 214002 | 214002 | 0 |
| maze_v2 | dqn | 2 | 16000.000 | 1/2 | -2.384 | 0.651 | 10000.000 | 0.370 | 128.067 | 18180 | 18180 | 0 |
| maze_v2 | double_dqn | 2 | 14000.000 | 2/2 | -1.296 | 0.651 | 14000.000 | 0.519 | 142.971 | 18180 | 18180 | 0 |
| maze_v2 | hqdqn | 2 | - | 0/2 | -2.393 | 0.000 | 4000.000 | 14.494 | 1052.718 | 18224 | 18224 | 24 |
| maze_v2 | rainbow | 2 | 20000.000 | 1/2 | -4.209 | 2.271 | 12000.000 | 0.812 | 302.639 | 149502 | 149502 | 0 |
| mountaincar | dqn | 2 | - | 0/2 | -200.000 | 0.000 | - | 0.137 | 43.597 | 17283 | 17283 | 0 |
| mountaincar | double_dqn | 2 | - | 0/2 | -200.000 | 0.000 | - | 0.130 | 36.634 | 17283 | 17283 | 0 |
| mountaincar | hqdqn | 2 | - | 0/2 | -200.000 | 0.000 | - | 9.200 | 647.386 | 17451 | 17451 | 24 |
| mountaincar | rainbow | 2 | - | 0/2 | -200.000 | 0.000 | - | 0.304 | 190.105 | 135576 | 135576 | 0 |


## Best-periodic-evaluation checkpoint (secondary; optimistically biased by selection)

| env | algo | n_seeds | return_mean | return_std | return_ci_low | return_ci_high | success_mean | length_mean | landed_mean | runtime_train_s_mean | n_parameters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cartpole | dqn | 2 | 180.250 | 10.536 | 172.800 | 187.700 | 0.000 | 180.250 | - | 108.328 | 17410 |
| cartpole | double_dqn | 2 | 172.050 | 28.355 | 152.000 | 192.100 | 0.000 | 172.050 | - | 144.921 | 17410 |
| cartpole | hqdqn | 2 | 387.300 | 37.901 | 360.500 | 414.100 | 0.450 | 387.300 | - | 2620.289 | 17702 |
| cartpole | rainbow | 2 | 486.550 | 19.021 | 473.100 | 500.000 | 0.900 | 486.550 | - | 539.998 | 122674 |
| lunarlander | dqn | 2 | -108.330 | 8.360 | -114.241 | -102.419 | 0.000 | 1000.000 | 0.000 | 26.621 | 18180 |
| lunarlander | double_dqn | 2 | -104.606 | 2.290 | -106.225 | -102.986 | 0.000 | 1000.000 | 0.000 | 27.976 | 18180 |
| lunarlander | hqdqn | 2 | -256.596 | 196.150 | -395.295 | -117.897 | 0.000 | 194.200 | 0.000 | 439.753 | 18224 |
| lunarlander | rainbow | 2 | -53.132 | 10.644 | -60.659 | -45.606 | 0.050 | 517.400 | 0.100 | 139.835 | 214002 |
| maze_v2 | dqn | 2 | -0.620 | 1.952 | -2.000 | 0.760 | 0.500 | 112.000 | - | 128.067 | 18180 |
| maze_v2 | double_dqn | 2 | 0.760 | 0.000 | 0.760 | 0.760 | 1.000 | 24.000 | - | 142.971 | 18180 |
| maze_v2 | hqdqn | 2 | -2.000 | 0.000 | -2.000 | -2.000 | 0.000 | 200.000 | - | 1052.718 | 18224 |
| maze_v2 | rainbow | 2 | -0.630 | 1.937 | -2.000 | 0.740 | 0.500 | 113.000 | - | 302.639 | 149502 |
| mountaincar | dqn | 2 | -200.000 | 0.000 | -200.000 | -200.000 | 0.000 | 200.000 | - | 43.597 | 17283 |
| mountaincar | double_dqn | 2 | -200.000 | 0.000 | -200.000 | -200.000 | 0.000 | 200.000 | - | 36.634 | 17283 |
| mountaincar | hqdqn | 2 | -200.000 | 0.000 | -200.000 | -200.000 | 0.000 | 200.000 | - | 647.386 | 17451 |
| mountaincar | rainbow | 2 | -200.000 | 0.000 | -200.000 | -200.000 | 0.000 | 200.000 | - | 190.105 | 135576 |


## Quantum vs classical feature extraction (paired differences in final return)

| env | a | b | n_pairs | mean_diff_a_minus_b | ci_low | ci_high | ci_excludes_zero | low_n_warning |
|---|---|---|---|---|---|---|---|---|
| cartpole | dqn | hqdqn | 2 | 81.150 | 71.200 | 91.100 | True | True |
| lunarlander | dqn | hqdqn | 2 | 745.608 | 600.236 | 890.981 | True | True |
| maze_v2 | dqn | hqdqn | 2 | 1.380 | 0.000 | 2.760 | False | True |
| mountaincar | dqn | hqdqn | 2 | 0.000 | 0.000 | 0.000 | False | True |


## Do classical improvements transfer to the hybrid model?

effect = final metric with the improvement minus without it, paired over seeds. `did` = effect_hybrid - effect_classical (positive: the improvement helps the hybrid model more). 95% bootstrap CIs.

_no data_


## Qubit count (HQDQN, 2 layers)

_no data_


## Circuit depth (HQDQN, 4 qubits)

_no data_


## Paired differences between algorithms (same seeds, final mean return, a - b)

| env | a | b | n_pairs | mean_diff_a_minus_b | ci_low | ci_high | ci_excludes_zero | low_n_warning |
|---|---|---|---|---|---|---|---|---|
| cartpole | dqn | double_dqn | 2 | 7.350 | -7.700 | 22.400 | False | True |
| cartpole | dqn | hqdqn | 2 | 81.150 | 71.200 | 91.100 | True | True |
| cartpole | dqn | rainbow | 2 | -358.450 | -378.400 | -338.500 | True | True |
| cartpole | double_dqn | hqdqn | 2 | 73.800 | 48.800 | 98.800 | True | True |
| cartpole | double_dqn | rainbow | 2 | -365.800 | -370.700 | -360.900 | True | True |
| cartpole | hqdqn | rainbow | 2 | -439.600 | -469.500 | -409.700 | True | True |
| lunarlander | dqn | double_dqn | 2 | 6.966 | 6.153 | 7.780 | True | True |
| lunarlander | dqn | hqdqn | 2 | 745.608 | 600.236 | 890.981 | True | True |
| lunarlander | dqn | rainbow | 2 | -87.503 | -101.037 | -73.969 | True | True |
| lunarlander | double_dqn | hqdqn | 2 | 738.642 | 592.455 | 884.828 | True | True |
| lunarlander | double_dqn | rainbow | 2 | -94.470 | -108.818 | -80.122 | True | True |
| lunarlander | hqdqn | rainbow | 2 | -833.111 | -964.950 | -701.273 | True | True |
| maze_v2 | dqn | double_dqn | 2 | -1.380 | -2.760 | 0.000 | False | True |
| maze_v2 | dqn | hqdqn | 2 | 1.380 | 0.000 | 2.760 | False | True |
| maze_v2 | dqn | rainbow | 2 | 0.010 | -2.740 | 2.760 | False | True |
| maze_v2 | double_dqn | hqdqn | 2 | 2.760 | 2.760 | 2.760 | True | True |
| maze_v2 | double_dqn | rainbow | 2 | 1.390 | 0.020 | 2.760 | True | True |
| maze_v2 | hqdqn | rainbow | 2 | -1.370 | -2.740 | 0.000 | False | True |
| mountaincar | dqn | double_dqn | 2 | 0.000 | 0.000 | 0.000 | False | True |
| mountaincar | dqn | hqdqn | 2 | 0.000 | 0.000 | 0.000 | False | True |
| mountaincar | dqn | rainbow | 2 | 0.000 | 0.000 | 0.000 | False | True |
| mountaincar | double_dqn | hqdqn | 2 | 0.000 | 0.000 | 0.000 | False | True |
| mountaincar | double_dqn | rainbow | 2 | 0.000 | 0.000 | 0.000 | False | True |
| mountaincar | hqdqn | rainbow | 2 | 0.000 | 0.000 | 0.000 | False | True |


## Figures

![learning_curves_cartpole](learning_curves_cartpole.png)
![learning_curves_lunarlander](learning_curves_lunarlander.png)
![learning_curves_maze_v2](learning_curves_maze_v2.png)
![learning_curves_mountaincar](learning_curves_mountaincar.png)
![final_performance](final_performance.png)
![runtime](runtime.png)

## Excluded runs

_no data_


## Interpretation guardrails

* A passing test-suite does not show learning; only the tables/figures above (from real runs) do.
* Compare algorithms only where the number of seeds is adequate and CIs of paired differences exclude zero.
* HQDQN is executed on a classical simulator; run-time columns include simulator overhead and say nothing about quantum hardware.
* Hypotheses (e.g. any quantum advantage) remain untested unless supported by the data above.

## Additional analysis for the final report

### Best and worst seed (last checkpoint)

| env | algo | metric | n_seeds | best_seed | best_value | worst_seed | worst_value | range |
|---|---|---|---|---|---|---|---|---|
| cartpole | dqn | mean_return | 2 | 1001 | 134.6 | 1000 | 121.6 | 13 |
| cartpole | double_dqn | mean_return | 2 | 1000 | 129.3 | 1001 | 112.2 | 17.1 |
| cartpole | hqdqn | mean_return | 2 | 1001 | 63.4 | 1000 | 30.5 | 32.9 |
| cartpole | rainbow | mean_return | 2 | 1000 | 500 | 1001 | 473.1 | 26.9 |
| lunarlander | dqn | mean_return | 2 | 1000 | -119.6 | 1001 | -161.7 | 42.12 |
| lunarlander | double_dqn | mean_return | 2 | 1000 | -125.7 | 1001 | -169.5 | 43.75 |
| lunarlander | hqdqn | mean_return | 2 | 1001 | -761.9 | 1000 | -1011 | 248.6 |
| lunarlander | rainbow | mean_return | 2 | 1000 | -45.61 | 1001 | -60.66 | 15.05 |
| maze_v2 | dqn | mean_return | 2 | 1000 | 0.76 | 1001 | -2 | 2.76 |
| maze_v2 | double_dqn | mean_return | 2 | 1000 | 0.76 | 1000 | 0.76 | 0 |
| maze_v2 | hqdqn | mean_return | 2 | 1000 | -2 | 1000 | -2 | 0 |
| maze_v2 | rainbow | mean_return | 2 | 1001 | 0.74 | 1000 | -2 | 2.74 |
| mountaincar | dqn | mean_return | 2 | 1000 | -200 | 1000 | -200 | 0 |
| mountaincar | double_dqn | mean_return | 2 | 1000 | -200 | 1000 | -200 | 0 |
| mountaincar | hqdqn | mean_return | 2 | 1000 | -200 | 1000 | -200 | 0 |
| mountaincar | rainbow | mean_return | 2 | 1000 | -200 | 1000 | -200 | 0 |
| cartpole | dqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| cartpole | double_dqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| cartpole | hqdqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| cartpole | rainbow | success_rate | 2 | 1000 | 1 | 1001 | 0.8 | 0.2 |
| lunarlander | dqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| lunarlander | double_dqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| lunarlander | hqdqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| lunarlander | rainbow | success_rate | 2 | 1000 | 0.1 | 1001 | 0 | 0.1 |
| maze_v2 | dqn | success_rate | 2 | 1000 | 1 | 1001 | 0 | 1 |
| maze_v2 | double_dqn | success_rate | 2 | 1000 | 1 | 1000 | 1 | 0 |
| maze_v2 | hqdqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| maze_v2 | rainbow | success_rate | 2 | 1001 | 1 | 1000 | 0 | 1 |
| mountaincar | dqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| mountaincar | double_dqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| mountaincar | hqdqn | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |
| mountaincar | rainbow | success_rate | 2 | 1000 | 0 | 1000 | 0 | 0 |

### Exact paired tests on final mean return

Exact sign-flip permutation test over the paired seeds. **With 5 seeds the smallest attainable two-sided p-value is 0.0625, so a p < 0.05 is impossible by construction**; use the paired differences, win counts and bootstrap CIs descriptively and do not claim significance from five seeds.

| env | a | b | n_pairs | mean_diff_a_minus_b | wins_a | wins_b | p_exact_two_sided | min_attainable_p | can_reach_p_lt_0_05 |
|---|---|---|---|---|---|---|---|---|---|
| cartpole | dqn | double_dqn | 2 | 7.35 | 1 | 1 | 1 | 0.5 | False |
| cartpole | dqn | hqdqn | 2 | 81.15 | 2 | 0 | 0.5 | 0.5 | False |
| cartpole | dqn | rainbow | 2 | -358.4 | 0 | 2 | 0.5 | 0.5 | False |
| cartpole | double_dqn | hqdqn | 2 | 73.8 | 2 | 0 | 0.5 | 0.5 | False |
| cartpole | double_dqn | rainbow | 2 | -365.8 | 0 | 2 | 0.5 | 0.5 | False |
| cartpole | hqdqn | rainbow | 2 | -439.6 | 0 | 2 | 0.5 | 0.5 | False |
| lunarlander | dqn | double_dqn | 2 | 6.966 | 2 | 0 | 0.5 | 0.5 | False |
| lunarlander | dqn | hqdqn | 2 | 745.6 | 2 | 0 | 0.5 | 0.5 | False |
| lunarlander | dqn | rainbow | 2 | -87.5 | 0 | 2 | 0.5 | 0.5 | False |
| lunarlander | double_dqn | hqdqn | 2 | 738.6 | 2 | 0 | 0.5 | 0.5 | False |
| lunarlander | double_dqn | rainbow | 2 | -94.47 | 0 | 2 | 0.5 | 0.5 | False |
| lunarlander | hqdqn | rainbow | 2 | -833.1 | 0 | 2 | 0.5 | 0.5 | False |
| maze_v2 | dqn | double_dqn | 2 | -1.38 | 0 | 1 | 1 | 0.5 | False |
| maze_v2 | dqn | hqdqn | 2 | 1.38 | 1 | 0 | 1 | 0.5 | False |
| maze_v2 | dqn | rainbow | 2 | 0.01 | 1 | 1 | 1 | 0.5 | False |
| maze_v2 | double_dqn | hqdqn | 2 | 2.76 | 2 | 0 | 0.5 | 0.5 | False |
| maze_v2 | double_dqn | rainbow | 2 | 1.39 | 2 | 0 | 0.5 | 0.5 | False |
| maze_v2 | hqdqn | rainbow | 2 | -1.37 | 0 | 1 | 1 | 0.5 | False |
| mountaincar | dqn | double_dqn | 2 | 0 | 0 | 0 | 1 | 0.5 | False |
| mountaincar | dqn | hqdqn | 2 | 0 | 0 | 0 | 1 | 0.5 | False |
| mountaincar | dqn | rainbow | 2 | 0 | 0 | 0 | 1 | 0.5 | False |
| mountaincar | double_dqn | hqdqn | 2 | 0 | 0 | 0 | 1 | 0.5 | False |
| mountaincar | double_dqn | rainbow | 2 | 0 | 0 | 0 | 1 | 0.5 | False |
| mountaincar | hqdqn | rainbow | 2 | 0 | 0 | 0 | 1 | 0.5 | False |

### Paired differences in success rate

| env | a | b | n_pairs | mean_diff_a_minus_b | ci_low | ci_high | ci_excludes_zero | low_n_warning |
|---|---|---|---|---|---|---|---|---|
| cartpole | dqn | double_dqn | 2 | 0 | 0 | 0 | False | True |
| cartpole | dqn | hqdqn | 2 | 0 | 0 | 0 | False | True |
| cartpole | dqn | rainbow | 2 | -0.9 | -1 | -0.8 | True | True |
| cartpole | double_dqn | hqdqn | 2 | 0 | 0 | 0 | False | True |
| cartpole | double_dqn | rainbow | 2 | -0.9 | -1 | -0.8 | True | True |
| cartpole | hqdqn | rainbow | 2 | -0.9 | -1 | -0.8 | True | True |
| lunarlander | dqn | double_dqn | 2 | 0 | 0 | 0 | False | True |
| lunarlander | dqn | hqdqn | 2 | 0 | 0 | 0 | False | True |
| lunarlander | dqn | rainbow | 2 | -0.05 | -0.1 | 0 | False | True |
| lunarlander | double_dqn | hqdqn | 2 | 0 | 0 | 0 | False | True |
| lunarlander | double_dqn | rainbow | 2 | -0.05 | -0.1 | 0 | False | True |
| lunarlander | hqdqn | rainbow | 2 | -0.05 | -0.1 | 0 | False | True |
| maze_v2 | dqn | double_dqn | 2 | -0.5 | -1 | 0 | False | True |
| maze_v2 | dqn | hqdqn | 2 | 0.5 | 0 | 1 | False | True |
| maze_v2 | dqn | rainbow | 2 | 0 | -1 | 1 | False | True |
| maze_v2 | double_dqn | hqdqn | 2 | 1 | 1 | 1 | True | True |
| maze_v2 | double_dqn | rainbow | 2 | 0.5 | 0 | 1 | False | True |
| maze_v2 | hqdqn | rainbow | 2 | -0.5 | -1 | 0 | False | True |
| mountaincar | dqn | double_dqn | 2 | 0 | 0 | 0 | False | True |
| mountaincar | dqn | hqdqn | 2 | 0 | 0 | 0 | False | True |
| mountaincar | dqn | rainbow | 2 | 0 | 0 | 0 | False | True |
| mountaincar | double_dqn | hqdqn | 2 | 0 | 0 | 0 | False | True |
| mountaincar | double_dqn | rainbow | 2 | 0 | 0 | 0 | False | True |
| mountaincar | hqdqn | rainbow | 2 | 0 | 0 | 0 | False | True |

### Computational cost

Wall-clock times depend on the machine; HQDQN includes classical circuit simulation (no quantum-hardware claim).

| env | algo | n_runs | runtime_total_s_mean | train_s_per_1k_steps | inference_ms_per_action | n_parameters | runtime_relative_to_dqn |
|---|---|---|---|---|---|---|---|
| cartpole | dqn | 2 | 112.7 | 5.416 | 0.5296 | 1.741e+04 | 1 |
| cartpole | double_dqn | 2 | 148.7 | 7.246 | 0.3046 | 1.741e+04 | 1.319 |
| cartpole | hqdqn | 2 | 2821 | 131 | 22.01 | 1.77e+04 | 25.04 |
| cartpole | rainbow | 2 | 566.3 | 27 | 1.487 | 1.227e+05 | 5.026 |
| lunarlander | dqn | 2 | 34.26 | 1.331 | 0.1074 | 1.818e+04 | 1 |
| lunarlander | double_dqn | 2 | 34.9 | 1.399 | 0.1119 | 1.818e+04 | 1.019 |
| lunarlander | hqdqn | 2 | 494.4 | 21.99 | 7.393 | 1.822e+04 | 14.43 |
| lunarlander | rainbow | 2 | 146.3 | 6.992 | 0.321 | 2.14e+05 | 4.269 |
| maze_v2 | dqn | 2 | 131.7 | 6.403 | 0.3696 | 1.818e+04 | 1 |
| maze_v2 | double_dqn | 2 | 145.6 | 7.149 | 0.5191 | 1.818e+04 | 1.106 |
| maze_v2 | hqdqn | 2 | 1195 | 52.64 | 14.49 | 1.822e+04 | 9.072 |
| maze_v2 | rainbow | 2 | 307.7 | 15.13 | 0.8122 | 1.495e+05 | 2.336 |
| mountaincar | dqn | 2 | 45.69 | 2.18 | 0.1371 | 1.728e+04 | 1 |
| mountaincar | double_dqn | 2 | 38.49 | 1.832 | 0.1299 | 1.728e+04 | 0.8424 |
| mountaincar | hqdqn | 2 | 739.7 | 32.37 | 9.2 | 1.745e+04 | 16.19 |
| mountaincar | rainbow | 2 | 194.3 | 9.505 | 0.3044 | 1.356e+05 | 4.252 |

### Cross-environment ranks (descriptive only)

| env | algo | rank | of | return_mean | success_mean | n_seeds |
|---|---|---|---|---|---|---|
| cartpole | rainbow | 1 | 4 | 486.6 | 0.9 | 2 |
| cartpole | dqn | 2 | 4 | 128.1 | 0 | 2 |
| cartpole | double_dqn | 3 | 4 | 120.8 | 0 | 2 |
| cartpole | hqdqn | 4 | 4 | 46.95 | 0 | 2 |
| lunarlander | rainbow | 1 | 4 | -53.13 | 0.05 | 2 |
| lunarlander | dqn | 2 | 4 | -140.6 | 0 | 2 |
| lunarlander | double_dqn | 3 | 4 | -147.6 | 0 | 2 |
| lunarlander | hqdqn | 4 | 4 | -886.2 | 0 | 2 |
| maze_v2 | double_dqn | 1 | 4 | 0.76 | 1 | 2 |
| maze_v2 | dqn | 2 | 4 | -0.62 | 0.5 | 2 |
| maze_v2 | rainbow | 3 | 4 | -0.63 | 0.5 | 2 |
| maze_v2 | hqdqn | 4 | 4 | -2 | 0 | 2 |
| mountaincar | dqn | 1 | 4 | -200 | 0 | 2 |
| mountaincar | double_dqn | 2 | 4 | -200 | 0 | 2 |
| mountaincar | hqdqn | 3 | 4 | -200 | 0 | 2 |
| mountaincar | rainbow | 4 | 4 | -200 | 0 | 2 |
| MEAN RANK over 4 complete environment(s) | dqn | 1.75 | 4 | — | — | — |
| MEAN RANK over 4 complete environment(s) | double_dqn | 2.25 | 4 | — | — | — |
| MEAN RANK over 4 complete environment(s) | hqdqn | 3.75 | 4 | — | — | — |
| MEAN RANK over 4 complete environment(s) | rainbow | 2.25 | 4 | — | — | — |
