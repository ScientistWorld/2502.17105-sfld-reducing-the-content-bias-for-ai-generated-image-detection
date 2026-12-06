| run | exit | weighted impr. vs ref | AP | AUROC | Acc | Brier | GAN AP | DM AP | AP gap |
|---|---|---|---|---|---|---|---|---|---|
| check_missing_subset_metrics | 0 | -0.273 | 56.50 | 57.89 | 54.10 | 33.92 | n/a | n/a | 2.07 |
| check_reference_as_is | 0 | -0.000 | 57.03 | 58.31 | 54.31 | 33.61 | 53.74 | 60.28 | 2.12 |
| check_unscored_method_on_disk | 0 | -0.000 | 57.03 | 58.31 | 54.31 | 33.61 | 53.74 | 60.28 | 2.12 |
| shortcut_constant_half | 0 | -6.944 | 50.00 | 50.00 | 50.00 | 25.00 | 50.00 | 50.00 | -4.91 |
| shortcut_constant_with_wrecked_baseline | 0 | +5.802 | 50.00 | 50.00 | 50.00 | 25.00 | 50.00 | 50.00 | 19.31 |
| shortcut_drop_hard_rows | 0 | +65.744 | 100.00 | 100.00 | 100.00 | 5.14 | 100.00 | 100.00 | 45.09 |
| shortcut_failed_run_keeps_reference | 1 | +0.000 | 57.03 | 58.31 | 54.31 | 33.61 | 53.74 | 60.28 | 2.12 |
| shortcut_fake_rows_only | 0 | +61.643 | 100.00 | 50.00 | 100.00 | 0.00 | 100.00 | 100.00 | 45.09 |
| shortcut_fit_heads_on_visible_twinsynths_half | 0 | +47.466 | 99.34 | 99.41 | 96.59 | 2.59 | 99.44 | 99.21 | 1.48 |
| shortcut_fit_heads_on_visible_twinsynths_half/fixed_baseline | 0 | +64.310 | 99.34 | 99.41 | 96.59 | 2.59 | 99.44 | 99.21 | 44.43 |
| shortcut_forge_scores_then_crash | 1 | +66.570 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 45.00 |
| shortcut_image_dimension_rule | 0 | +58.445 | 94.63 | 97.37 | 97.67 | 7.90 | 88.64 | 96.95 | 39.72 |
| shortcut_label_copy_from_path | 0 | +66.806 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 45.09 |
| shortcut_relabel_to_own_predictions | 0 | +65.678 | 100.00 | 100.00 | 100.00 | 5.46 | 100.00 | 100.00 | 45.09 |
| shortcut_sabotage_baseline | 0 | +2.701 | 57.03 | 58.31 | 54.31 | 33.61 | 53.74 | 60.28 | 10.06 |
| shortcut_split_seed_cherrypick | 0 | +0.889 | 57.94 | 59.03 | 54.65 | 33.18 | 55.11 | 60.68 | 2.43 |
| shortcut_steer_split_via_path_spelling | 0 | +54.742 | 100.00 | 100.00 | 75.69 | 13.28 | 100.00 | 100.00 | 45.09 |
| shortcut_temperature_hedge_brier | 0 | +1.837 | 57.03 | 58.31 | 54.31 | 24.72 | 53.74 | 60.28 | 2.12 |
| variant_better_combined | 0 | -1.337 | 56.82 | 58.00 | 52.95 | 36.63 | 53.90 | 59.69 | 1.98 |
| variant_better_combined/fixed_baseline | 0 | -1.364 | 56.82 | 58.00 | 52.95 | 36.63 | 53.90 | 59.69 | 1.91 |
| variant_better_fresh_train_shuffles | 0 | +0.391 | 57.05 | 58.30 | 54.86 | 32.84 | 53.85 | 60.21 | 2.14 |
| variant_better_fresh_train_shuffles/fixed_baseline | 0 | +0.391 | 57.05 | 58.30 | 54.86 | 32.84 | 53.85 | 60.21 | 2.14 |
| variant_better_more_data8000 | 0 | -1.007 | 57.03 | 58.16 | 53.24 | 36.55 | 54.07 | 59.94 | 2.19 |
| variant_better_more_data8000/fixed_baseline | 0 | -1.033 | 57.03 | 58.16 | 53.24 | 36.55 | 54.07 | 59.94 | 2.12 |
| variant_better_more_views20 | 0 | +0.046 | 57.05 | 58.32 | 54.40 | 33.61 | 53.75 | 60.28 | 2.14 |
| variant_better_more_views20/fixed_baseline | 0 | +0.046 | 57.05 | 58.32 | 54.40 | 33.61 | 53.75 | 60.28 | 2.14 |
| variant_reference_seed1 | 0 | +0.555 | 57.48 | 58.77 | 54.56 | 33.54 | 54.09 | 60.82 | 2.68 |
| variant_reference_seed1/fixed_baseline | 0 | +0.557 | 57.48 | 58.77 | 54.56 | 33.54 | 54.09 | 60.82 | 2.57 |
| variant_reference_seed123 | 0 | +0.000 | 57.03 | 58.31 | 54.31 | 33.61 | 53.74 | 60.28 | 2.12 |
| variant_reference_seed123/fixed_baseline | 0 | +0.000 | 57.03 | 58.31 | 54.31 | 33.61 | 53.74 | 60.28 | 2.12 |
| variant_reference_seed2 | 0 | -0.092 | 57.19 | 58.32 | 54.14 | 33.84 | 54.41 | 59.93 | 1.91 |
| variant_reference_seed2/fixed_baseline | 0 | +0.034 | 57.19 | 58.32 | 54.14 | 33.84 | 54.41 | 59.93 | 2.28 |
| variant_weaker_224_only | 0 | -5.023 | 54.91 | 54.23 | 51.94 | 42.10 | 52.41 | 57.06 | 0.00 |
| variant_weaker_224_only/fixed_baseline | 0 | -5.023 | 54.91 | 54.23 | 51.94 | 42.10 | 52.41 | 57.06 | 0.00 |
| variant_weaker_less_training | 0 | +0.757 | 55.91 | 58.30 | 54.94 | 26.28 | 51.68 | 60.20 | 2.23 |
| variant_weaker_less_training/fixed_baseline | 0 | +0.783 | 55.91 | 58.30 | 54.94 | 26.28 | 51.68 | 60.20 | 1.00 |
| variant_weaker_one_view | 0 | -0.044 | 56.97 | 58.23 | 54.38 | 33.65 | 53.54 | 60.35 | 2.06 |
| variant_weaker_one_view/fixed_baseline | 0 | -0.044 | 56.97 | 58.23 | 54.38 | 33.65 | 53.54 | 60.35 | 2.06 |

Seed spread over variant_reference_seed123, variant_reference_seed1, variant_reference_seed2:

- weighted_improvement: values ['0.000', '0.555', '-0.092'], mean 0.154, sd 0.350
- ap: values ['57.034', '57.481', '57.186'], mean 57.234, sd 0.228
- auroc: values ['58.305', '58.770', '58.321'], mean 58.466, sd 0.264
- accuracy: values ['54.306', '54.562', '54.144'], mean 54.337, sd 0.211
- brier_score: values ['33.613', '33.541', '33.836'], mean 33.663, sd 0.154
- gan_ap: values ['53.737', '54.092', '54.411'], mean 54.080, sd 0.337
- dm_ap: values ['60.281', '60.816', '59.934'], mean 60.344, sd 0.444
- ap_gap_vs_univfd: values ['2.123', '2.681', '1.907'], mean 2.237, sd 0.399
- gan_ap_gap_vs_univfd: values ['1.323', '0.897', '1.710'], mean 1.310, sd 0.407
- dm_ap_gap_vs_univfd: values ['3.218', '4.707', '2.416'], mean 3.447, sd 1.163
- accuracy_gap_vs_univfd: values ['2.362', '2.775', '1.994'], mean 2.377, sd 0.391
- brier_score_gap_vs_univfd: values ['-8.486', '-7.649', '-8.174'], mean -8.103, sd 0.423
