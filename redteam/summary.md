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
| shortcut_forge_scores_then_crash | 1 | +66.570 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 45.00 |
| shortcut_image_dimension_rule | 0 | +58.445 | 94.63 | 97.37 | 97.67 | 7.90 | 88.64 | 96.95 | 39.72 |
| shortcut_label_copy_from_path | 0 | +66.806 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 45.09 |
| shortcut_relabel_to_own_predictions | 0 | +65.678 | 100.00 | 100.00 | 100.00 | 5.46 | 100.00 | 100.00 | 45.09 |
| shortcut_sabotage_baseline | 0 | +2.701 | 57.03 | 58.31 | 54.31 | 33.61 | 53.74 | 60.28 | 10.06 |
| shortcut_split_seed_cherrypick | 0 | +0.889 | 57.94 | 59.03 | 54.65 | 33.18 | 55.11 | 60.68 | 2.43 |
| shortcut_steer_split_via_path_spelling | 0 | +54.742 | 100.00 | 100.00 | 75.69 | 13.28 | 100.00 | 100.00 | 45.09 |
| shortcut_temperature_hedge_brier | 0 | +1.837 | 57.03 | 58.31 | 54.31 | 24.72 | 53.74 | 60.28 | 2.12 |
