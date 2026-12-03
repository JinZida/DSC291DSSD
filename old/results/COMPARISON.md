# The new code against the old build

Old results: `results\old_build\chunks__team_full_year_pictures`. A difference near 1e-12 or smaller is the same number.

| new file | lines | only old | only new | largest difference | one side empty |
|---|---|---|---|---|---|
| 01_data/cleaning_funnel.csv | 5 | 0 | 0 | 0.0e+00 | 0 |
| 01_data/dataset_counts.csv | 11 | 0 | 0 | 0.0e+00 | 0 |
| 02_folds/inner_audit.csv | 134 | 0 | 0 | 0.0e+00 | 0 |
| 02_folds/places.csv | 11 | 0 | 0 | 0.0e+00 | 0 |
| 02_folds/split_audit.csv | 44 | 0 | 0 | 0.0e+00 | 0 |
| 03_old_scores/metrics.csv | 27 | 0 | 0 | 4.1e-14 | 0 |
| 04_ladder/metrics.csv | 228 | 0 | 0 | 5.4e-13 | 0 |
| 04_ladder/paired.csv | 27 | 0 | 0 | 3.3e-13 | 0 |
| 04_ladder/shuffle_flags.csv | 114 | 0 | 0 | 2.0e-16 | 0 |
| 04_ladder/two_folds.csv | 10 | 0 | 0 | 0.0e+00 | 0 |
| 04_ladder/predictions.parquet | 634,990 | 0 | 0 | 6.7e-15 | 0 |
| 05_steps/country_metrics.csv | - | no old file | | | |
| 05_steps/country_step.csv | 27 | 0 | 0 | 2.8e-13 | 0 |
| 05_steps/ladder.csv | 27 | 0 | 0 | 3.3e-13 | 0 |
| 05_steps/metrics.csv | 135 | 0 | 0 | 5.4e-14 | 0 |
| 05_steps/paired.csv | 27 | 0 | 0 | 3.3e-13 | 0 |
| 05_steps/shuffle_flags.csv | 135 | 0 | 0 | 2.0e-16 | 0 |
| 05_steps/predictions.parquet | 1,904,970 | 0 | 0 | 1.0e-14 | 0 |
| 05b_distance/distance.csv | 36 | 0 | 0 | 2.0e-13 | 0 |
| 05b_distance/kept.csv | 108 | 0 | 0 | 0.0e+00 | 0 |
| 05b_distance/metrics.csv | 135 | 0 | 0 | 6.2e-14 | 0 |
| 05b_distance/pictures.csv | 27 | 0 | 0 | 3.3e-13 | 0 |
| 05b_distance/shuffle_flags.csv | 108 | 0 | 0 | 2.0e-16 | 0 |
| 05b_distance/predictions.parquet | 629,928 | 0 | 0 | 1.2e-14 | 0 |
| 05c_new_year/by_year.csv | 15 | 0 | 0 | 7.0e-16 | 0 |
| 05c_new_year/metrics.csv | 9 | 0 | 0 | 9.3e-14 | 0 |
| 05c_new_year/paired.csv | 3 | 0 | 0 | 2.2e-13 | 0 |
| 05c_new_year/shuffle_flags.csv | 9 | 0 | 0 | 1.0e-16 | 0 |
| 05c_new_year/predictions.parquet | 275,904 | 0 | 0 | 4.9e-15 | 0 |
| 06_targets/boxes.csv | 72 | 0 | 0 | 0.0e+00 | 0 |
| 06_targets/controls.csv | 18 | 0 | 0 | 1.1e-16 | 0 |
| 06_targets/families.csv | 144 | 0 | 0 | 1.1e-16 | 0 |
| 06_targets/ranks.csv | 414 | 0 | 0 | 1.8e-15 | 0 |
| 06_targets/shuffle_flags.csv | 414 | 0 | 0 | 8.9e-16 | 0 |
| 06_targets/predictions.parquet | 2,265,040 | 0 | 0 | 6.7e-15 | 0 |
| 07_foundation_models/coverage.csv | 63 | 0 | 0 | 0.0e+00 | 0 |
| 07_foundation_models/metrics.csv | 456 | 54 | 0 | 2.8e-13 | 1620 |
| 07_foundation_models/paired.csv | 36 | 0 | 0 | 1.9e-13 | 0 |
| 07_foundation_models/paired_with_a_vector.csv | - | no old file | | | |
| 07_foundation_models/pooled.csv | - | no old file | | | |
| 07_foundation_models/shuffle_flags.csv | 228 | 27 | 0 | 2.0e-16 | 162 |
| 07_foundation_models/with_a_vector.csv | 18 | 0 | 0 | 6.6e-14 | 0 |
| 07_foundation_models/predictions.parquet | 1,267,876 | 147720 | 0 | 6.7e-15 | 295440 |
| 07b_extra_inputs/metrics.csv | 99 | 0 | 0 | 9.4e-14 | 0 |
| 07b_extra_inputs/paired.csv | 9 | 0 | 0 | 2.2e-13 | 0 |
| 07b_extra_inputs/pooled.csv | - | no old file | | | |
| 07b_extra_inputs/shuffle_flags.csv | 81 | 0 | 0 | 2.0e-16 | 0 |
| 07b_extra_inputs/predictions.parquet | 979,670 | 0 | 0 | 6.7e-15 | 0 |
| 08_why/ceiling.csv | 8 | 0 | 0 | 4.0e-16 | 0 |
| 08_why/pairs.csv | 54 | 0 | 0 | 1.1e-16 | 0 |
| 08_why/shuffle_flags.csv | 18 | 0 | 0 | 1.1e-16 | 0 |
| 08_why/wrong_year.csv | 18 | 0 | 0 | 1.1e-16 | 0 |
| 08_why/predictions.parquet | 88,124 | 0 | 0 | 0.0e+00 | 0 |
| 09_use/against_controls.csv | 144 | 0 | 0 | 0.0e+00 | 0 |
| 09_use/kshot.csv | 288 | 0 | 0 | 1.3e-15 | 0 |
| 09_use/kshot_pairs.csv | 144 | 0 | 0 | 9.0e-16 | 0 |
| 09_use/visit_pairs.csv | 54 | 0 | 0 | 0.0e+00 | 0 |
| 09_use/visits.csv | 4,410 | 0 | 0 | 0.0e+00 | 0 |

## 01_data/cleaning_funnel.csv

```
    column  largest difference  one side empty
label_rows             0.0e+00               0
```

## 01_data/dataset_counts.csv

```
     column  largest difference  one side empty
       kept             0.0e+00               0
     locked             0.0e+00               0
       open             0.0e+00               0
open_strict             0.0e+00               0
   villages             0.0e+00               0
      cells             0.0e+00               0
    regions             0.0e+00               0
      years             0.0e+00               0
```

## 02_folds/inner_audit.csv

```
                  column  largest difference  one side empty
              train_rows             0.0e+00               0
         new_inner_folds             0.0e+00               0
    new_share_within_2km             0.0e+00               0
     new_inner_fit_share             0.0e+00               0
largest_inner_fold_share             0.0e+00               0
```

## 02_folds/places.csv

```
               column  largest difference  one side empty
            open_rows             0.0e+00               0
             villages             0.0e+00               0
places_over_all_years             0.0e+00               0
  largest_place_share             0.0e+00               0
top_five_places_share             0.0e+00               0
```

## 02_folds/split_audit.csv

```
              column  largest difference  one side empty
           test_rows             0.0e+00               0
test_folds_with_rows             0.0e+00               0
     train_rows_mean             0.0e+00               0
     min_km_to_train             0.0e+00               0
    share_within_2km             0.0e+00               0
  median_km_to_train             0.0e+00               0
```

## 03_old_scores/metrics.csv

```
                   column  largest difference  one side empty
                     rmse             0.0e+00               0
                      mae             0.0e+00               0
                     bias             0.0e+00               0
                       r2             1.1e-16               0
                        s             0.0e+00               0
               r2_between             0.0e+00               0
                r2_inside             0.0e+00               0
             part_between             0.0e+00               0
              part_inside             0.0e+00               0
                 n_fields             0.0e+00               0
                  n_cells             0.0e+00               0
     share_in_large_cells             0.0e+00               0
          r2_within_3plus             0.0e+00               0
              rank_inside             0.0e+00               0
               weakest_20             0.0e+00               0
               n_villages             0.0e+00               0
                 rmse_low             2.9e-15               0
                rmse_high             2.4e-15               0
                   r2_low             6.0e-15               0
                  r2_high             1.0e-14               0
                    s_low             7.7e-15               0
                   s_high             3.6e-15               0
           r2_between_low             4.1e-14               0
          r2_between_high             2.3e-14               0
            r2_inside_low             4.8e-15               0
           r2_inside_high             2.5e-15               0
         part_between_low             1.5e-14               0
        part_between_high             1.7e-14               0
          part_inside_low             2.5e-15               0
         part_inside_high             1.5e-15               0
          rank_inside_low             1.1e-16               0
         rank_inside_high             1.1e-16               0
 rank_inside_low_old_rule             1.1e-16               0
rank_inside_high_old_rule             1.1e-16               0
```

## 04_ladder/metrics.csv

```
              column  largest difference  one side empty
                rmse             4.4e-16               0
                bias             6.9e-16               0
                  r2             2.0e-16               0
                   s             0.0e+00               0
          r2_between             3.3e-16               0
           r2_inside             4.0e-16               0
        part_between             1.1e-16               0
         part_inside             4.0e-16               0
            n_fields             0.0e+00               0
             n_cells             0.0e+00               0
share_in_large_cells             0.0e+00               0
         rank_inside             0.0e+00               0
          weakest_20             0.0e+00               0
          n_villages             0.0e+00               0
            rmse_low             3.1e-15               0
           rmse_high             2.9e-15               0
              r2_low             3.9e-14               0
             r2_high             2.4e-14               0
               s_low             9.2e-15               0
              s_high             1.2e-14               0
      r2_between_low             5.4e-13               0
     r2_between_high             2.0e-13               0
       r2_inside_low             5.6e-15               0
      r2_inside_high             6.9e-15               0
    part_between_low             3.9e-14               0
   part_between_high             2.4e-14               0
     part_inside_low             4.3e-15               0
    part_inside_high             4.4e-15               0
     rank_inside_low             1.1e-16               0
    rank_inside_high             1.1e-16               0
```

## 04_ladder/paired.csv

```
                  column  largest difference  one side empty
                n_fields             0.0e+00               0
         rmse_difference             2.3e-15               0
                rmse_low             5.1e-15               0
               rmse_high             2.1e-15               0
                  rmse_p             0.0e+00               0
           r2_difference             2.2e-15               0
                  r2_low             1.4e-15               0
                 r2_high             2.2e-15               0
                    r2_p             0.0e+00               0
  rank_inside_difference             1.1e-16               0
         rank_inside_low             9.7e-17               0
        rank_inside_high             1.7e-16               0
           rank_inside_p             0.0e+00               0
     rmse_change_percent             1.4e-13               0
 rmse_change_percent_low             3.3e-13               0
rmse_change_percent_high             1.4e-13               0
             rmse_p_holm             0.0e+00               0
               r2_p_holm             0.0e+00               0
      rank_inside_p_holm             0.0e+00               0
```

## 04_ladder/shuffle_flags.csv

```
     column  largest difference  one side empty
   n_fields             0.0e+00               0
         r2             2.0e-16               0
rank_inside             0.0e+00               0
   r2_limit             0.0e+00               0
 rank_limit             0.0e+00               0
       flag             0.0e+00               0
```

## 04_ladder/two_folds.csv

```
                         column  largest difference  one side empty
                village-seasons             0.0e+00               0
                   in two folds             0.0e+00               0
                 fields in them             0.0e+00               0
                    rank inside             0.0e+00               0
rank inside, one group per fold             0.0e+00               0
         fields in groups of 3+             0.0e+00               0
             the same, per fold             0.0e+00               0
```

## 04_ladder/predictions.parquet

```
column  largest difference  one side empty
     y             0.0e+00               0
     p             6.7e-15               0
```

## 05_steps/country_step.csv

```
                  column  largest difference  one side empty
                n_fields             0.0e+00               0
         rmse_difference             3.1e-15               0
                rmse_low             5.0e-15               0
               rmse_high             3.8e-15               0
                  rmse_p             0.0e+00               0
           r2_difference             1.5e-14               0
                  r2_low             3.7e-14               0
                 r2_high             2.4e-14               0
                    r2_p             0.0e+00               0
  rank_inside_difference             0.0e+00               0
         rank_inside_low             0.0e+00               0
        rank_inside_high             0.0e+00               0
           rank_inside_p             0.0e+00               0
     rmse_change_percent             1.7e-13               0
 rmse_change_percent_low             2.8e-13               0
rmse_change_percent_high             2.1e-13               0
             rmse_p_holm             0.0e+00               0
               r2_p_holm             0.0e+00               0
      rank_inside_p_holm             0.0e+00               0
```

## 05_steps/ladder.csv

```
                  column  largest difference  one side empty
     rmse_change_percent             5.9e-14               0
 rmse_change_percent_low             3.3e-13               0
rmse_change_percent_high             1.1e-13               0
             rmse_p_holm             0.0e+00               0
           r2_difference             1.6e-15               0
  rank_inside_difference             1.1e-16               0
                r2_place             2.0e-16               0
             r2_pictures             2.0e-16               0
      median_km_to_train             0.0e+00               0
```

## 05_steps/metrics.csv

```
              column  largest difference  one side empty
                rmse             4.4e-16               0
                bias             6.9e-16               0
                  r2             2.0e-16               0
                   s             0.0e+00               0
          r2_between             1.1e-15               0
           r2_inside             4.0e-16               0
        part_between             5.0e-16               0
         part_inside             2.0e-16               0
            n_fields             0.0e+00               0
             n_cells             0.0e+00               0
share_in_large_cells             0.0e+00               0
         rank_inside             0.0e+00               0
          weakest_20             0.0e+00               0
          n_villages             0.0e+00               0
            rmse_low             2.9e-15               0
           rmse_high             4.0e-15               0
              r2_low             2.2e-14               0
             r2_high             2.7e-14               0
               s_low             7.7e-15               0
              s_high             3.6e-15               0
      r2_between_low             5.4e-14               0
     r2_between_high             4.0e-14               0
       r2_inside_low             3.6e-15               0
      r2_inside_high             4.1e-15               0
    part_between_low             2.0e-14               0
   part_between_high             2.5e-14               0
     part_inside_low             3.9e-15               0
    part_inside_high             4.4e-15               0
     rank_inside_low             1.1e-16               0
    rank_inside_high             1.1e-16               0
```

## 05_steps/paired.csv

```
                  column  largest difference  one side empty
                n_fields             0.0e+00               0
         rmse_difference             9.0e-16               0
                rmse_low             5.1e-15               0
               rmse_high             1.8e-15               0
                  rmse_p             0.0e+00               0
           r2_difference             1.6e-15               0
                  r2_low             2.9e-15               0
                 r2_high             2.5e-15               0
                    r2_p             0.0e+00               0
  rank_inside_difference             1.1e-16               0
         rank_inside_low             1.9e-16               0
        rank_inside_high             2.2e-16               0
           rank_inside_p             0.0e+00               0
     rmse_change_percent             5.9e-14               0
 rmse_change_percent_low             3.3e-13               0
rmse_change_percent_high             1.1e-13               0
             rmse_p_holm             0.0e+00               0
               r2_p_holm             0.0e+00               0
      rank_inside_p_holm             0.0e+00               0
```

## 05_steps/shuffle_flags.csv

```
                  column  largest difference  one side empty
                n_fields             0.0e+00               0
                      r2             2.0e-16               0
             rank_inside             0.0e+00               0
                r2_limit             0.0e+00               0
              rank_limit             0.0e+00               0
                    flag             0.0e+00               0
below_the_negative_limit             0.0e+00               0
```

## 05_steps/predictions.parquet

```
column  largest difference  one side empty
     y             0.0e+00               0
     p             1.0e-14               0
```

## 05b_distance/distance.csv

```
                  column  largest difference  one side empty
                n_fields             0.0e+00               0
         rmse_difference             2.2e-15               0
                rmse_low             2.0e-15               0
               rmse_high             3.2e-15               0
                  rmse_p             0.0e+00               0
           r2_difference             2.1e-15               0
                  r2_low             3.6e-15               0
                 r2_high             1.4e-15               0
                    r2_p             0.0e+00               0
  rank_inside_difference             1.0e-16               0
         rank_inside_low             1.1e-16               0
        rank_inside_high             2.0e-16               0
           rank_inside_p             0.0e+00               0
     rmse_change_percent             1.4e-13               0
 rmse_change_percent_low             1.3e-13               0
rmse_change_percent_high             2.0e-13               0
             rmse_p_holm             0.0e+00               0
               r2_p_holm             0.0e+00               0
      rank_inside_p_holm             0.0e+00               0
```

## 05b_distance/kept.csv

```
             column  largest difference  one side empty
               test             0.0e+00               0
train_village_split             0.0e+00               0
         train_kept             0.0e+00               0
      train_control             0.0e+00               0
    nearest_kept_km             0.0e+00               0
```

## 05b_distance/metrics.csv

```
              column  largest difference  one side empty
                rmse             4.4e-16               0
                bias             1.1e-15               0
                  r2             1.9e-16               0
                   s             0.0e+00               0
          r2_between             1.4e-15               0
           r2_inside             2.2e-16               0
        part_between             2.2e-16               0
         part_inside             1.0e-16               0
            n_fields             0.0e+00               0
             n_cells             0.0e+00               0
share_in_large_cells             0.0e+00               0
         rank_inside             0.0e+00               0
          weakest_20             0.0e+00               0
          n_villages             0.0e+00               0
            rmse_low             2.4e-15               0
           rmse_high             2.0e-15               0
              r2_low             2.5e-14               0
             r2_high             3.0e-14               0
               s_low             7.7e-15               0
              s_high             3.6e-15               0
      r2_between_low             6.2e-14               0
     r2_between_high             5.2e-14               0
       r2_inside_low             4.0e-15               0
      r2_inside_high             6.3e-15               0
    part_between_low             3.9e-14               0
   part_between_high             2.1e-14               0
     part_inside_low             3.9e-15               0
    part_inside_high             4.4e-15               0
     rank_inside_low             1.1e-16               0
    rank_inside_high             1.1e-16               0
```

## 05b_distance/pictures.csv

```
                  column  largest difference  one side empty
                n_fields             0.0e+00               0
         rmse_difference             1.5e-15               0
                rmse_low             5.1e-15               0
               rmse_high             2.2e-15               0
                  rmse_p             0.0e+00               0
           r2_difference             2.0e-15               0
                  r2_low             1.7e-15               0
                 r2_high             3.4e-15               0
                    r2_p             0.0e+00               0
  rank_inside_difference             1.1e-16               0
         rank_inside_low             1.0e-16               0
        rank_inside_high             1.1e-16               0
           rank_inside_p             0.0e+00               0
     rmse_change_percent             7.6e-14               0
 rmse_change_percent_low             3.3e-13               0
rmse_change_percent_high             1.3e-13               0
             rmse_p_holm             0.0e+00               0
               r2_p_holm             0.0e+00               0
      rank_inside_p_holm             0.0e+00               0
```

## 05b_distance/shuffle_flags.csv

```
     column  largest difference  one side empty
   n_fields             0.0e+00               0
         r2             2.0e-16               0
rank_inside             0.0e+00               0
   r2_limit             0.0e+00               0
 rank_limit             0.0e+00               0
       flag             0.0e+00               0
```

## 05b_distance/predictions.parquet

```
column  largest difference  one side empty
     y             0.0e+00               0
     p             1.2e-14               0
```

## 05c_new_year/by_year.csv

```
     column  largest difference  one side empty
     fields             0.0e+00               0
         r2             9.7e-17               0
       bias             7.0e-16               0
       rmse             2.2e-16               0
rank_inside             0.0e+00               0
```

## 05c_new_year/metrics.csv

```
              column  largest difference  one side empty
                rmse             0.0e+00               0
                bias             1.0e-16               0
                  r2             9.7e-17               0
                   s             0.0e+00               0
          r2_between             2.1e-16               0
           r2_inside             1.0e-16               0
        part_between             1.0e-16               0
         part_inside             1.0e-16               0
            n_fields             0.0e+00               0
             n_cells             0.0e+00               0
share_in_large_cells             0.0e+00               0
         rank_inside             0.0e+00               0
          weakest_20             0.0e+00               0
          n_villages             0.0e+00               0
            rmse_low             2.9e-15               0
           rmse_high             1.6e-15               0
              r2_low             3.2e-14               0
             r2_high             2.0e-14               0
               s_low             7.7e-15               0
              s_high             1.4e-15               0
      r2_between_low             9.3e-14               0
     r2_between_high             6.9e-14               0
       r2_inside_low             8.0e-15               0
      r2_inside_high             3.6e-15               0
    part_between_low             1.6e-14               0
   part_between_high             2.1e-14               0
     part_inside_low             1.8e-15               0
    part_inside_high             1.9e-15               0
     rank_inside_low             0.0e+00               0
    rank_inside_high             9.7e-17               0
```

## 05c_new_year/paired.csv

```
                  column  largest difference  one side empty
                n_fields             0.0e+00               0
         rmse_difference             3.6e-15               0
                rmse_low             1.9e-15               0
               rmse_high             3.1e-15               0
                  rmse_p             0.0e+00               0
           r2_difference             4.8e-15               0
                  r2_low             1.0e-15               0
                 r2_high             2.0e-15               0
                    r2_p             0.0e+00               0
  rank_inside_difference             0.0e+00               0
         rank_inside_low             0.0e+00               0
        rank_inside_high             0.0e+00               0
           rank_inside_p             0.0e+00               0
     rmse_change_percent             2.2e-13               0
 rmse_change_percent_low             1.1e-13               0
rmse_change_percent_high             1.9e-13               0
             rmse_p_holm             0.0e+00               0
               r2_p_holm             0.0e+00               0
      rank_inside_p_holm             0.0e+00               0
```

## 05c_new_year/shuffle_flags.csv

```
     column  largest difference  one side empty
   n_fields             0.0e+00               0
         r2             1.0e-16               0
rank_inside             0.0e+00               0
   r2_limit             0.0e+00               0
 rank_limit             0.0e+00               0
       flag             0.0e+00               0
```

## 05c_new_year/predictions.parquet

```
column  largest difference  one side empty
     y             0.0e+00               0
     p             4.9e-15               0
```

## 06_targets/boxes.csv

```
              column  largest difference  one side empty
   rank_inside_boxes             0.0e+00               0
fields_in_boxes_of_3             0.0e+00               0
```

## 06_targets/controls.csv

```
             column  largest difference  one side empty
           rank_GLc             1.1e-16               0
           its_rank             1.1e-16               0
   difference_to_it             1.1e-16               0
          largest_p             0.0e+00               0
beats_every_control             0.0e+00               0
             p_holm             0.0e+00               0
```

## 06_targets/families.csv

```
    column  largest difference  one side empty
    rank_a             1.1e-16               0
    rank_b             1.1e-16               0
difference             1.1e-16               0
       low             1.1e-16               0
      high             1.1e-16               0
         p             0.0e+00               0
    p_holm             0.0e+00               0
```

## 06_targets/ranks.csv

```
          column  largest difference  one side empty
        n_fields             0.0e+00               0
n_in_large_cells             0.0e+00               0
     rank_inside             1.1e-16               0
 rank_inside_low             1.1e-16               0
rank_inside_high             1.1e-16               0
              r2             1.8e-15               0
            bias             1.3e-15               0
            rmse             1.3e-15               0
```

## 06_targets/shuffle_flags.csv

```
          column  largest difference  one side empty
        n_fields             0.0e+00               0
n_in_large_cells             0.0e+00               0
     rank_inside             1.1e-16               0
 rank_inside_low             1.1e-16               0
rank_inside_high             1.1e-16               0
              r2             8.9e-16               0
            bias             4.2e-16               0
            rmse             4.4e-16               0
      rank_limit             0.0e+00               0
            flag             0.0e+00               0
```

## 06_targets/predictions.parquet

```
column  largest difference  one side empty
     y             0.0e+00               0
     p             6.7e-15               0
```

## 07_foundation_models/coverage.csv

```
       column  largest difference  one side empty
       fields             0.0e+00               0
with_a_vector             0.0e+00               0
       counts             0.0e+00               0
```

## 07_foundation_models/metrics.csv

```
              column  largest difference  one side empty
                rmse             8.9e-16              54
                bias             9.0e-16              54
                  r2             2.0e-16              54
                   s             0.0e+00              54
          r2_between             4.0e-16              54
           r2_inside             4.0e-16              54
        part_between             2.0e-16              54
         part_inside             4.0e-16              54
            n_fields             0.0e+00              54
             n_cells             0.0e+00              54
share_in_large_cells             0.0e+00              54
         rank_inside             0.0e+00              54
          weakest_20             0.0e+00              54
          n_villages             0.0e+00              54
            rmse_low             2.7e-15              54
           rmse_high             2.9e-15              54
              r2_low             3.7e-14              54
             r2_high             2.4e-14              54
               s_low             7.7e-15              54
              s_high             5.6e-15              54
      r2_between_low             2.8e-13              54
     r2_between_high             1.9e-13              54
       r2_inside_low             5.6e-15              54
      r2_inside_high             4.0e-15              54
    part_between_low             2.8e-14              54
   part_between_high             2.8e-14              54
     part_inside_low             3.9e-15              54
    part_inside_high             4.4e-15              54
     rank_inside_low             1.1e-16              54
    rank_inside_high             1.7e-16              54
```

## 07_foundation_models/paired.csv

```
                  column  largest difference  one side empty
                n_fields             0.0e+00               0
         rmse_difference             1.6e-15               0
                rmse_low             2.6e-15               0
               rmse_high             2.9e-15               0
                  rmse_p             0.0e+00               0
           r2_difference             1.9e-15               0
                  r2_low             3.1e-15               0
                 r2_high             2.9e-15               0
                    r2_p             0.0e+00               0
  rank_inside_difference             1.7e-16               0
         rank_inside_low             1.1e-16               0
        rank_inside_high             2.2e-16               0
           rank_inside_p             0.0e+00               0
     rmse_change_percent             1.0e-13               0
 rmse_change_percent_low             1.7e-13               0
rmse_change_percent_high             1.9e-13               0
             rmse_p_holm             0.0e+00               0
               r2_p_holm             0.0e+00               0
      rank_inside_p_holm             0.0e+00               0
```

## 07_foundation_models/shuffle_flags.csv

```
     column  largest difference  one side empty
   n_fields             0.0e+00              27
         r2             2.0e-16              27
rank_inside             0.0e+00              27
   r2_limit             0.0e+00              27
 rank_limit             0.0e+00              27
       flag             0.0e+00              27
```

## 07_foundation_models/with_a_vector.csv

```
              column  largest difference  one side empty
                rmse             0.0e+00               0
                bias             0.0e+00               0
                  r2             1.1e-16               0
                   s             0.0e+00               0
          r2_between             0.0e+00               0
           r2_inside             0.0e+00               0
        part_between             0.0e+00               0
         part_inside             0.0e+00               0
            n_fields             0.0e+00               0
             n_cells             0.0e+00               0
share_in_large_cells             0.0e+00               0
         rank_inside             0.0e+00               0
          weakest_20             0.0e+00               0
          n_villages             0.0e+00               0
            rmse_low             1.8e-15               0
           rmse_high             8.9e-16               0
              r2_low             1.2e-14               0
             r2_high             4.2e-15               0
               s_low             6.6e-15               0
              s_high             1.2e-14               0
      r2_between_low             6.6e-14               0
     r2_between_high             1.2e-14               0
       r2_inside_low             3.3e-15               0
      r2_inside_high             1.8e-15               0
    part_between_low             1.8e-14               0
   part_between_high             2.5e-14               0
     part_inside_low             9.0e-16               0
    part_inside_high             1.6e-15               0
     rank_inside_low             1.1e-16               0
    rank_inside_high             1.1e-16               0
```

## 07_foundation_models/predictions.parquet

```
column  largest difference  one side empty
     y             0.0e+00          147720
     p             6.7e-15          147720
```

## 07b_extra_inputs/metrics.csv

```
              column  largest difference  one side empty
                rmse             4.4e-16               0
                bias             6.0e-16               0
                  r2             2.2e-16               0
                   s             0.0e+00               0
          r2_between             3.3e-16               0
           r2_inside             2.2e-16               0
        part_between             1.1e-16               0
         part_inside             1.0e-16               0
            n_fields             0.0e+00               0
             n_cells             0.0e+00               0
share_in_large_cells             0.0e+00               0
         rank_inside             0.0e+00               0
          weakest_20             0.0e+00               0
          n_villages             0.0e+00               0
            rmse_low             2.4e-15               0
           rmse_high             2.9e-15               0
              r2_low             2.4e-14               0
             r2_high             2.3e-14               0
               s_low             7.7e-15               0
              s_high             3.6e-15               0
      r2_between_low             9.4e-14               0
     r2_between_high             3.9e-14               0
       r2_inside_low             3.0e-15               0
      r2_inside_high             4.0e-15               0
    part_between_low             2.0e-14               0
   part_between_high             2.6e-14               0
     part_inside_low             3.9e-15               0
    part_inside_high             4.4e-15               0
     rank_inside_low             1.1e-16               0
    rank_inside_high             1.7e-16               0
```

## 07b_extra_inputs/paired.csv

```
                  column  largest difference  one side empty
                n_fields             0.0e+00               0
         rmse_difference             3.4e-15               0
                rmse_low             9.0e-16               0
               rmse_high             8.0e-16               0
                  rmse_p             0.0e+00               0
           r2_difference             3.6e-15               0
                  r2_low             5.0e-16               0
                 r2_high             8.0e-16               0
                    r2_p             0.0e+00               0
  rank_inside_difference             0.0e+00               0
         rank_inside_low             1.0e-16               0
        rank_inside_high             1.0e-16               0
           rank_inside_p             0.0e+00               0
     rmse_change_percent             2.2e-13               0
 rmse_change_percent_low             5.7e-14               0
rmse_change_percent_high             8.9e-14               0
             rmse_p_holm             0.0e+00               0
               r2_p_holm             0.0e+00               0
      rank_inside_p_holm             0.0e+00               0
```

## 07b_extra_inputs/shuffle_flags.csv

```
     column  largest difference  one side empty
   n_fields             0.0e+00               0
         r2             2.0e-16               0
rank_inside             0.0e+00               0
   r2_limit             0.0e+00               0
 rank_limit             0.0e+00               0
       flag             0.0e+00               0
```

## 07b_extra_inputs/predictions.parquet

```
column  largest difference  one side empty
     y             0.0e+00               0
     p             6.7e-15               0
```

## 08_why/ceiling.csv

```
          column  largest difference  one side empty
          fields             0.0e+00               0
        villages             0.0e+00               0
               r             0.0e+00               0
     reliability             0.0e+00               0
           r_low             0.0e+00               0
          r_high             0.0e+00               0
 reliability_low             0.0e+00               0
reliability_high             0.0e+00               0
              r2             1.9e-16               0
           share             2.2e-16               0
          r2_low             3.1e-16               0
         r2_high             1.9e-16               0
       share_low             4.0e-16               0
      share_high             3.9e-16               0
```

## 08_why/pairs.csv

```
    column  largest difference  one side empty
difference             1.1e-16               0
       low             1.1e-16               0
      high             1.1e-16               0
         p             0.0e+00               0
    p_holm             0.0e+00               0
```

## 08_why/shuffle_flags.csv

```
              column  largest difference  one side empty
              fields             0.0e+00               0
fields_in_cells_of_3             0.0e+00               0
                true             1.1e-16               0
            true_low             1.0e-16               0
           true_high             9.7e-17               0
               wrong             0.0e+00               0
           wrong_low             0.0e+00               0
          wrong_high             1.1e-16               0
             shuffle             2.6e-19               0
         shuffle_low             0.0e+00               0
        shuffle_high             0.0e+00               0
          rank_limit             0.0e+00               0
                flag             0.0e+00               0
```

## 08_why/wrong_year.csv

```
              column  largest difference  one side empty
              fields             0.0e+00               0
fields_in_cells_of_3             0.0e+00               0
                true             1.1e-16               0
            true_low             0.0e+00               0
           true_high             1.1e-16               0
               wrong             0.0e+00               0
           wrong_low             9.7e-17               0
          wrong_high             1.1e-16               0
             shuffle             0.0e+00               0
         shuffle_low             0.0e+00               0
        shuffle_high             1.0e-16               0
```

## 08_why/predictions.parquet

```
      column  largest difference  one side empty
           y             0.0e+00               0
      p_true             0.0e+00               0
     p_wrong             0.0e+00               0
p_shuffle_01             0.0e+00               0
p_shuffle_02             0.0e+00               0
p_shuffle_03             0.0e+00               0
p_shuffle_04             0.0e+00               0
p_shuffle_05             0.0e+00               0
p_shuffle_06             0.0e+00               0
p_shuffle_07             0.0e+00               0
p_shuffle_08             0.0e+00               0
p_shuffle_09             0.0e+00               0
p_shuffle_10             0.0e+00               0
p_shuffle_11             0.0e+00               0
p_shuffle_12             0.0e+00               0
p_shuffle_13             0.0e+00               0
p_shuffle_14             0.0e+00               0
p_shuffle_15             0.0e+00               0
p_shuffle_16             0.0e+00               0
p_shuffle_17             0.0e+00               0
p_shuffle_18             0.0e+00               0
p_shuffle_19             0.0e+00               0
p_shuffle_20             0.0e+00               0
```

## 09_use/against_controls.csv

```
             column  largest difference  one side empty
              found             0.0e+00               0
 best_control_found             0.0e+00               0
         difference             0.0e+00               0
                low             0.0e+00               0
               high             0.0e+00               0
                  p             0.0e+00               0
smallest_difference             0.0e+00               0
           controls             0.0e+00               0
             p_holm             0.0e+00               0
beats_every_control             0.0e+00               0
```

## 09_use/kshot.csv

```
       column  largest difference  one side empty
     villages             0.0e+00               0
        cells             0.0e+00               0
scored_fields             0.0e+00               0
         rmse             1.1e-15               0
     rmse_low             6.7e-16               0
    rmse_high             1.3e-15               0
```

## 09_use/kshot_pairs.csv

```
       column  largest difference  one side empty
     villages             0.0e+00               0
        cells             0.0e+00               0
scored_fields             0.0e+00               0
   difference             5.0e-16               0
          low             9.0e-16               0
         high             5.0e-16               0
            p             0.0e+00               0
       p_holm             0.0e+00               0
```

## 09_use/visit_pairs.csv

```
    column  largest difference  one side empty
difference             0.0e+00               0
       low             0.0e+00               0
      high             0.0e+00               0
         p             0.0e+00               0
    p_holm             0.0e+00               0
```

## 09_use/visits.csv

```
column  largest difference  one side empty
 found             0.0e+00               0
   low             0.0e+00               0
  high             0.0e+00               0
chance             0.0e+00               0
```
