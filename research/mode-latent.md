# What can be read from the frozen source representation?

29 December 2026 · [Diagnostic design](mode-latent-design.md) · [Forecasts](mode-transfer.md)

**No tested property is more accessible to JEPA than to every simpler representation on both blocks.** The correlations below describe a linear reader fitted on labeled development families. They cannot establish that the predictor uses these quantities.

| Held-block R², mean over initializations | Raw histories | Random encoder | Fixed teacher learner | Difference-loss JEPA |
| --- | ---: | ---: | ---: | ---: |
| Mass | .927 / .912 | .956 / .952 | .904 / .898 | .925 / .920 |
| Stiffness | .907 / .911 | .949 / .954 | .889 / .900 | .916 / .923 |
| Relaxation time | .550 / .568 | .848 / .852 | .729 / .725 | .790 / .783 |
| Slowest frequency near rest | .955 / .956 | .990 / .990 | .976 / .978 | .983 / .985 |

Each cell gives block 1 then block 2. The same standardized ridge solver reads four histories per material or their codes. Random features improve linear accessibility over raw histories on these tasks. Feature dimensions differ. Raw histories give balanced accuracy 1.000 on mobility and sampled threshold engagement. All four representations reach 1.000 on engagement. One paired label shuffle gives JEPA .533 and .662 on engagement, so this null is weak for that label. No significance inference follows. [All probes and shuffled labels](../mode_test/latent_results/probes.csv)

## Does changing the evidence help prediction?

Replacing the locked histories with their mobile counterparts changes the forecast. The resulting signed shift is worse than predicting zero change in both blocks, for either threshold state. Replacing threshold-off histories with threshold-on histories, with the link fixed, does reduce error relative to zero and the fixed teacher in both blocks at all five settings. [Source swaps](../mode_test/latent_results/swaps.csv) include self and full replacements and diagnostic partial swaps that may be physically inconsistent. Group by source **and** donor, average squared error over seeds, then take the square root.

An [exploratory comparison](../mode_test/threshold.csv) recomputed the same threshold shifts for all frozen controls after reading these diagnostics. With the nominal mobile link, JEPA and kernel RMSE were 0.4828 and 0.4826 mm, with opposite rankings across blocks. JEPA also loses to the kernel without a link and with a locked link. A useful response to the threshold exists, but superiority over simple methods remains unproven. No further fitting followed this observation.
