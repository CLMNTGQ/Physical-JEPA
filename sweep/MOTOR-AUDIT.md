# Historical motor lookup · cross-study sensitivity check

26 December 2026 · Post hoc engineering diagnostic · [Index check in Démiurge](https://github.com/CLMNTGQ/Demiurge/blob/main/FRICTION-INDEX.md)

## Plan recorded before the two-tile rerun

The two historical studies use the same free-base model, original BAM pin and 5 ms integration step. Test whether the friction-row mismatch affects the two-tile trajectories as well. Use the first and last exposed evaluation families (320 and 351), both launch draws, middle payload (67.5 g), the first and last archived tiles and both historical prefixes. Continue each prefix without changing the command for 400 ms. Require exact agreement at float32 precision with the original 1,200 ms packets, endpoints and minimum alignment. Count discrepancies of the joint-index lookup against projected friction torques at every walking update. Check that grouping rows by velocity coordinate reproduces those generalized forces.

As an engineering sensitivity only, run the same initial conditions with the DOF selector from reset onward. Preserve all original schedules and assets. Report how many archived packets and endpoints change, terminal XY distance in mm and alignment. No new family, score adjustment or reinterpretation of earlier endpoints as corrected trajectories. The sample can demonstrate a discrepancy. It cannot estimate a population effect or say which policy would win after a full rebuild.

## Result

Both repositories reproduced the [same table](motor_audit.csv). The original controller matched all 16 historical endpoints, sensor packets and minimum alignments. Across 5,120 motor updates during these walks, at least one friction component differed from the generalized force projection at every update. The DOF lookup matched the projection within 1e-12 N m. Using that lookup from reset changed 16 of 16 packets and endpoints. The terminal displacement between versions ranged from **1.73 to 30.89 mm**. A change between simulators is not an estimate of error relative to a physical robot.

These checks include neither every tile nor every switch. All forecast and decision results from the earlier bank describe the original simulator version only. The physical response, ordering of models and value of information require a new, internally consistent data version for any claim under the repaired dynamics. Do not mix corrected targets with original source walks, cached sensor windows, policies fitted on the previous bank or old calibration results.

## Reproduce

Use the repository's original pinned robot, BAM and velstand assets. This script uses no files from a sibling checkout. From the repository root, set ASSETS to the original asset directory and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python sweep/motor_audit.py --assets "$ASSETS" --out /tmp/motor-audit.csv
cmp sweep/motor_audit.csv /tmp/motor-audit.csv
```

The check evaluates DOF rows by multiplying the transpose of the constraint Jacobian by their force vector. The isolated adapter changes only the selector during the pinned BAM update and restores the original joint identifiers immediately afterward. Neither the unmodified reference nor the external assets are rewritten.
