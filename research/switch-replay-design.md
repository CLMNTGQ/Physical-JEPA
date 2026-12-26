# Recovering observations after an action switch

23 December 2026 · Development replay design before collecting new sensor windows. [Starting state](https://github.com/CLMNTGQ/Physical-JEPA/commit/8a14d102ce4bd663d8b7d57ea97099b066724d8b)

The archive contains positions, minimum trunk alignment and pre-switch packets for 16 sequences per start, but the verified full sensor streams cover constant commands only. An endpoint does not determine an inertial trace. Replay the historical two-tile experiment with the same controller, resets, loads, tiles and state restoration. Collect the missing observations after the fork for all 32 exposed families (320–351). No held-out family, physical trial or Démiurge outcome will be added.

Use the original 50 Hz policy clock. Record gyro, acceleration and fourteen relative joint positions after ticks 70 and 80 following a 60-tick prefix (6 or 2) and a 20-tick continuation (0–7). Keep both launch draws and all three loads and twelve tiles. Verify each prefix against all six 5 Hz observations and its three-sample packet. Require bit-exact equality at float32 for each archived terminal XY and minimum alignment. Require the two unchanged-command suffixes to match the verified constant histories. Reject missing or nonfinite rows. Check a reverse-order replay on the first family and the last. Compute hashes in canonical family order.

Time one development family before expanding. Stop on any mismatch. This is a feasibility and integrity check, independent of forecast accuracy. Use paired future observations for fitting only outside the held family block and load. A forecast may use only source histories on other combinations. A separate design specifies forecast hypotheses and comparison rules before scoring.
