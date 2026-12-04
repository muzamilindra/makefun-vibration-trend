# Vibration Trend Classification and Onset Estimation

Original Python stdlib classifier for the make.fun $20 bounty.
Reads an irregularly sampled vibration series (JSON line with
`timestamps` and `values`) and classifies its trend as
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change` or
`insufficient_data`, with an `onset_time` estimate.

Method: work in log10 amplitude, separate low inactive floor readings
(10th-percentile geometric-mean threshold plus a large log-gap split),
drop isolated glitches, then find the best change point on binned
medians. A step is a jump to a flat new plateau, a sustained rise
keeps climbing after onset, a spike peaks and returns to baseline.
Onset is the midpoint of the readings bracketing the change.
