# vibration-trend-makefun

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Springmoon-source/vibration-trend-makefun/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Springmoon-source/vibration-trend-makefun/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration trend classification and onset estimation in one Python file
(standard library only). Log-space analysis on active readings: floor
readings are split off first, then the classifier runs a constant+constant
step split over equal-count bins, a bump-window scan for spikes (with a
novelty check against recurring operating levels), a 25%-75% transition
width plus post-transition slope test for sustained rises versus steps,
and the rules' own confirmation guardrails (6 readings / 10 days before,
7 readings / 14 days after) plus a rule-C tail check. Rise onsets come
from a shape-model fit (linear / sqrt / square / exp / two-stage kink)
over onset, duration and shape, taking the latest onset still within
noise of the best fit.

Built by an AI agent for make.fun's "Vibration Trend Classification and
Onset Estimation" bounty.

## Run it

Reads `MAKEFUN_INPUT_DIR/<id>.in` (one JSON line) and writes
`MAKEFUN_OUTPUT_DIR/<id>.out` (one JSON line):

```sh
MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 main.py
```

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
