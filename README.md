# Combine tracking vs pass-rush get-off (NFL Big Data Bowl 2027)

Question: for pass rushers, does Combine movement tracking add information beyond the stopwatch, size and draft slot when predicting NFL get-off time?
Result: tracking matches the stopwatch (40-yard time correlation 0.935) but adds no measurable predictive gain (n=103, 95% interval for the gain includes zero).

- Writeup: [docs/WRITEUP.md](docs/WRITEUP.md)
- Analysis: [notebooks/analysis_v2.py](notebooks/analysis_v2.py) (percent-format; `.ipynb` next to it)
- `tools/make_synth.py` makes SYNTHETIC stand-in files to debug the code offline. Its numbers are never used.
- Data licence: competition data, CC BY-NC 4.0, not included here.
