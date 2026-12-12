# FlyScope presentation

Open [the site](../presentation/index.html) locally or run
`python3 -m http.server 8765 --bind 127.0.0.1 --directory presentation`
from the repository root and visit http://127.0.0.1:8765/. Run
`python3 scripts/package_presentation.py` to make outputs/FlyScope.html.
Copy that single file to the presentation computer and open it in a browser.
Only the external paper and license links require network access.

## A 45-second walkthrough

1. Enter fullscreen with F. Point out the fixed head, exposed antennae, microscope and air-supported ball. The rig is an AI-generated interpretation of the walking assay in Figure 6. The airflow and scan light illustrate the setup. Neither animation measures movement or fluorescence.
2. Play at 0.1×. The 1.76 seconds of sampled time last about 18 seconds. Blue particles indicate control airflow. Orange indicates apple cider vinegar. The full odor pulse lasted three seconds and continues beyond this excerpt.
3. Pause with Space or the playback button. Click odor onset or use the left and right arrows to step through the 13 timestamps. The cursor interpolates between samples. Compare the dip and late increase in the recording with the sustained model rise. The vertical scales have different physical units.
4. Select Fly 2, then Fly 1. Discuss individual variation and why averaging three flies can conceal it. Press R to reset the clock. Methods explains the sample sizes and sources.

## Provenance and limits

Recorded values in presentation/traces.js come from [the extracted data](../data/README.md), Figure 5 of [Aragon et al. (2022)](https://elifesciences.org/articles/69094#fig5), CC BY 4.0. The illustrated treadmill belongs to a separate experiment. The recorded traces cannot establish whether a fly turned or walked.

The mean, timestamps and filtered model trace are a static snapshot of the appendix in outputs/layer5/sweep/report.json. See [Layer 5](hypotheses.md) for the 150-neuron synthetic model, 12 batches of five trials, scoring and limitations. Values are independent of the later 100-seed response summary. Playback runs in the browser with no data collection or live HPC connection.
