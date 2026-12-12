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

## Demonstrating paired controls

The top navigation switches between **Fly recordings** (the original imaging comparison) and three synthetic experiments. Select an experiment, click **0 s** to jump to onset, then play. Switching experiments resets playback. Switching conditions preserves the current time. Pause after onset and switch to **Blank** to remove the input while retaining the last selected stimulus curve for comparison.

| Experiment | Blank | Input after onset | Mean change vs. blank |
|---|---|---|---:|
| Vinegar | Control air | Constant olfactory drive, amplitude 5 | +1.89 Hz |
| Looming threat | Empty screen | LPLC2 ramp from 30% toward full amplitude 8.5 | +2.82 Hz |
| Courtship, both cues | Empty screen, no arousal drive | LC10a 6.5 and pC1 3 | +3.15 Hz |
| Courtship, visual only | Same blank | LC10a 6.5 | +2.45 Hz |
| Courtship, arousal only | Same blank | pC1 3, no target | +0.71 Hz |

The teal dashed curve is the matched blank. The violet curve is the selected test condition. The two numbers above the plot follow the current 50 ms bin. The bottom number summarizes all 15 post-onset bins. The blank button changes the displayed scene and leaves this contrast intact. Each chart shares a fixed 10–20 Hz scale. No additional biological recordings are implied by the new views.

For a live comparison, freeze the courtship replay halfway through. Switch between **Both cues**, **Visual only**, **Arousal only** and **Blank**. The moving silhouette represents a visual cue, so it disappears under arousal alone. The male stays in place because these simulations predict neural rates without a movement model. The stimulus geometry is illustrative. The simulator receives direct drive to the registered populations.

## Regenerating model data

Run `python3 scripts/export_conditions.py` followed by `python3 scripts/package_presentation.py`. The export uses the same 150-neuron synthetic graph, base seed 0, registered readouts and deterministic trial seeds as the 100-seed intact sweep. Each simulation runs for one second, with 250 ms of baseline. The two exploratory courtship conditions reuse the same seeds as both cues. The exporter checks exact blank agreement across these arms and requires every simulation to pass the activity guard. It computes mean spike counts over readout neurons per bin, converts to Hz and averages over 100 trials. The resulting 500 paired runs comprise 300 standard pairs and 200 exploratory pairs. Conditions sharing a blank are dependent. Treat differences as descriptive. The recorded comparison remains on its own time grid and retains the original fluorescence and filtered-rate units.
