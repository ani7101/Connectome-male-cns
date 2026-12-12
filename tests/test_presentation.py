"""Check the bundled simulation snapshot and the standalone presentation."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_condition_traces():
    source = (ROOT / "presentation/conditions.js").read_text()
    data = json.loads(source.removeprefix("const conditions = ").strip().removesuffix(";"))
    assert (data["n"], data["onset_ms"], data["bin_ms"]) == (100, 250, 50)
    expected = {
        "vinegar": {"stimulus": 1.89252526},
        "looming_threat": {"stimulus": 2.81833333},
        "female_fly": {"stimulus": 3.14833339, "visual": 2.45166667, "arousal": .705},
    }
    assert data["tasks"].keys() == expected.keys()
    for task, arms in data["tasks"].items():
        assert set(arms) == set(expected[task]) | {"blank"}
        for key, trace in arms.items():
            assert len(trace) == 20 and np.isfinite(trace).all()
            assert min(trace) >= 10 and max(trace) <= 20  # Fixed shared axes.
            assert trace[:5] == arms["blank"][:5]
            if key != "blank":
                change = np.mean(np.subtract(trace, arms["blank"])[5:])
                np.testing.assert_allclose(change, expected[task][key], atol=1e-6)


def test_offline_presentation(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "package_presentation.py"
    script.write_bytes((ROOT / "scripts" / script.name).read_bytes())
    (tmp_path / "presentation").symlink_to(ROOT / "presentation", target_is_directory=True)
    subprocess.run([sys.executable, str(script)], check=True)
    html = (tmp_path / "outputs/FlyScope.html").read_text()
    assert html.count("data:image/png;base64,") == 2
    assert '<script src=' not in html and '<link rel="stylesheet"' not in html
    for name in ("traces", "conditions", "paired", "demo"):
        assert (ROOT / f"presentation/{name}.js").read_text() in html


def test_playback_guards_against_frame_timestamp_and_space_regressions():
    """Static guards for two playback bugs verified in headless Chromium.

    1. requestAnimationFrame passes the frame start time, which can precede the
       performance.now() taken on Play. A negative first step pushed time below
       the trace start, the paired views indexed bin -1 and threw, freezing play.
    2. Deferring Space to a :focus-visible button re-clicked the active tab,
       which stops and resets playback.
    """
    demo = (ROOT / "presentation/demo.js").read_text()
    paired = (ROOT / "presentation/paired.js").read_text()
    assert "Math.max(0,now-previous)" in demo and "Math.max(start," in demo
    assert "Math.max(0,Math.min(data.blank.length-1" in paired
    assert 'matches(":focus-visible"))return' not in demo and 'addEventListener("keyup"' in demo
