# TT Tracker

Track table tennis with one camera and a laptop. Watch the ball trail, see where shots land, and review each rally in a local dashboard. Uses OpenCV and NumPy on the CPU. No account, GPU, or cloud service required.

## First run

Use Python 3.10+ with a desktop build of OpenCV. From the repository root on macOS or Linux, run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --demo --dashboard
```

On Windows, use `py -m venv .venv` and replace `.venv/bin/python` with `.venv\Scripts\python.exe`.

The 10-second demo runs the detector on synthetic video and opens the live dashboard and final recap. Add `--loop` for a longer preview. Press **Q** in the video window to finish.

## Play

On a Mac with the environment set up, double-click **Play TT.command**. Or run

```bash
.venv/bin/python main.py --dashboard
```

1. Put the camera beside the middle of a long edge, roughly 1.5–2 m above the floor. Aim slightly down. Keep the long edges running left to right. Leave room beyond both ends for the paddles and above the net for high shots.
2. Check the live preview. Choose **O** for orange or **W** for white. Use a contrasting background, even light and a steady mount. For fast shots, try `--fps 60` on a supported camera.
3. Check the mint outline and white net line. The app suggests blue or green tables and can reuse saved corners. If the camera moved, press **A** to search again or click the four tabletop corners in any order. The first click freezes the preview. **U** undoes a click and **R** returns to live framing.
4. Press **Enter** to confirm. Play a few test shots and watch the trail. If the overlay misses the table, press **C** to redo setup. Use **R** in the playing window to clear the warm-up stats.

**Space** pauses or resumes. **Q** or **Esc** finishes. The terminal prints the report path. The dashboard runs on this computer only. Reports in `reports/` contain stats and placements, with no camera frames. Recording video is opt-in.

### Reading the stats

- **Lock / coast / search** indicates a measured ball, a prediction during a brief gap, or no track. Only accepted measurements count toward events. Motion bars show changes in each half of the frame, including background movement.
- **Shots** are estimated from sustained reversals along the table. If the incoming path is missing at the start of a rally, sustained outbound travel from an outer quarter can count as an inferred opener. The recap shows how many were inferred. These counts do not determine points, winners or legal serves.
- **Rallies** end after a tracking gap or a stationary ball. Best and average use completed rallies. The last rally closes when you quit. Recalibration closes the active rally and retains totals.
- **Speed** uses measured displacement over time and the apparent diameter of a 40 mm ball. Peak uses a rolling median. The video uses km/h and the dashboard switches between km/h and m/s. JSON and CSV use m/s.
- **Landing map** estimates contacts from the bottom of the ball at a downward-to-upward turn. Mint and coral indicate the landing half. Short is within 45 cm of the net, mid is 45–95 cm and long is farther away.
- **Rally CSV** downloads the displayed history. Live stats include the latest 20 rallies and 100 landings. The standalone HTML recap includes the full session.

A single camera misses motion toward or away from the lens. Ball blur, occlusion, similar-colored clothing and low frame rates can distort speeds or cause missed and extra events. Small camera roll is compensated. End-on and overhead views are unsupported. Treat placement and speed as practice estimates.

## Options

```bash
.venv/bin/python main.py --source 1 --fps 60 --dashboard
.venv/bin/python main.py --source match.mp4 --record annotated.mp4
.venv/bin/python main.py --demo --no-display --report reports/demo.html
```

| Flag | Effect |
|---|---|
| `--source N_OR_PATH` | Camera index (default 0) or a video file |
| `--dashboard` | Open live stats on a free local port and the recap on exit |
| `--web PORT` | Serve video and stats at `http://127.0.0.1:PORT/` and JSON at `/stats.json` |
| `--demo` | Use a generated orange-ball match with known corners |
| `--ball-color orange\|white` | Initial ball color |
| `--calibration PATH` | Read and save a setup profile (default `calibration.json`). Use separate paths for different cameras |
| `--table-corners "x1,y1,x2,y2,x3,y3,x4,y4"` | Skip setup. Supply source pixels in order from far left to far right, near right, near left |
| `--width W --height H --fps N` | Request camera settings. Actual support varies by device |
| `--loop` | Repeat a file or demo and accumulate stats |
| `--record PATH.mp4` | Write annotated video |
| `--report PATH.html` | Set the recap destination, also enables reports in headless batch mode |
| `--no-display` | Skip OpenCV windows. Uses saved or supplied corners, otherwise a rough estimate |

The interactive setup remembers the last confirmed corners, source, resolution and ball color. Use a separate calibration path for a video if you want to retain the camera profile. Older profiles have no source or resolution metadata. Verify their alignment visually.

## Development

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tools/make_synthetic_video.py --out tools/sim.mp4 --frames 600
.venv/bin/python tools/evaluate.py
.venv/bin/python main.py --source tools/sim.mp4 --no-display --ball-color orange \
  --table-corners "180,420,1100,420,1180,500,100,500" --report reports/sim.html
```

The evaluator checks timing and side against synthetic labels within eight frames at the default 1280×720. Position coverage includes predicted frames. Synthetic clips exercise the pipeline under controlled conditions and cannot measure accuracy in your room.

`main.py` owns capture and playback. In `tt_tracker/`, `calibration.py` handles setup and table geometry, `detector.py` and `tracker.py` select and track the ball, and `events.py` computes the stats. Tune thresholds in `config.py`. Video annotations live in `overlay.py`. Live and offline views share `dashboard.html` through `web.py`.

## License

MIT — see [LICENSE](LICENSE).
