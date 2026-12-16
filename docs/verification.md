# Release verification

Use the GitHub Actions runs attached to the commit you plan to deploy. The benchmark and data-integrity workflows have separate results. Every published measurement should record the checkout and machine that produced it.

| Check | Evidence and scope |
| --- | --- |
| Core pipeline | Linux runs the pinned environment on Python 3.11 and 3.12. The suite exercises timing, detection scheduling, propagation, quality scoring, energy interval arithmetic, campaign pairing and incomplete runs. Headless Chrome opens both monitors and checks the recorded frame and telemetry. |
| Package | CI installs the wheel in a fresh environment and checks the three-run comparison outside the checkout. The checkout also previews all 24 matrix runs. It verifies both monitor resources. Compatibility jobs exercise Python 3.10 and 3.13 on Linux and the pinned CPU setup on macOS. |
| Detector | On Linux CPU, CI downloads published MobileNet and ResNet weights, verifies checkpoint identity and executes native inference. A generated 11-label state dictionary checks strict loading and VisDrone class IDs. It compares frame records with the model output and independently rescores saved predictions. |
| Dataset | Changes to ingestion or configuration trigger a download of the official validation ZIP. CI verifies its SHA-256, decodes the frames, reconciles the extraction receipt and checks every configured frame window. |
| Dependencies | CI compares every package/version pair in the Linux CUDA lock against a fresh pip resolver report. It checks the locked public Python package versions against PyPI's published advisory records and fails on an active record or an incomplete query. This check covers the Python package advisory database. The host image and driver have their own patch life cycles. |
| Code and reproducibility | Ruff checks all Python files and runs security rules on shipped Python code and scripts. Bash parses the setup scripts. Coverage reports list exercised and missed lines and branches per package module. The five-policy fixture validates, replays and rescores run bundles. |

## Reproduce a release check

```bash
make verify
make plan
python3 scripts/check_lock.py requirements/gpu.txt
```

To run the real-model smoke test locally in a compatible CPU TorchVision environment, set `BLINK_TEST_TORCHVISION=1` and run `python -m pytest -q tests/test_torchvision_smoke.py`. Set `BLINK_TEST_BROWSER` to a Chrome executable for the browser tests. The benchmark workflow records separate results for these checks.

## Qualify the experiment machine

Use a clean checkout on the target Linux NVIDIA VM. The research lock uses PyTorch 2.13.0 and TorchVision 0.28.0 with the CUDA 12.6 wheels. Record the target driver and GPU with the qualification bundle. Builds from different locks or commits must be qualified separately.

Run `make setup-gpu`, `make download-val` and `make qualify` before the development comparison. Review the device identity, scored frame count, positive CUDA timings, and energy method. The comparison can report a savings percentage only from compatible, attributable measurements. Real-time latency, GPU joules per input frame and detection quality on VisDrone come from the target runs. The [reproduction guide](reproduction.md) gives the commands and output locations.
