# Jupiter Mass Estimator

First draft of a Scientific Python command-line workflow for estimating Jupiter's mass from moon tracking data.

The script reads a CSV of Jupiter moon astrometry, fits projected sinusoidal orbit models, converts angular separations into physical orbital radii, applies Kepler's Third Law, and saves analysis plots plus summary tables.

## Status

This is the first draft of the project. The next update will explore replacing the current curve-fitting workflow with CNN-based moon position detection and tracking.

## Features

- Cleans and validates Jupiter moon RA/Dec tracking data.
- Fits projected moon orbits from `dRA` and `dDec` measurements.
- Estimates Jupiter's mass from each moon and from a combined Monte Carlo simulation.
- Saves presentation-ready plots, including projected orbits, sine fits, Kepler's Third Law, and mass comparisons.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python3 Jupiter_Mass_PythonScript.py jupiter_tracking.csv
```

Useful options:

```bash
python3 Jupiter_Mass_PythonScript.py jupiter_tracking.csv \
  --distance-au 5.2 \
  --distance-std-au 0.5 \
  --distance-model normal \
  --error-percent 5 \
  --output-dir jupiter_mass_outputs
```

## Expected Input

The CSV should include a time column, defaulting to:

- `Decimal Day (UT)`

For each moon, provide either relative offsets:

- `Moon1 (dRA)`
- `Moon1 (dDec)`

or absolute positions so the script can derive offsets:

- `Jupiter (RA)`
- `Jupiter (Dec)`
- `Moon1 (RA)`
- `Moon1 (Dec)`

The same naming pattern works for `Moon2`, `Moon3`, and `Moon4`.

## Outputs

By default, the script creates:

- `fit_summary.csv`
- `monte_carlo_mass_samples.csv`
- `sky_coordinates.png`
- `relative_orbits.png`
- `relative_orbits_true_scale.png`
- `relative_orbits_by_moon.png`
- `sine_fits.png`
- `monte_carlo_results.png`
- `mass_comparison.png`
- `kepler_third_law.png`

