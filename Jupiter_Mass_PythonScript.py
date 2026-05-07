#!/usr/bin/env python3
"""Estimate Jupiter's mass from moon astrometry in a CSV file.

This script ingests sky-coordinate measurements of Jupiter and its moons,
fits projected circular orbit models to the moon offsets, converts angular
semi-major axes to physical radii, and estimates Jupiter's mass with Kepler's
third law.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

_TEMP_ROOT = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(_TEMP_ROOT / "jupiter_mass_matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_TEMP_ROOT / "jupiter_mass_cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import least_squares


LOGGER = logging.getLogger("jupiter_mass")

G_M3_KG_S2 = 6.67430e-11
AU_M = 1.495978707e11
DAY_S = 86_400.0
JUPITER_REFERENCE_MASS_KG = 1.89813e27
DEFAULT_TIME_COLUMN = "Decimal Day (UT)"
DEFAULT_OUTPUT_DIR = "jupiter_mass_outputs"
DEFAULT_PERIOD_GUESSES_DAYS = {
    "Moon1": 1.769,
    "Moon2": 3.551,
    "Moon3": 7.155,
    "Moon4": 16.689,
}
PLOT_DPI = 300

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 15,
        "axes.titlepad": 7,
        "axes.labelpad": 5,
        "lines.linewidth": 1.8,
        "savefig.facecolor": "white",
    }
)


DistanceModel = Literal["fixed", "normal", "circular"]


@dataclass(frozen=True)
class OrbitalFit:
    """Best-fit projected circular orbit for one moon.

    The fitted model is

        dRA(t) = x0 + bx sin(2 pi t / P) + cx cos(2 pi t / P)
        dDec(t) = y0 + by sin(2 pi t / P) + cy cos(2 pi t / P)

    where offsets are measured in degrees and P is measured in days. The
    singular values of [[bx, cx], [by, cy]] are the projected ellipse's
    semi-major and semi-minor axes. For a circular moon orbit viewed at an
    inclination, the projected semi-major axis is the angular orbital radius.
    """

    moon: str
    time_reference_day: float
    period_days: float
    center_dra_deg: float
    center_ddec_deg: float
    dra_sin_deg: float
    dra_cos_deg: float
    ddec_sin_deg: float
    ddec_cos_deg: float
    angular_semimajor_deg: float
    angular_semiminor_deg: float
    axis_ratio: float
    r_squared: float
    rms_residual_arcsec: float
    n_points: int


@dataclass(frozen=True)
class MonteCarloResult:
    """Monte Carlo samples for the mass estimate."""

    distances_au: NDArray[np.float64]
    per_moon_masses_kg: dict[str, NDArray[np.float64]]
    combined_masses_kg: NDArray[np.float64]
    error_percent: float
    distance_model: DistanceModel


def setup_logging(verbose: bool) -> None:
    """Configure deterministic command-line logging."""

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def canonicalize_column_name(column: str) -> str:
    """Return a normalized column name used by the analysis pipeline."""

    name = " ".join(str(column).strip().split())
    moon_match = re.fullmatch(r"Moon\s*(\d+)\s*\((d?RA|d?Dec)\)", name, re.IGNORECASE)
    if moon_match:
        moon_number, component = moon_match.groups()
        component_map = {
            "ra": "RA",
            "dec": "Dec",
            "dra": "dRA",
            "ddec": "dDec",
        }
        return f"Moon{int(moon_number)} ({component_map[component.lower()]})"

    body_match = re.fullmatch(r"Jupiter\s*\((RA|Dec)\)", name, re.IGNORECASE)
    if body_match:
        component = "RA" if body_match.group(1).lower() == "ra" else "Dec"
        return f"Jupiter ({component})"

    plain_body_match = re.fullmatch(r"Jupiter[_\s]+(RA|Dec)", name, re.IGNORECASE)
    if plain_body_match:
        component = "RA" if plain_body_match.group(1).lower() == "ra" else "Dec"
        return f"Jupiter ({component})"

    return name


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize known CSV headers and fail on ambiguous duplicate columns."""

    renamed = df.rename(columns={column: canonicalize_column_name(column) for column in df.columns})
    duplicate_columns = renamed.columns[renamed.columns.duplicated()].tolist()
    if duplicate_columns:
        duplicates = ", ".join(sorted(set(duplicate_columns)))
        raise ValueError(f"Duplicate columns after normalization: {duplicates}")
    return renamed


def moon_column(moon: str, component: str) -> str:
    """Build a canonical column name for a moon and coordinate component."""

    return f"{moon} ({component})"


def detect_moons(df: pd.DataFrame) -> list[str]:
    """Detect moon labels with at least one recognized astrometric column."""

    moon_numbers: set[int] = set()
    for column in df.columns:
        match = re.fullmatch(r"Moon(\d+) \((RA|Dec|dRA|dDec|r|theta)\)", column)
        if match:
            moon_numbers.add(int(match.group(1)))
    return [f"Moon{number}" for number in sorted(moon_numbers)]


def parse_moon_list(raw_moons: str | None, detected_moons: Sequence[str]) -> list[str]:
    """Parse the command-line moon list or use all detected moons."""

    if raw_moons is None or raw_moons.strip().lower() == "all":
        return list(detected_moons)

    moons = [item.strip() for item in raw_moons.split(",") if item.strip()]
    normalized: list[str] = []
    for moon in moons:
        match = re.fullmatch(r"Moon\s*(\d+)", moon, re.IGNORECASE)
        if not match:
            raise ValueError(f"Invalid moon label {moon!r}; expected labels like Moon1,Moon2")
        normalized.append(f"Moon{int(match.group(1))}")
    return normalized


def angular_difference_deg(angle_deg: pd.Series, reference_deg: pd.Series) -> pd.Series:
    """Return wrapped angle difference in degrees in the interval [-180, 180)."""

    difference = (angle_deg - reference_deg + 180.0) % 360.0 - 180.0
    return difference.astype(float)


def cartesian_to_polar(
    x_deg: pd.Series | NDArray[np.float64],
    y_deg: pd.Series | NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert on-sky Cartesian offsets to polar radius and angle.

    The input offsets are angular coordinates in degrees on the local tangent
    plane. The radius is returned in degrees and theta is returned in radians.
    """

    x_array = np.asarray(x_deg, dtype=float)
    y_array = np.asarray(y_deg, dtype=float)
    radius = np.sqrt(x_array**2 + y_array**2)
    theta = np.arctan2(y_array, x_array)
    return radius, theta


def require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise a clear error if one or more DataFrame columns are missing."""

    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError("Missing required CSV column(s): " + ", ".join(missing))


def load_and_clean_data(
    csv_path: Path,
    time_column: str = DEFAULT_TIME_COLUMN,
    apply_ra_cos_dec: bool = True,
) -> pd.DataFrame:
    """Load a CSV, coerce numeric astrometry, and derive moon offsets.

    The mass calculation uses moon offsets relative to Jupiter. If columns such
    as ``Moon1 (dRA)`` and ``Moon1 (dDec)`` are absent, they are derived from
    ``Moon1 (RA)``, ``Moon1 (Dec)``, ``Jupiter (RA)``, and ``Jupiter (Dec)``.
    When deriving dRA, the RA difference is optionally multiplied by
    cos(Jupiter Dec) to convert coordinate separation into tangent-plane
    angular separation.
    """

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")

    df = pd.read_csv(csv_path)
    df = canonicalize_columns(df)
    require_columns(df, [time_column])

    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(how="all").reset_index(drop=True)
    df = df.dropna(subset=[time_column]).reset_index(drop=True)

    detected_moons = detect_moons(df)
    if not detected_moons:
        raise ValueError("No moon columns were detected. Expected columns like 'Moon1 (RA)'.")

    has_jupiter_position = {"Jupiter (RA)", "Jupiter (Dec)"}.issubset(df.columns)
    for moon in detected_moons:
        dra_col = moon_column(moon, "dRA")
        ddec_col = moon_column(moon, "dDec")
        moon_ra_col = moon_column(moon, "RA")
        moon_dec_col = moon_column(moon, "Dec")

        can_derive_offsets = has_jupiter_position and {moon_ra_col, moon_dec_col}.issubset(df.columns)
        if (dra_col not in df.columns or ddec_col not in df.columns) and can_derive_offsets:
            ra_offset = angular_difference_deg(df[moon_ra_col], df["Jupiter (RA)"])
            if apply_ra_cos_dec:
                ra_offset = ra_offset * np.cos(np.deg2rad(df["Jupiter (Dec)"]))
            df[dra_col] = ra_offset
            df[ddec_col] = df[moon_dec_col] - df["Jupiter (Dec)"]
            LOGGER.debug("Derived %s offsets from absolute RA/Dec columns.", moon)

        if dra_col in df.columns and ddec_col in df.columns:
            radius, theta = cartesian_to_polar(df[dra_col], df[ddec_col])
            df[moon_column(moon, "r")] = radius
            df[moon_column(moon, "theta")] = theta

    return df.reset_index(drop=True)


def moon_fit_dataframe(df: pd.DataFrame, moon: str, time_column: str) -> pd.DataFrame:
    """Return finite time, dRA, and dDec rows for one moon."""

    columns = [time_column, moon_column(moon, "dRA"), moon_column(moon, "dDec")]
    require_columns(df, columns)
    moon_df = df[columns].dropna().copy()
    finite_mask = np.isfinite(moon_df.to_numpy(dtype=float)).all(axis=1)
    moon_df = moon_df.loc[finite_mask].sort_values(time_column).reset_index(drop=True)
    return moon_df


def harmonic_design_matrix(time_days: NDArray[np.float64], period_days: float) -> NDArray[np.float64]:
    """Return the linear design matrix [1, sin(omega t), cos(omega t)]."""

    if period_days <= 0.0 or not np.isfinite(period_days):
        raise ValueError("Period must be finite and positive.")
    phase = 2.0 * np.pi * time_days / period_days
    return np.column_stack((np.ones_like(time_days), np.sin(phase), np.cos(phase)))


def solve_harmonic_coefficients(
    time_days: NDArray[np.float64],
    dra_deg: NDArray[np.float64],
    ddec_deg: NDArray[np.float64],
    period_days: float,
) -> tuple[NDArray[np.float64], float]:
    """Solve the best linear orbit coefficients for a fixed period.

    With the period held fixed, the sinusoidal model is linear in the offset,
    sine coefficient, and cosine coefficient for each coordinate. Ordinary
    least squares gives the minimum residual sum of squares for that trial
    period.
    """

    design = harmonic_design_matrix(time_days, period_days)
    dra_coeff, *_ = np.linalg.lstsq(design, dra_deg, rcond=None)
    ddec_coeff, *_ = np.linalg.lstsq(design, ddec_deg, rcond=None)
    dra_residual = design @ dra_coeff - dra_deg
    ddec_residual = design @ ddec_coeff - ddec_deg
    sse = float(np.sum(dra_residual**2) + np.sum(ddec_residual**2))
    params = np.array(
        [
            dra_coeff[0],
            dra_coeff[1],
            dra_coeff[2],
            ddec_coeff[0],
            ddec_coeff[1],
            ddec_coeff[2],
            period_days,
        ],
        dtype=float,
    )
    return params, sse


def predict_offsets_from_params(
    params: Sequence[float],
    time_days: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Predict dRA and dDec offsets in degrees for fitted orbit parameters."""

    x0, bx, cx, y0, by, cy, period = params
    design = harmonic_design_matrix(time_days, float(period))
    dra = design @ np.array([x0, bx, cx], dtype=float)
    ddec = design @ np.array([y0, by, cy], dtype=float)
    return dra, ddec


def orbit_residuals(
    params: Sequence[float],
    time_days: NDArray[np.float64],
    dra_deg: NDArray[np.float64],
    ddec_deg: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return concatenated dRA and dDec residuals for least-squares fitting."""

    predicted_dra, predicted_ddec = predict_offsets_from_params(params, time_days)
    return np.concatenate((predicted_dra - dra_deg, predicted_ddec - ddec_deg))


def top_period_candidates(
    time_days: NDArray[np.float64],
    dra_deg: NDArray[np.float64],
    ddec_deg: NDArray[np.float64],
    min_period_days: float,
    max_period_days: float,
    grid_size: int,
    known_period_days: float | None,
) -> list[float]:
    """Find promising starting periods by scanning a harmonic period grid."""

    periods = np.linspace(min_period_days, max_period_days, grid_size)
    scores = np.empty_like(periods)
    for index, period in enumerate(periods):
        _, scores[index] = solve_harmonic_coefficients(time_days, dra_deg, ddec_deg, float(period))

    candidate_indices = np.argsort(scores)[: min(10, len(scores))]
    candidates = [float(periods[index]) for index in candidate_indices]
    if known_period_days is not None and min_period_days <= known_period_days <= max_period_days:
        candidates.insert(0, float(known_period_days))

    unique_candidates: list[float] = []
    for candidate in candidates:
        if not any(np.isclose(candidate, existing, rtol=0.0, atol=1.0e-6) for existing in unique_candidates):
            unique_candidates.append(candidate)
    return unique_candidates


def fit_single_orbit(
    df: pd.DataFrame,
    moon: str,
    time_column: str,
    min_period_days: float,
    max_period_days: float,
    period_grid_size: int,
) -> OrbitalFit:
    """Fit one moon's projected orbit and return physical fit parameters.

    The fit assumes each moon follows a circular orbit whose projection on the
    sky is an ellipse. A common period is fitted to dRA and dDec simultaneously.
    The projected semi-major axis is extracted from the singular values of the
    two-dimensional sine/cosine coefficient matrix.
    """

    if min_period_days <= 0.0 or max_period_days <= min_period_days:
        raise ValueError("Period bounds must satisfy 0 < min_period < max_period.")
    if period_grid_size < 10:
        raise ValueError("The period grid must contain at least 10 trial periods.")

    moon_df = moon_fit_dataframe(df, moon, time_column)
    if len(moon_df) < 6:
        raise ValueError(f"{moon} has only {len(moon_df)} usable rows; at least 6 are required.")

    time_raw = moon_df[time_column].to_numpy(dtype=float)
    time_reference = float(np.mean(time_raw))
    time_days = time_raw - time_reference
    dra_deg = moon_df[moon_column(moon, "dRA")].to_numpy(dtype=float)
    ddec_deg = moon_df[moon_column(moon, "dDec")].to_numpy(dtype=float)

    known_period = DEFAULT_PERIOD_GUESSES_DAYS.get(moon)
    candidates = top_period_candidates(
        time_days,
        dra_deg,
        ddec_deg,
        min_period_days,
        max_period_days,
        period_grid_size,
        known_period,
    )

    best_params: NDArray[np.float64] | None = None
    best_sse = np.inf
    lower_bounds = np.array([-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, min_period_days])
    upper_bounds = np.array([np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, max_period_days])

    for candidate in candidates:
        initial_params, _ = solve_harmonic_coefficients(time_days, dra_deg, ddec_deg, candidate)
        result = least_squares(
            orbit_residuals,
            x0=initial_params,
            bounds=(lower_bounds, upper_bounds),
            args=(time_days, dra_deg, ddec_deg),
            loss="soft_l1",
            max_nfev=20_000,
        )
        residual = orbit_residuals(result.x, time_days, dra_deg, ddec_deg)
        sse = float(np.sum(residual**2))
        if result.success and sse < best_sse:
            best_sse = sse
            best_params = result.x.astype(float)

    if best_params is None:
        fallback_period = candidates[0]
        best_params, best_sse = solve_harmonic_coefficients(time_days, dra_deg, ddec_deg, fallback_period)
        LOGGER.warning("%s nonlinear fit did not converge; using best grid-period solution.", moon)

    coefficient_matrix = np.array(
        [[best_params[1], best_params[2]], [best_params[4], best_params[5]]],
        dtype=float,
    )
    semiaxes = np.linalg.svd(coefficient_matrix, compute_uv=False)
    angular_semimajor_deg = float(np.max(semiaxes))
    angular_semiminor_deg = float(np.min(semiaxes))
    if angular_semimajor_deg <= 0.0 or not np.isfinite(angular_semimajor_deg):
        raise ValueError(f"{moon} fit produced a non-positive angular semi-major axis.")

    ss_tot = float(np.sum((dra_deg - np.mean(dra_deg)) ** 2) + np.sum((ddec_deg - np.mean(ddec_deg)) ** 2))
    r_squared = np.nan if ss_tot <= 0.0 else 1.0 - best_sse / ss_tot
    rms_residual_arcsec = float(np.sqrt(best_sse / (2.0 * len(moon_df))) * 3600.0)
    axis_ratio = angular_semiminor_deg / angular_semimajor_deg

    return OrbitalFit(
        moon=moon,
        time_reference_day=time_reference,
        period_days=float(best_params[6]),
        center_dra_deg=float(best_params[0]),
        center_ddec_deg=float(best_params[3]),
        dra_sin_deg=float(best_params[1]),
        dra_cos_deg=float(best_params[2]),
        ddec_sin_deg=float(best_params[4]),
        ddec_cos_deg=float(best_params[5]),
        angular_semimajor_deg=angular_semimajor_deg,
        angular_semiminor_deg=angular_semiminor_deg,
        axis_ratio=float(axis_ratio),
        r_squared=float(r_squared),
        rms_residual_arcsec=rms_residual_arcsec,
        n_points=int(len(moon_df)),
    )


def fit_orbital_models(
    df: pd.DataFrame,
    moons: Sequence[str],
    time_column: str,
    min_period_days: float,
    max_period_days: float,
    period_grid_size: int,
) -> list[OrbitalFit]:
    """Fit projected sinusoidal orbit models for all requested moons."""

    fits: list[OrbitalFit] = []
    for moon in moons:
        try:
            fit = fit_single_orbit(
                df,
                moon,
                time_column,
                min_period_days,
                max_period_days,
                period_grid_size,
            )
        except ValueError as exc:
            LOGGER.warning("Skipping %s: %s", moon, exc)
            continue
        fits.append(fit)
        LOGGER.info(
            "%s fit: P=%.5f d, angular a=%.3f arcsec, axis ratio=%.3f, R^2=%.4f",
            moon,
            fit.period_days,
            fit.angular_semimajor_deg * 3600.0,
            fit.axis_ratio,
            fit.r_squared,
        )

    if not fits:
        raise ValueError("No moon orbit fits succeeded.")
    return fits


def predict_offsets(fit: OrbitalFit, time_day: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Predict dRA and dDec offsets in degrees for an ``OrbitalFit``."""

    params = [
        fit.center_dra_deg,
        fit.dra_sin_deg,
        fit.dra_cos_deg,
        fit.center_ddec_deg,
        fit.ddec_sin_deg,
        fit.ddec_cos_deg,
        fit.period_days,
    ]
    return predict_offsets_from_params(params, time_day - fit.time_reference_day)


def angular_to_physical_radius(theta_rad: NDArray[np.float64], distance_m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert angular semi-major axis to physical orbital radius.

    The exact chord relation is used:

        a = sqrt(D^2 + D^2 - 2 D^2 cos(theta)) = 2 D sin(theta / 2)

    For small moon separations this is numerically equivalent to ``a = D theta``,
    but the chord form avoids relying on the small-angle approximation.
    """

    return 2.0 * distance_m * np.sin(theta_rad / 2.0)


def kepler_mass(semimajor_m: NDArray[np.float64], period_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Estimate primary mass from Kepler's third law.

    The formulation used is

        M = 4 pi^2 a^3 / (G P^2)

    where ``a`` is the moon's physical semi-major axis in meters, ``P`` is the
    orbital period in seconds, and moon mass is neglected relative to Jupiter.
    """

    if np.any(period_s <= 0.0):
        raise ValueError("Orbital periods must be positive.")
    return (4.0 * np.pi**2 * semimajor_m**3) / (G_M3_KG_S2 * period_s**2)


def nominal_mass_for_fit(fit: OrbitalFit, distance_au: float) -> float:
    """Compute a single moon mass estimate at a fixed observer-Jupiter distance."""

    if distance_au <= 0.0:
        raise ValueError("Distance must be positive.")
    theta = np.array([np.deg2rad(fit.angular_semimajor_deg)], dtype=float)
    distance = np.array([distance_au * AU_M], dtype=float)
    period = np.array([fit.period_days * DAY_S], dtype=float)
    radius = angular_to_physical_radius(theta, distance)
    return float(kepler_mass(radius, period)[0])


def sample_distances_au(
    rng: np.random.Generator,
    sample_count: int,
    model: DistanceModel,
    mean_distance_au: float,
    std_distance_au: float,
) -> NDArray[np.float64]:
    """Sample observer-Jupiter distances in AU for uncertainty propagation."""

    if mean_distance_au <= 0.0:
        raise ValueError("Mean distance must be positive.")
    if std_distance_au < 0.0:
        raise ValueError("Distance standard deviation cannot be negative.")

    if model == "fixed" or std_distance_au == 0.0 and model == "normal":
        return np.full(sample_count, mean_distance_au, dtype=float)

    if model == "normal":
        distances = rng.normal(mean_distance_au, std_distance_au, sample_count)
        while np.any(distances <= 0.0):
            bad = distances <= 0.0
            distances[bad] = rng.normal(mean_distance_au, std_distance_au, int(np.sum(bad)))
        return distances.astype(float)

    if model == "circular":
        earth_distance_au = 1.0
        angle = rng.uniform(0.0, 2.0 * np.pi, sample_count)
        distances = np.sqrt(
            mean_distance_au**2
            + earth_distance_au**2
            - 2.0 * mean_distance_au * earth_distance_au * np.cos(angle)
        )
        return distances.astype(float)

    raise ValueError(f"Unsupported distance model: {model}")


def positive_fractional_samples(
    rng: np.random.Generator,
    nominal_value: float,
    fractional_sigma: float,
    sample_count: int,
) -> NDArray[np.float64]:
    """Sample positive values around a nominal quantity with fractional error."""

    if nominal_value <= 0.0:
        raise ValueError("Nominal value must be positive.")
    if fractional_sigma <= 0.0:
        return np.full(sample_count, nominal_value, dtype=float)

    factors = rng.normal(1.0, fractional_sigma, sample_count)
    while np.any(factors <= 0.0):
        bad = factors <= 0.0
        factors[bad] = rng.normal(1.0, fractional_sigma, int(np.sum(bad)))
    return nominal_value * factors


def run_monte_carlo_simulation(
    fits: Sequence[OrbitalFit],
    sample_count: int,
    distance_au: float,
    distance_std_au: float,
    distance_model: DistanceModel,
    error_percent: float,
    seed: int,
) -> MonteCarloResult:
    """Propagate distance, period, and angular-size errors into mass samples.

    Each Monte Carlo draw samples an observer-Jupiter distance and optionally
    perturbs each fitted moon period and angular semi-major axis by a Gaussian
    fractional uncertainty of ``error_percent / 100``. For every draw and every
    moon, Kepler's third law is evaluated. The combined sample is the mean of
    all available moon-mass estimates for that draw.
    """

    if sample_count <= 0:
        raise ValueError("Monte Carlo sample count must be positive.")
    if error_percent < 0.0:
        raise ValueError("Error percentage cannot be negative.")

    rng = np.random.default_rng(seed)
    fractional_sigma = error_percent / 100.0
    distances_au = sample_distances_au(rng, sample_count, distance_model, distance_au, distance_std_au)
    distances_m = distances_au * AU_M

    per_moon_masses: dict[str, NDArray[np.float64]] = {}
    for fit in fits:
        theta_rad = positive_fractional_samples(
            rng,
            np.deg2rad(fit.angular_semimajor_deg),
            fractional_sigma,
            sample_count,
        )
        period_s = positive_fractional_samples(rng, fit.period_days * DAY_S, fractional_sigma, sample_count)
        radius_m = angular_to_physical_radius(theta_rad, distances_m)
        per_moon_masses[fit.moon] = kepler_mass(radius_m, period_s)

    stacked_masses = np.vstack([values for values in per_moon_masses.values()])
    combined_masses = np.mean(stacked_masses, axis=0)
    return MonteCarloResult(
        distances_au=distances_au,
        per_moon_masses_kg=per_moon_masses,
        combined_masses_kg=combined_masses,
        error_percent=error_percent,
        distance_model=distance_model,
    )


def plot_sky_coordinates(
    df: pd.DataFrame,
    moons: Sequence[str],
    time_column: str,
    output_dir: Path,
) -> Path | None:
    """Save absolute RA/Dec sky-coordinate plots when those columns exist."""

    if not {"Jupiter (RA)", "Jupiter (Dec)", time_column}.issubset(df.columns):
        LOGGER.info("Skipping sky-coordinate plot because Jupiter RA/Dec columns are unavailable.")
        return None

    plottable_moons = [
        moon
        for moon in moons
        if {moon_column(moon, "RA"), moon_column(moon, "Dec")}.issubset(df.columns)
    ]
    if not plottable_moons:
        LOGGER.info("Skipping sky-coordinate plot because moon RA/Dec columns are unavailable.")
        return None

    ncols = 2
    nrows = int(np.ceil(len(plottable_moons) / ncols))
    fig, axes_array = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(11.5, 4.2 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    axes = axes_array.ravel()
    scatter = None
    for axis, moon in zip(axes, plottable_moons):
        plot_df = df[
            [time_column, "Jupiter (RA)", "Jupiter (Dec)", moon_column(moon, "RA"), moon_column(moon, "Dec")]
        ].dropna()
        if plot_df.empty:
            axis.set_visible(False)
            continue

        scatter = axis.scatter(
            plot_df[moon_column(moon, "RA")],
            plot_df[moon_column(moon, "Dec")],
            c=plot_df[time_column],
            cmap="viridis",
            s=28,
            edgecolor="black",
            linewidth=0.25,
            label=moon,
        )
        axis.scatter(
            plot_df["Jupiter (RA)"],
            plot_df["Jupiter (Dec)"],
            c="tab:red",
            s=16,
            label="Jupiter",
        )
        axis.set_title(moon)
        axis.set_xlabel("RA (deg)")
        axis.set_ylabel("Dec (deg)")
        axis.invert_xaxis()
        axis.legend(loc="best", frameon=True)
        axis.grid(alpha=0.25)

    for axis in axes[len(plottable_moons) :]:
        axis.set_visible(False)

    if scatter is not None:
        visible_axes = [axis for axis in axes if axis.get_visible()]
        colorbar = fig.colorbar(scatter, ax=visible_axes, shrink=0.82, pad=0.02)
        colorbar.set_label(time_column)

    fig.suptitle("Jupiter Moon Observations in Sky Coordinates")
    output_path = output_dir / "sky_coordinates.png"
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_relative_orbits(
    df: pd.DataFrame,
    fits: Sequence[OrbitalFit],
    time_column: str,
    output_dir: Path,
) -> Path:
    """Save a combined relative-orbit plot with expanded vertical scaling.

    Jupiter's moons are often viewed close to edge-on from Earth. A strict
    equal-aspect plot can therefore make the projected ellipses look like
    horizontal lines. This presentation plot keeps the measured dRA and dDec
    values but lets Matplotlib scale the axes independently so the projected
    dDec structure remains visible.
    """

    fig, axis = plt.subplots(figsize=(10.5, 7.2), constrained_layout=True)
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(len(fits), 1)))
    all_dra: list[NDArray[np.float64]] = []
    all_ddec: list[NDArray[np.float64]] = []
    for color, fit in zip(colors, fits):
        moon_df = moon_fit_dataframe(df, fit.moon, time_column)
        dra_arcsec = moon_df[moon_column(fit.moon, "dRA")].to_numpy(dtype=float) * 3600.0
        ddec_arcsec = moon_df[moon_column(fit.moon, "dDec")].to_numpy(dtype=float) * 3600.0
        axis.scatter(dra_arcsec, ddec_arcsec, s=18, color=color, alpha=0.55)

        phase_time = np.linspace(fit.time_reference_day, fit.time_reference_day + fit.period_days, 500)
        model_dra, model_ddec = predict_offsets(fit, phase_time)
        model_dra_arcsec = model_dra * 3600.0
        model_ddec_arcsec = model_ddec * 3600.0
        axis.plot(model_dra_arcsec, model_ddec_arcsec, color=color, linewidth=2.2, label=fit.moon)
        all_dra.extend([dra_arcsec, model_dra_arcsec])
        all_ddec.extend([ddec_arcsec, model_ddec_arcsec])

    axis.scatter([0.0], [0.0], color="tab:red", marker="+", s=100, label="Jupiter")
    axis.set_title("Projected Moon Orbits Relative to Jupiter")
    axis.set_xlabel("dRA (arcsec)")
    axis.set_ylabel("dDec (arcsec)")
    if all_dra and all_ddec:
        axis.set_xlim(*expanded_limits(np.concatenate(all_dra), pad_fraction=0.08))
        axis.set_ylim(*expanded_limits(np.concatenate(all_ddec), pad_fraction=0.18))
    axis.grid(alpha=0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=min(len(fits) + 1, 5), frameon=True)
    output_path = output_dir / "relative_orbits.png"
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_relative_orbits_true_scale(
    df: pd.DataFrame,
    fits: Sequence[OrbitalFit],
    time_column: str,
    output_dir: Path,
) -> Path:
    """Save a physically scaled relative-orbit plot with equal x/y axes."""

    fig, axis = plt.subplots(figsize=(10.5, 7.2), constrained_layout=True)
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(len(fits), 1)))
    for color, fit in zip(colors, fits):
        moon_df = moon_fit_dataframe(df, fit.moon, time_column)
        dra_arcsec = moon_df[moon_column(fit.moon, "dRA")].to_numpy(dtype=float) * 3600.0
        ddec_arcsec = moon_df[moon_column(fit.moon, "dDec")].to_numpy(dtype=float) * 3600.0
        axis.scatter(dra_arcsec, ddec_arcsec, s=18, color=color, alpha=0.45)

        phase_time = np.linspace(fit.time_reference_day, fit.time_reference_day + fit.period_days, 500)
        model_dra, model_ddec = predict_offsets(fit, phase_time)
        axis.plot(model_dra * 3600.0, model_ddec * 3600.0, color=color, linewidth=2.0, label=fit.moon)

    axis.scatter([0.0], [0.0], color="tab:red", marker="+", s=100, label="Jupiter")
    axis.set_title("Projected Moon Orbits Relative to Jupiter: True Scale")
    axis.set_xlabel("dRA (arcsec)")
    axis.set_ylabel("dDec (arcsec)")
    axis.axis("equal")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=min(len(fits) + 1, 5), frameon=True)
    output_path = output_dir / "relative_orbits_true_scale.png"
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_relative_orbit_panels(
    df: pd.DataFrame,
    fits: Sequence[OrbitalFit],
    time_column: str,
    output_dir: Path,
) -> Path:
    """Save one zoomed dRA/dDec orbit panel per moon."""

    ncols = 2
    nrows = int(np.ceil(len(fits) / ncols))
    fig, axes_array = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(11.5, 4.2 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    axes = axes_array.ravel()
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(len(fits), 1)))

    for axis, color, fit in zip(axes, colors, fits):
        moon_df = moon_fit_dataframe(df, fit.moon, time_column)
        dra_arcsec = moon_df[moon_column(fit.moon, "dRA")].to_numpy(dtype=float) * 3600.0
        ddec_arcsec = moon_df[moon_column(fit.moon, "dDec")].to_numpy(dtype=float) * 3600.0

        phase_time = np.linspace(fit.time_reference_day, fit.time_reference_day + fit.period_days, 500)
        model_dra, model_ddec = predict_offsets(fit, phase_time)
        model_dra_arcsec = model_dra * 3600.0
        model_ddec_arcsec = model_ddec * 3600.0

        axis.scatter(dra_arcsec, ddec_arcsec, s=20, color=color, alpha=0.6, label="data")
        axis.plot(model_dra_arcsec, model_ddec_arcsec, color=color, linewidth=2.2, label="fit")
        axis.scatter([0.0], [0.0], color="tab:red", marker="+", s=80, label="Jupiter")
        axis.set_xlim(*expanded_limits(np.concatenate((dra_arcsec, model_dra_arcsec)), pad_fraction=0.1))
        axis.set_ylim(*expanded_limits(np.concatenate((ddec_arcsec, model_ddec_arcsec)), pad_fraction=0.22))
        axis.set_title(f"{fit.moon} Projected Orbit")
        axis.set_xlabel("dRA (arcsec)")
        axis.set_ylabel("dDec (arcsec)")
        axis.grid(alpha=0.25)
        axis.legend(loc="best", frameon=True)

    for axis in axes[len(fits) :]:
        axis.set_visible(False)

    fig.suptitle("Zoomed Projected Orbits by Moon")
    output_path = output_dir / "relative_orbits_by_moon.png"
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_sine_fits(
    df: pd.DataFrame,
    fits: Sequence[OrbitalFit],
    time_column: str,
    output_dir: Path,
) -> Path:
    """Save dRA and dDec time-series plots with fitted sine waves."""

    fig, axes_array = plt.subplots(
        nrows=len(fits),
        ncols=2,
        figsize=(12.5, max(3.8 * len(fits), 4.8)),
        squeeze=False,
    )
    for row, fit in enumerate(fits):
        moon_df = moon_fit_dataframe(df, fit.moon, time_column)
        time = moon_df[time_column].to_numpy(dtype=float)
        model_time = np.linspace(float(np.min(time)), float(np.max(time)), 600)
        model_dra, model_ddec = predict_offsets(fit, model_time)

        columns_and_models = [
            ("dRA", model_dra, axes_array[row, 0]),
            ("dDec", model_ddec, axes_array[row, 1]),
        ]
        for component, model_values, axis in columns_and_models:
            observed = moon_df[moon_column(fit.moon, component)].to_numpy(dtype=float) * 3600.0
            axis.scatter(time, observed, s=18, color="black", alpha=0.68, label="data")
            axis.plot(model_time, model_values * 3600.0, color="tab:blue", linewidth=2.0, label="fit")
            axis.set_title(f"{fit.moon} {component}")
            axis.set_xlabel(time_column)
            axis.set_ylabel(f"{component} (arcsec)")
            axis.grid(alpha=0.25)
            axis.legend(loc="upper right", frameon=True)

    fig.suptitle("Sinusoidal Fits to Jupiter Moon Offsets", y=0.992)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.055, top=0.94, hspace=0.64, wspace=0.24)
    output_path = output_dir / "sine_fits.png"
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def expanded_limits(values: NDArray[np.float64], pad_fraction: float = 0.05) -> tuple[float, float]:
    """Return finite axis limits, adding padding for constant-valued arrays."""

    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return -1.0, 1.0

    value_min = float(np.min(finite_values))
    value_max = float(np.max(finite_values))
    span = value_max - value_min
    if span == 0.0:
        pad = max(abs(value_min) * pad_fraction, 1.0)
    else:
        pad = span * pad_fraction
    return value_min - pad, value_max + pad


def plot_monte_carlo_results(result: MonteCarloResult, output_dir: Path) -> Path:
    """Save histograms and distance-mass scatter plots for Monte Carlo samples."""

    masses = result.combined_masses_kg
    distances = result.distances_au
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(14.5, 4.8), constrained_layout=True)
    distance_limits = expanded_limits(distances)
    mass_limits = expanded_limits(masses)

    axes[0].hist(distances, bins=40, range=distance_limits, color="tab:green", alpha=0.75)
    axes[0].set_title("Distance Samples")
    axes[0].set_xlabel("Observer-Jupiter distance (AU)")
    axes[0].set_ylabel("Count")
    axes[0].set_xlim(*distance_limits)
    axes[0].grid(alpha=0.25)

    axes[1].hist(masses, bins=50, range=mass_limits, color="tab:blue", alpha=0.75)
    axes[1].axvline(np.median(masses), color="black", linestyle="--", linewidth=1.5, label="median")
    axes[1].axvline(JUPITER_REFERENCE_MASS_KG, color="tab:red", linestyle=":", linewidth=1.8, label="reference")
    axes[1].set_title("Jupiter Mass Samples")
    axes[1].set_xlabel("Mass (kg)")
    axes[1].set_ylabel("Count")
    axes[1].legend(loc="best")
    axes[1].set_xlim(*mass_limits)
    axes[1].grid(alpha=0.25)

    if np.ptp(distances) == 0.0 or np.ptp(masses) == 0.0:
        axes[2].scatter(distances, masses, s=8, alpha=0.12, color="tab:purple")
    else:
        axes[2].hist2d(distances, masses, bins=45, cmap="magma")
    axes[2].set_title("Distance vs. Mass")
    axes[2].set_xlabel("Observer-Jupiter distance (AU)")
    axes[2].set_ylabel("Mass (kg)")
    axes[2].set_xlim(*distance_limits)
    axes[2].set_ylim(*mass_limits)

    fig.suptitle(
        f"Monte Carlo Simulation ({result.distance_model} distance, "
        f"{result.error_percent:.2f}% fractional fit error)"
    )
    output_path = output_dir / "monte_carlo_results.png"
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_mass_comparison(
    summary: pd.DataFrame,
    result: MonteCarloResult,
    output_dir: Path,
) -> Path:
    """Save a presentation-ready comparison of derived masses and reference mass."""

    scale = 1.0e27
    fig, axis = plt.subplots(figsize=(9.2, 5.2), constrained_layout=True)
    moons = summary["moon"].astype(str).to_list()
    x = np.arange(len(moons))
    masses = summary["nominal_mass_kg"].to_numpy(dtype=float) / scale
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(len(moons), 1)))

    reference = JUPITER_REFERENCE_MASS_KG / scale
    mc_median = float(np.median(result.combined_masses_kg)) / scale
    mc_low, mc_high = np.percentile(result.combined_masses_kg, [16.0, 84.0]) / scale

    axis.axhspan(mc_low, mc_high, color="tab:blue", alpha=0.14, label="Monte Carlo 16th-84th")
    axis.axhline(mc_median, color="tab:blue", linestyle="--", linewidth=1.8, label="Monte Carlo median")
    axis.axhline(reference, color="tab:red", linestyle=":", linewidth=2.2, label="accepted Jupiter mass")
    axis.scatter(
        x,
        masses,
        s=110,
        color=colors,
        edgecolor="black",
        linewidth=0.7,
        zorder=5,
        label="per-moon estimate",
    )

    y_values = np.concatenate((masses, np.array([reference, mc_low, mc_high])))
    y_min = float(np.min(y_values))
    y_max = float(np.max(y_values))
    span = y_max - y_min
    pad = max(span * 0.25, reference * 0.035)
    axis.set_ylim(y_min - pad, y_max + pad)

    label_y_offset = 0.025 * (axis.get_ylim()[1] - axis.get_ylim()[0])
    for x_value, mass in zip(x, masses):
        axis.text(
            x_value,
            mass + label_y_offset,
            f"{mass:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    axis.set_xticks(x)
    axis.set_xticklabels(moons)
    axis.set_ylabel("Mass (10^27 kg)")
    axis.set_title("Jupiter Mass From Each Moon")
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True)

    output_path = output_dir / "mass_comparison.png"
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_kepler_third_law(
    fits: Sequence[OrbitalFit],
    distance_au: float,
    result: MonteCarloResult,
    output_dir: Path,
) -> Path:
    """Save a log-log period-radius plot illustrating Kepler's third law."""

    periods_days = np.array([fit.period_days for fit in fits], dtype=float)
    angular_radii_rad = np.array([np.deg2rad(fit.angular_semimajor_deg) for fit in fits], dtype=float)
    physical_radii_m = angular_to_physical_radius(angular_radii_rad, np.full_like(angular_radii_rad, distance_au * AU_M))
    radii_1000km = physical_radii_m / 1.0e6

    period_curve_days = np.logspace(
        np.log10(max(np.min(periods_days) * 0.7, 0.05)),
        np.log10(np.max(periods_days) * 1.35),
        300,
    )
    reference_radii_1000km = (
        (G_M3_KG_S2 * JUPITER_REFERENCE_MASS_KG * (period_curve_days * DAY_S) ** 2 / (4.0 * np.pi**2))
        ** (1.0 / 3.0)
        / 1.0e6
    )
    mc_median_mass = float(np.median(result.combined_masses_kg))
    fitted_radii_1000km = (
        (G_M3_KG_S2 * mc_median_mass * (period_curve_days * DAY_S) ** 2 / (4.0 * np.pi**2))
        ** (1.0 / 3.0)
        / 1.0e6
    )

    fig, axis = plt.subplots(figsize=(8.8, 5.4), constrained_layout=True)
    axis.loglog(
        period_curve_days,
        reference_radii_1000km,
        color="tab:red",
        linestyle=":",
        linewidth=2.3,
        label="accepted Jupiter mass",
    )
    axis.loglog(
        period_curve_days,
        fitted_radii_1000km,
        color="tab:blue",
        linestyle="--",
        linewidth=2.0,
        label="measured mass relation",
    )
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(len(fits), 1)))
    axis.scatter(periods_days, radii_1000km, s=70, color=colors, edgecolor="black", linewidth=0.6, zorder=5)

    for fit, period, radius in zip(fits, periods_days, radii_1000km):
        axis.annotate(fit.moon, (period, radius), textcoords="offset points", xytext=(6, 5), fontsize=8)

    axis.set_xlabel("Orbital period (days)")
    axis.set_ylabel("Orbital radius (10^3 km)")
    axis.set_title("Kepler's Third Law for Jupiter's Moons")
    axis.grid(True, which="both", alpha=0.22)
    axis.legend(loc="upper left", frameon=True)

    output_path = output_dir / "kepler_third_law.png"
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_fit_summary(fits: Sequence[OrbitalFit], distance_au: float) -> pd.DataFrame:
    """Build a per-moon summary table with nominal mass estimates."""

    rows: list[dict[str, float | str | int]] = []
    for fit in fits:
        mass_kg = nominal_mass_for_fit(fit, distance_au)
        percent_error = 100.0 * (mass_kg - JUPITER_REFERENCE_MASS_KG) / JUPITER_REFERENCE_MASS_KG
        rows.append(
            {
                "moon": fit.moon,
                "n_points": fit.n_points,
                "period_days": fit.period_days,
                "angular_semimajor_arcsec": fit.angular_semimajor_deg * 3600.0,
                "angular_semiminor_arcsec": fit.angular_semiminor_deg * 3600.0,
                "axis_ratio": fit.axis_ratio,
                "r_squared": fit.r_squared,
                "rms_residual_arcsec": fit.rms_residual_arcsec,
                "nominal_mass_kg": mass_kg,
                "nominal_percent_error_vs_reference": percent_error,
            }
        )
    summary = pd.DataFrame(rows)
    summary.attrs["distance_au"] = distance_au
    return summary


def log_mass_summary(summary: pd.DataFrame, monte_carlo: MonteCarloResult) -> None:
    """Write concise mass-estimation results to the logger."""

    LOGGER.info("Nominal per-moon mass estimates:")
    for _, row in summary.iterrows():
        LOGGER.info(
            "  %s: %.5e kg (P=%.5f d, a=%.3f arcsec, error vs reference=%+.2f%%)",
            row["moon"],
            row["nominal_mass_kg"],
            row["period_days"],
            row["angular_semimajor_arcsec"],
            row["nominal_percent_error_vs_reference"],
        )

    masses = monte_carlo.combined_masses_kg
    median = float(np.median(masses))
    lower, upper = np.percentile(masses, [16.0, 84.0])
    percent_error = 100.0 * (median - JUPITER_REFERENCE_MASS_KG) / JUPITER_REFERENCE_MASS_KG
    LOGGER.info(
        "Monte Carlo combined Jupiter mass: %.5e kg (+%.2e / -%.2e, 16th-84th percentile)",
        median,
        upper - median,
        median - lower,
    )
    LOGGER.info(
        "Reference comparison: %.5e kg vs %.5e kg (%+.2f%%)",
        median,
        JUPITER_REFERENCE_MASS_KG,
        percent_error,
    )


def save_outputs(
    df: pd.DataFrame,
    fits: Sequence[OrbitalFit],
    summary: pd.DataFrame,
    monte_carlo: MonteCarloResult,
    moons: Sequence[str],
    time_column: str,
    output_dir: Path,
    make_plots: bool,
) -> list[Path]:
    """Save tables and plots to disk and return the created paths."""

    output_dir.mkdir(parents=True, exist_ok=True)
    created_paths: list[Path] = []

    summary_path = output_dir / "fit_summary.csv"
    summary.to_csv(summary_path, index=False)
    created_paths.append(summary_path)

    mc_summary_path = output_dir / "monte_carlo_mass_samples.csv"
    mc_df = pd.DataFrame({"distance_au": monte_carlo.distances_au, "combined_mass_kg": monte_carlo.combined_masses_kg})
    for moon, masses in monte_carlo.per_moon_masses_kg.items():
        mc_df[f"{moon}_mass_kg"] = masses
    mc_df.to_csv(mc_summary_path, index=False)
    created_paths.append(mc_summary_path)

    if make_plots:
        sky_path = plot_sky_coordinates(df, moons, time_column, output_dir)
        if sky_path is not None:
            created_paths.append(sky_path)
        created_paths.append(plot_relative_orbits(df, fits, time_column, output_dir))
        created_paths.append(plot_relative_orbits_true_scale(df, fits, time_column, output_dir))
        created_paths.append(plot_relative_orbit_panels(df, fits, time_column, output_dir))
        created_paths.append(plot_sine_fits(df, fits, time_column, output_dir))
        created_paths.append(plot_monte_carlo_results(monte_carlo, output_dir))
        created_paths.append(plot_mass_comparison(summary, monte_carlo, output_dir))
        distance_au = float(summary.attrs.get("distance_au", 0.0))
        if distance_au > 0.0:
            created_paths.append(plot_kepler_third_law(fits, distance_au, monte_carlo, output_dir))

    return created_paths


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line interface."""

    parser = argparse.ArgumentParser(
        description="Estimate Jupiter's mass from a CSV of moon RA/Dec tracking data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("csv", type=Path, help="Input CSV containing Jupiter and moon astrometry.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help="Directory for plots and CSV summaries.",
    )
    parser.add_argument(
        "--time-column",
        default=DEFAULT_TIME_COLUMN,
        help="Numeric time column in days.",
    )
    parser.add_argument(
        "--moons",
        default="all",
        help="Comma-separated moon labels to analyze, such as Moon1,Moon2, or 'all'.",
    )
    parser.add_argument(
        "--distance-au",
        type=float,
        default=5.2,
        help="Nominal observer-Jupiter distance in AU.",
    )
    parser.add_argument(
        "--distance-std-au",
        type=float,
        default=0.5,
        help="Distance standard deviation in AU for the normal model.",
    )
    parser.add_argument(
        "--distance-model",
        choices=["fixed", "normal", "circular"],
        default="normal",
        help="Distance sampling model for Monte Carlo propagation.",
    )
    parser.add_argument(
        "--error-percent",
        type=float,
        default=0.0,
        help="One-sigma fractional uncertainty, in percent, applied to fitted periods and angular sizes.",
    )
    parser.add_argument(
        "--monte-carlo-samples",
        type=int,
        default=10_000,
        help="Number of Monte Carlo samples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible Monte Carlo samples.",
    )
    parser.add_argument(
        "--min-period-days",
        type=float,
        default=0.2,
        help="Minimum trial orbital period for sine fitting.",
    )
    parser.add_argument(
        "--max-period-days",
        type=float,
        default=30.0,
        help="Maximum trial orbital period for sine fitting.",
    )
    parser.add_argument(
        "--period-grid-size",
        type=int,
        default=2000,
        help="Number of trial periods in the initial grid scan.",
    )
    parser.add_argument(
        "--no-ra-cos-dec-correction",
        action="store_true",
        help="When deriving dRA from absolute RA, do not multiply by cos(Jupiter Dec).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Write CSV summaries only.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Jupiter mass-estimation workflow."""

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    try:
        df = load_and_clean_data(
            args.csv,
            time_column=args.time_column,
            apply_ra_cos_dec=not args.no_ra_cos_dec_correction,
        )
        detected_moons = detect_moons(df)
        moons = parse_moon_list(args.moons, detected_moons)
        if not moons:
            raise ValueError("No moons selected for analysis.")
        unknown_moons = sorted(set(moons) - set(detected_moons))
        if unknown_moons:
            raise ValueError("Selected moon(s) not found in the CSV: " + ", ".join(unknown_moons))

        LOGGER.info("Loaded %d cleaned rows from %s.", len(df), args.csv)
        LOGGER.info("Analyzing moons: %s", ", ".join(moons))

        fits = fit_orbital_models(
            df,
            moons,
            args.time_column,
            args.min_period_days,
            args.max_period_days,
            args.period_grid_size,
        )
        monte_carlo = run_monte_carlo_simulation(
            fits,
            sample_count=args.monte_carlo_samples,
            distance_au=args.distance_au,
            distance_std_au=args.distance_std_au,
            distance_model=args.distance_model,
            error_percent=args.error_percent,
            seed=args.seed,
        )
        summary = build_fit_summary(fits, args.distance_au)
        log_mass_summary(summary, monte_carlo)
        created_paths = save_outputs(
            df,
            fits,
            summary,
            monte_carlo,
            moons,
            args.time_column,
            args.output_dir,
            make_plots=not args.no_plots,
        )
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1

    LOGGER.info("Saved %d output file(s) to %s:", len(created_paths), args.output_dir)
    for path in created_paths:
        LOGGER.info("  %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
