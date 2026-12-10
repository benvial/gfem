"""The temperature-dependent-properties recipe runs and prints what the page shows.

docs/recipes/temperature-dependent-properties.md runs nothing at docs build
time. This runs its blocks in order, as a reader does, on the repository's own
docs/tutorials/data/heater_w2.msh, and checks every printed number against a
hand value: the laws at 400 K, the constant-law limit of the nonlinear solve
(equal to the linear rise), the law's rise above the linear one for a negative
exponent, the operating resistance against V/I and against the heater's mean
rise through the resistivity law, and the gradient's sign and a finite
difference.
"""

import docs_pages as dp
import finite_differences as fd
import jax.numpy as jnp
import numpy as np
import pytest

import gfem

PAGE = dp.DOCS / "recipes" / "temperature-dependent-properties.md"
SIGMA, WIDTH, THICKNESS = 2.3e6, 2e-6, 0.14e-6  # the page's TiN strip
ALPHA = 1.0e-3  # K^-1, the page's TCR
CURRENT = 10e-3  # A
RTOL = 1e-5  # gate of the operating-point gradient (see its test)


@pytest.fixture(scope="module")
def page():
    return PAGE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def namespace():
    return {"__name__": PAGE.stem}


@pytest.fixture(scope="module")
def ran(tmp_path_factory, namespace):
    return dp.run_page(
        PAGE, tmp_path_factory.mktemp("temperature_dependent"), namespace=namespace
    )


def _lines(ran, section: str) -> list[np.ndarray]:
    """The numbers of each line ``section``'s block printed."""
    return [
        dp.numbers(line)
        for example in ran
        if example.section == section
        for line in example.printed.splitlines()
    ]


def _rise(result) -> float:
    return float(gfem.region_mean(result.rise, "core"))


def test_the_page_downloads_the_heater_section(page):
    first = dp.examples(page)[0]
    assert 'gfem.data.fetch("heater_w2.msh")' in first.code
    assert dp.repo_file("heater_w2.msh").is_file()


def test_every_output_block_is_what_the_code_prints(ran):
    assert not dp.output_problems(ran), "\n".join(dp.output_problems(ran))


def test_the_laws_at_400_k_are_their_formulas(ran):
    k, sigma = (n[-1] for n in _lines(ran, "Laws on the materials"))
    # six printed digits: a rounding of at most 5e-6 relative
    assert k == pytest.approx(148.0 * (400.0 / 300.0) ** -1.3, rel=1e-5)
    assert sigma == pytest.approx(SIGMA / (1 + ALPHA * 100.0), rel=1e-5)


def test_the_law_rise_is_above_the_linear_rise_by_the_printed_difference(ran):
    linear, law, difference = (
        n[-1] for n in _lines(ran, "SteadyThermal with and without the law")
    )
    # k falls above 300 K for a negative exponent: the core is hotter
    assert law > linear > 0
    # the rises print to 5e-5 K each, so the printed mK differ by at most 0.1
    assert difference == pytest.approx(1e3 * (law - linear), abs=0.11)
    assert 0 < difference < 5.0


@pytest.mark.usefixtures("ran")
def test_a_constant_law_returns_the_linear_rise(namespace):
    """The Newton solve of an exponent-0 law is the linear solve to its round-off.

    Two different factorizations of one matrix agree to about the condition
    number times eps (1e-16 times a few thousand here); the gate 1e-9 leaves
    margin, and the check passed at it on the first run.
    """
    device, heat = namespace["device"], namespace["heat"]
    flat = gfem.TemperatureLaw.power(148.0, 0.0, reference_temperature=300.0)
    constant = gfem.solve(device(flat, SIGMA), gfem.SteadyThermal(heat))
    assert _rise(constant) == pytest.approx(_rise(namespace["linear"]), rel=1e-9)


def test_the_operating_resistance_is_v_over_i_and_exceeds_the_cold_one(ran, namespace):
    (voltage, current), (cold, hot), (power,), *_ = _lines(
        ran, "The electro-thermal operating point"
    )
    thickness = namespace["mesh"].section_thickness
    assert current * 1e-3 == pytest.approx(CURRENT, rel=1e-12)
    # six printed digits on each: a rounding of 5e-6 relative apiece
    assert hot == pytest.approx(voltage * 1e-3 / CURRENT / thickness, rel=2e-5)
    assert cold == pytest.approx(1 / (SIGMA * WIDTH * THICKNESS), rel=1e-5)
    assert hot > cold
    assert power == pytest.approx(CURRENT**2 * hot, rel=2e-5)


def test_the_resistance_rise_is_the_resistivity_law_at_the_heater_rise(ran):
    (cold, hot), heater_rise = (
        _lines(ran, "The electro-thermal operating point")[i] for i in (1, 4)
    )
    # The heater is a thin strip of near-uniform temperature, and its resistivity
    # is 1 + alpha * rise: the ratio is that factor at the mean rise. The spread
    # of the rise across the strip is about 1 K of 75 K, which moves the ratio by
    # alpha^2 times its variance, 1e-6 relative; the 6-digit prints add 1e-5.
    assert hot / cold == pytest.approx(1 + ALPHA * heater_rise[-1], rel=1e-4)


def test_the_gradient_is_negative_and_matches_a_finite_difference(ran, namespace):
    value, slope = (n[-1] for n in _lines(ran, "A gradient by a law parameter")[:2])
    assert value == pytest.approx(
        _rise(namespace["nonlinear"]), abs=1e-4
    )  # the printed 4 digits
    # a more negative exponent lowers k above 300 K: hotter, so the slope is < 0
    assert slope < 0
    core_rise, exponent = namespace["core_rise"], -1.3
    grad = float(namespace["slope"])

    def objective(p):
        return core_rise(p[0])

    # The rise changes by about 1e-3 K per unit of exponent, on a value of 28.6
    # K, so the difference of two solves loses a factor 28.6 / (h * 1e-3) of the
    # solve's relative noise. Measured on this mesh (a 166.85 W/m source) at
    # h = 0.1 and 0.2 (solves at exponents -1.7 ... -0.9): the fourth-order
    # difference differs
    # from the adjoint by 1.9e-7 and 1.0e-7 relative, the h^-1 scaling of
    # round-off (about 1e-11 K on the rise), not of the h^4 truncation, which
    # is below 1e-9 here because the rise varies on the scale 1 / ln(T / 300) =
    # 10 of the exponent. The step 0.2 keeps the noise lowest; the gate 1e-5 is
    # 100 times the measured difference, for another machine's summation order.
    fd.assert_gradient_matches(
        objective,
        jnp.array([exponent]),
        [jnp.array([1.0])],
        step=0.2,
        rel=1e-5,
        grad=jnp.array([grad]),
    )


def test_the_operating_point_gradient_is_positive_and_matches_a_difference(
    ran, namespace
):
    rise, slope = (n[-1] for n in _lines(ran, "A gradient by a law parameter")[-2:])
    heater = _lines(ran, "The electro-thermal operating point")[4][-1]
    assert rise == pytest.approx(heater, abs=1e-3)  # the same operating point
    # a larger TCR raises the resistance, so at fixed current the heater warms
    assert slope > 0
    # to first order the rise is P(alpha) R / G with R = R_cold (1 + alpha rise):
    # d rise / d alpha is of the order of rise^2 = 5.6e3 K
    assert slope == pytest.approx(heater**2, rel=0.5)
    heater_rise, alpha = namespace["heater_rise"], 1.0e-3
    # The rise varies with alpha on the scale 1 / rise = 1.3e-2, so a step of
    # 2e-4 gives a fourth-order truncation (h / scale)^4 / 30 of 6e-10 relative.
    # Round-off: the solve's noise (about 1e-11 K, as in the exponent check)
    # over h is 5e-8 K per unit, 1e-11 relative to the slope. The gate RTOL
    # leaves three orders for the adjoint's own Newton-floor error; the check
    # passed at it on the first run.
    fd.assert_gradient_matches(
        lambda p: heater_rise(p[0]),
        jnp.array([alpha]),
        [jnp.array([1.0])],
        step=2e-4,
        rel=RTOL,
        grad=jnp.array([float(namespace["d_alpha"])]),
    )
