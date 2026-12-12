r"""Floquet ports on a native 2D periodic cell: one pair of lines, orders $(m, 0)$.

The cell is a structured triangle mesh written without gmsh: lines ``left`` and
``right`` paired, ``top`` and ``bottom`` open (a Floquet port each), areas
``air`` above and ``glass`` below the line $y = 0$, and for the grating a ridge
of glass on that line. The field is $E_z$ (port polarization ``TE``) or $H_z$
(``TM``), and the S-parameters are power waves, as in 3D.
"""

import math
import types

import numpy as np
import pytest
import scipy.constants as const
from floquet_2d_cases import (
    EPS_GLASS,
    FREQUENCY,
    K0,
    PORT_POLARIZATION,
    UM,
    _materials,
    _model,
    _ports,
    _write_cell,
)

import gfem
from gfem import _floquet

# the flat interface and the ridge grating declare the orders they read; the
# glass carries others a test does not read, and says so
pytestmark = pytest.mark.filterwarnings("ignore::gfem.UnrequestedOrderWarning")


def _s(model, polarization, theta, *, order=3, excite=None, frequency=FREQUENCY):
    k = model.bloch_wave_vector("top", frequency, theta=theta)
    problem = gfem.Driven(
        [frequency], polarization=polarization, wave_vector=k, excite=excite
    )
    options = gfem.SolverOptions(order=order, linear_solver="direct", threads=1)
    return gfem.solve(model, problem, options=options)


# --- Fresnel -----------------------------------------------------------------------

A_FRESNEL = 0.6  # um
H_FRESNEL = 0.5  # um, the distance of each open line from the interface


@pytest.fixture(scope="module")
def fresnel_mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("fresnel") / "cell.msh"
    return gfem.Mesh.from_gmsh(
        _write_cell(path, a=A_FRESNEL, nx=6, ny=10), length_unit="um"
    )


def _fresnel(polarization, theta, frequency=FREQUENCY, kx=None):
    r"""``(r, t)``: reflection seen from the air and the power-wave transmission.

    The glass/air interface at the plane of the ports, with the field
    ($E_z$ or $H_z$) continuous: $r = (y_1 - y_2)/(y_1 + y_2)$ with
    $y = \beta/\mu$ ($E_z$) or $\beta/\varepsilon$ ($H_z$), $\beta$ the
    normal wave number, and the transmitted power-wave amplitude
    $\sqrt{y_2/y_1}\,(1 + r)$. The $H_z$ reflection is reported with the
    tangential-$E$ sign of a 3D TM port, $-r$ (the $E_t$ amplitude of a TM wave
    is $\pm Z H_z$ with opposite signs going up and down), the transmission
    is the same in both. ``kx`` fixes the in-plane wave number instead of the
    angle.
    """
    k0 = 2 * math.pi * frequency / const.c
    kx = k0 * math.sin(theta) if kx is None else kx
    b1 = math.sqrt(k0**2 - kx**2)
    b2 = math.sqrt(EPS_GLASS * k0**2 - kx**2)
    y1, y2 = (b1, b2) if polarization == "Ez" else (b1, b2 / EPS_GLASS)
    r = (y1 - y2) / (y1 + y2)
    t = math.sqrt(y2 / y1) * (1 + r)
    return (r if polarization == "Ez" else -r), t


#: Measured |S - Fresnel| of the 6 x 10 mesh (elements 0.1 um, edge 0.14 um) at
#: p = 2 and 3, over both fields and the angles 0, 30 and 60 degrees: at most
#: 2.7e-3 (p = 2) and 1.5e-5 (p = 3), the error of the interpolation of a wave
#: with 10 elements per wavelength in the glass, falling by 180 for one more
#: order. The gates are three times those, rounded.
FRESNEL_GATES = {2: 8e-3, 3: 5e-5}


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
@pytest.mark.parametrize("theta_deg", [0.0, 30.0, 60.0])
@pytest.mark.parametrize("order", [2, 3])
def test_a_glass_air_interface_reflects_fresnel(
    fresnel_mesh, polarization, theta_deg, order
):
    theta = math.radians(theta_deg)
    port = PORT_POLARIZATION[polarization]
    model = _model(fresnel_mesh, _ports(port, offset=H_FRESNEL * UM))
    s = _s(model, polarization, theta, order=order, excite=["R0"]).s
    r, t = _fresnel(polarization, theta)
    assert abs(complex(s["R0", "R0"][0]) - r) <= FRESNEL_GATES[order]
    assert abs(complex(s["T0", "R0"][0]) - t) <= FRESNEL_GATES[order]


# --- an absorbing substrate ---------------------------------------------------------

#: The substrate's relative permittivity under $e^{+i\omega t}$ (loss is a negative
#: imaginary part).
EPS_LOSSY = 2.25 - 0.5j
THETA_LOSSY = math.radians(30.0)


def _fresnel_lossy(polarization, theta, eps, depth):
    r"""``(r, T)``: Fresnel reflection and the power through a line in the substrate.

    As `_fresnel` for a complex $\varepsilon$ of the lower medium, the normal
    wave number $\beta_2 = \sqrt{\varepsilon k_0^2 - k_x^2}$ taking the
    root with $\mathrm{Im}\,\beta_2 \le 0$ (the wave leaving the interface
    decays). The power a line ``depth`` below the interface carries, in units of
    the incident power, is $\mathrm{Re}(y_2)\,\lvert 1 + r\rvert^2
    e^{2\,\mathrm{Im}\,\beta_2\, d} / y_1$ with $y = \beta/\mu$ ($E_z$) or
    $\beta/\varepsilon$ ($H_z$): the time-averaged flux $\mathrm{Re}(E\,H^*)$ of
    the transmitted wave. The $H_z$ $r$ carries the sign of `_fresnel`.
    """
    kx = K0 * math.sin(theta)
    y1 = math.sqrt(K0**2 - kx**2)
    b2 = np.sqrt(eps * K0**2 - kx**2 + 0j)
    y2 = b2 if polarization == "Ez" else b2 / eps
    r = (y1 - y2) / (y1 + y2)
    flux = y2.real * abs(1 + r) ** 2 * math.exp(2 * b2.imag * depth) / y1
    return complex(r if polarization == "Ez" else -r), float(flux)


def _drude_substrate():
    """A substrate whose permittivity follows a Drude law, and its value there."""
    law = gfem.PermittivityLaw(
        terms=[gfem.Drude(plasma_frequency=0.5 * FREQUENCY, damping=0.3 * FREQUENCY)]
    )
    return gfem.Material(eps_r=law)


def _substrates():
    """The four kinds of absorbing half-space: ``(id, material)`` of the glass."""
    sigma = -EPS_LOSSY.imag * const.epsilon_0 * 2 * math.pi * FREQUENCY
    return {
        # eps = eps_r (1 - i tan(delta)): tan(delta) = 0.5 / 2.25
        "a loss tangent": gfem.Material(eps_r=2.25, tan_delta=0.5 / 2.25),
        # eps = eps_r - i sigma / (eps_0 omega)
        "a conductivity": gfem.Material(eps_r=2.25, conductivity=sigma),
        # a complex value, through a field of one value
        "a complex uniform field": gfem.MaterialField(eps_r=EPS_LOSSY),
        "a permittivity law": _drude_substrate(),
    }


def _lossy_cell(mesh, polarization, substrate, theta):
    """The cell over the absorbing glass, its declared ports, S and the face value."""
    port = PORT_POLARIZATION[polarization]
    materials = {"air": gfem.Material(), "glass": substrate}
    bare = gfem.Model(
        mesh, materials=materials, boundaries=[gfem.Periodic(("left", "right"))]
    )
    k = bare.bloch_wave_vector("top", FREQUENCY, theta=theta)
    # the top face is lossless, so its plane may move to the interface (offset);
    # an absorbing face is read at its own line, every modelled order declared
    ports = gfem.diffraction.floquet_ports(
        bare,
        "top",
        FREQUENCY,
        wave_vector=k,
        polarization=polarization,
        offset=H_FRESNEL * UM,
    ) + gfem.diffraction.floquet_ports(
        bare, "bottom", FREQUENCY, wave_vector=k, polarization=polarization
    )
    model = bare.replace(ports=ports)
    eps = complex(model._face("bottom", "test").values(FREQUENCY)[0][0])
    problem = gfem.Driven(
        [FREQUENCY],
        polarization=polarization,
        wave_vector=k,
        excite=["top (0, 0) " + port],
    )
    options = gfem.SolverOptions(order=3, linear_solver="direct", threads=1)
    result = gfem.solve(model, problem, options=options)
    return model, result, eps, port


#: Measured at p = 3 on the 6 x 10 mesh, over both fields and the four kinds at 30
#: degrees, and the loss tangent over 0, 30 and 60 degrees: |r - r_F| at most
#: 2.8e-6, |T - T_F| at most 7.7e-6 (the discretization error of a wave
#: attenuated by e^{-1} over the cell, falling by 150 for one more order). The
#: gates are three times those, rounded; a wrong admittance or a dropped loss
#: term moves r by its size, 1e-1.
LOSSY_R_GATE = 1e-5
LOSSY_T_GATE = 3e-5


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
@pytest.mark.parametrize(
    "kind",
    [
        "a loss tangent",
        "a conductivity",
        "a complex uniform field",
        "a permittivity law",
    ],
)
def test_an_absorbing_substrate_reflects_fresnel(fresnel_mesh, polarization, kind):
    _, result, eps, port = _lossy_cell(
        fresnel_mesh, polarization, _substrates()[kind], THETA_LOSSY
    )
    # the face's value is the stated one; for the Drude law, with the plasma
    # and damping frequencies 0.5 and 0.3 of the wave's, it is
    # 1 - 0.25 / (1 - 0.3i) (loss a negative imaginary part): the check that the
    # value read back is the law's, not a default
    expected = 1 - 0.25 / (1 - 0.3j) if kind == "a permittivity law" else EPS_LOSSY
    assert eps == pytest.approx(expected, abs=1e-12)
    r, flux = _fresnel_lossy(polarization, THETA_LOSSY, eps, H_FRESNEL * UM)
    s = result.s
    top = f"top (0, 0) {port}"
    assert abs(complex(s[top, top][0]) - r) <= LOSSY_R_GATE
    # the power the substrate line carries: |S|^2 of the power wave
    bottom = f"bottom (0, 0) {port}"
    assert abs(abs(complex(s[bottom, top][0])) ** 2 - flux) <= LOSSY_T_GATE
    # the other orders of a flat interface carry nothing: the mesh is invariant
    # along the pair, so they vanish up to the round-off of the direct solve,
    # measured below 3.2e-16 on a unit-scale S (the gate is 1e-12, 3000 times
    # that); the coupling through a discretization error would be of order 1e-3
    others = [n for n in s.ports if n not in (top, bottom) and n.startswith("bottom")]
    assert others
    for name in others:
        assert abs(complex(s[name, top][0])) <= 1e-12


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
@pytest.mark.parametrize("theta_deg", [0.0, 30.0, 60.0])
def test_an_absorbing_substrate_balances_power_with_absorptance(
    fresnel_mesh, polarization, theta_deg
):
    theta = math.radians(theta_deg)
    model, result, eps, port = _lossy_cell(
        fresnel_mesh, polarization, _substrates()["a loss tangent"], theta
    )
    balance = gfem.diffraction.power_balance(
        result, "top", polarization=port, model=model
    )
    r, flux = _fresnel_lossy(polarization, theta, eps, H_FRESNEL * UM)
    total = float(
        np.asarray(balance.reflectance + balance.transmittance + balance.absorptance)[0]
    )
    # absorptance is 1 - R - T, so the sum is 1 to round-off (a few eps)
    assert abs(total - 1.0) <= 1e-12
    # the reflectance and the substrate's loss against the analytic ones: the
    # slab between the interface and the line absorbs 1 - |r|^2 - T_F; measured
    # 7e-6 at most (p = 3), gate three times, rounded
    assert abs(float(balance.reflectance[0]) - abs(r) ** 2) <= LOSSY_R_GATE
    assert abs(float(balance.absorptance[0]) - (1 - abs(r) ** 2 - flux)) <= LOSSY_T_GATE
    assert float(balance.absorptance[0]) > 0.5  # a lossy medium, not a defect


# --- a lossless ridge grating --------------------------------------------------------

A_GRATING = 1.2  # um: orders -1, 0 propagate in air and -2 .. 1 in the glass
THETA_GRATING = math.radians(20.0)


@pytest.fixture(scope="module")
def grating_mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("grating") / "cell.msh"
    # 12 x 10 elements of 0.1 um; a ridge 0.5 um wide and 0.2 um high
    return gfem.Mesh.from_gmsh(
        _write_cell(path, a=A_GRATING, nx=12, ny=10, ridge=(0.5, 0.2)),
        length_unit="um",
    )


def _grating(mesh, polarization):
    """The grating, its declared ports and the solve at 20 degrees."""
    bare = _model(mesh, [], ridge=True)
    k = bare.bloch_wave_vector("top", FREQUENCY, theta=THETA_GRATING)
    ports = [
        port
        for surface in ("top", "bottom")
        for port in gfem.diffraction.floquet_ports(
            bare, surface, FREQUENCY, wave_vector=k, polarization=polarization
        )
    ]
    model = bare.replace(ports=ports)
    options = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)
    problem = gfem.Driven([FREQUENCY], polarization=polarization, wave_vector=k)
    return model, ports, gfem.solve(model, problem, options=options)


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_a_lossless_grating_conserves_power(grating_mesh, polarization):
    model, ports, result = _grating(grating_mesh, polarization)
    pol = PORT_POLARIZATION[polarization]
    # the propagating orders: -1, 0 in the air and -2 .. 1 in the glass
    assert sorted(p.order[0] for p in ports if p.surface == "top") == [-1, 0]
    assert sorted(p.order[0] for p in ports if p.surface == "bottom") == [
        -2,
        -1,
        0,
        1,
    ]
    assert {p.polarization for p in ports} == {pol}
    balance = gfem.diffraction.power_balance(
        result, "top", polarization=pol, model=model
    )
    total = np.asarray(
        balance.reflectance + balance.transmittance + balance.absorptance
    )
    # absorptance is 1 - R - T, so the sum is 1 to round-off, ~1e3 * 2.2e-16
    # (measured below 1e-14), with two orders left for another BLAS
    np.testing.assert_allclose(total, 1.0, rtol=0, atol=1e-12)
    # the lossless cell's absorptance is the discretization's power defect
    # (p = 2, 12 elements per period): measured 1.6e-6 (Ez) and 1.0e-6 (Hz),
    # gate 1e-5; a dropped row or a wrong weight moves it by the smallest
    # efficiency of the six orders, at least 1e-2
    assert float(np.abs(np.asarray(balance.absorptance)).max()) <= 1e-5


# --- native against the slab ---------------------------------------------------------

#: Measured gap |S_native - S_slab| of every port of the excited top order 0, at
#: p = 2 on the ridge grating (elements 0.1 um, the slab one element thick), over
#: both fields and 0 and 20 degrees: at most 4.7e-3 (complex; both discretize the
#: same wave with different meshes, the slab with tetrahedra). The gate is three
#: times that, rounded. A wrong order, polarization map or sign moves S by its
#: size, 1e-1.
SLAB_GATE = 1.5e-2


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
@pytest.mark.parametrize("theta_deg", [0.0, 20.0])
def test_a_native_cell_matches_the_same_section_read_as_a_slab(
    tmp_path, grating_mesh, polarization, theta_deg
):
    theta = math.radians(theta_deg)
    port = PORT_POLARIZATION[polarization]
    bare = _model(grating_mesh, [], ridge=True)
    k = bare.bloch_wave_vector("top", FREQUENCY, theta=theta)
    ports = [
        p
        for surface in ("top", "bottom")
        for p in gfem.diffraction.floquet_ports(
            bare, surface, FREQUENCY, wave_vector=k, polarization=polarization
        )
    ]
    options = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)
    excite = ["top (0, 0) " + port]
    native = gfem.solve(
        bare.replace(ports=ports),
        gfem.Driven([FREQUENCY], polarization=polarization, wave_vector=k),
        options=options,
    ).s
    path = _write_cell(
        tmp_path / "cell.msh", a=A_GRATING, nx=12, ny=10, ridge=(0.5, 0.2)
    )
    slab_mesh = gfem.Mesh.from_gmsh_cross_section(path, length_unit="um")
    slab = gfem.Model(
        slab_mesh,
        materials=_materials(ridge=True),
        boundaries=[
            gfem.Periodic(("left", "right")),
            gfem.Periodic(("front", "back")),
        ],
        ports=[
            gfem.FloquetPort(p.name, p.surface, order=p.order, polarization=port)
            for p in ports
        ],
    )
    ks = slab.bloch_wave_vector("top", FREQUENCY, theta=theta, phi=0.0)
    other = gfem.solve(
        slab, gfem.Driven([FREQUENCY], wave_vector=ks), options=options
    ).s
    names = [p.name for p in ports]
    a = np.array([complex(native[n, excite[0]][0]) for n in names])
    b = np.array([complex(other[n, excite[0]][0]) for n in names])
    assert np.abs(a - b).max() <= SLAB_GATE


# --- sweeps, orders and efficiencies -----------------------------------------------


def test_a_sweep_at_a_fixed_bloch_vector_follows_fresnel(fresnel_mesh):
    # kx fixed at the 30 degree value of the centre frequency, three frequencies
    # 0.9 to 1.1 f0 (the order 0 propagates in both media at all of them): S at
    # each is Fresnel at its own wave number, within the p = 2 gate of the
    # single-frequency test (measured 1.1e-3 at the ends)
    model = _model(fresnel_mesh, _ports("TE", offset=H_FRESNEL * UM))
    k = model.bloch_wave_vector("top", FREQUENCY, theta=math.radians(30.0))
    frequencies = [0.9 * FREQUENCY, FREQUENCY, 1.1 * FREQUENCY]
    problem = gfem.Driven(frequencies, polarization="Ez", wave_vector=k, excite=["R0"])
    options = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)
    s = gfem.solve(model, problem, options=options).s
    for i, f in enumerate(frequencies):
        r, t = _fresnel("Ez", 0.0, f, kx=k[0])
        assert abs(complex(s["R0", "R0"][i]) - r) <= FRESNEL_GATES[2]
        assert abs(complex(s["T0", "R0"][i]) - t) <= FRESNEL_GATES[2]


def test_a_fixed_angle_sweep_is_refused_by_name(fresnel_mesh):
    model = _model(fresnel_mesh, _ports("TE", offset=H_FRESNEL * UM))
    k = model.bloch_wave_vector("top", FREQUENCY, theta=math.radians(30.0))
    problem = gfem.Driven(
        [0.9 * FREQUENCY, FREQUENCY],
        polarization="Ez",
        wave_vector=k,
        wave_vector_frequency=FREQUENCY,
    )
    with pytest.raises(NotImplementedError, match="wave_vector_frequency"):
        gfem.solve(model, problem)


def test_the_bloch_vector_and_the_orders_of_a_2d_cell(fresnel_mesh):
    model = _model(fresnel_mesh, [])
    theta = math.radians(30.0)
    kx, ky, kz = model.bloch_wave_vector("top", FREQUENCY, theta=theta)
    assert kx == pytest.approx(K0 * math.sin(theta), rel=1e-14)
    # the wave vector lies along the pair: the other components are the unit
    # vectors' round-off times k0 sin(theta), about 1e-16 k0; the gate is
    # 1e-12 k0
    assert ky == pytest.approx(0.0, abs=1e-12 * K0)
    assert kz == pytest.approx(0.0, abs=1e-12 * K0)
    # phi = pi: the other way along the pair
    kx_pi, *_ = model.bloch_wave_vector("top", FREQUENCY, theta=theta, phi=math.pi)
    assert kx_pi == pytest.approx(-kx, rel=1e-12)
    # a = 0.6 um, lambda = 1 um, kx/k0 = 0.5: order m has kx_m/k0 = 0.5 + 1.667 m,
    # so only m = 0 propagates in air; in the glass (n = 1.5) m = 0 and -1
    # (|0.5 - 1.667| = 1.167 < 1.5)
    k = (kx, ky, kz)
    assert tuple(model.propagating_orders("top", FREQUENCY, wave_vector=k)) == ((0, 0),)
    assert sorted(model.propagating_orders("bottom", FREQUENCY, wave_vector=k)) == [
        (-1, 0),
        (0, 0),
    ]


def test_an_azimuth_out_of_the_plane_of_the_pair_is_refused(fresnel_mesh):
    model = _model(fresnel_mesh, [])
    with pytest.raises(NotImplementedError, match="slab"):
        model.bloch_wave_vector("top", FREQUENCY, theta=0.3, phi=math.pi / 2)


def test_the_efficiencies_of_a_2d_grating_read_s(grating_mesh):
    model, ports, result = _grating(grating_mesh, "Ez")
    eff = gfem.diffraction.efficiencies(result, "top", polarization="TE", model=model)
    values = np.asarray(eff.values)[0]
    assert len(eff.rows) == len(ports) == 6
    assert all(pol == "TE" for _, _, pol in eff.rows)
    # a row is |S|^2 of the incident column of the order read: the same product
    # in two orders of evaluation, so equal to a few eps
    column = "top (0, 0) TE"
    for k, (surface, order, pol) in enumerate(eff.rows):
        name = f"{surface} {order} {pol}"
        np.testing.assert_allclose(
            values[k], abs(complex(result.s[name, column][0])) ** 2, rtol=1e-12
        )
    # their sum is the power the cell does not absorb: 1 to the discretization
    # defect of the balance test (1.6e-6 measured, gate 1e-5)
    assert abs(values.sum() - 1.0) <= 1e-5


# --- refusals ------------------------------------------------------------------------


def test_an_order_off_the_axis_of_the_pair_is_refused(fresnel_mesh):
    with pytest.raises(ValueError, match=r"order \(0, 1\)"):
        _model(
            fresnel_mesh,
            [gfem.FloquetPort("R", "top", order=(0, 1), polarization="TE")],
        )


@pytest.mark.parametrize(("polarization", "port"), [("Ez", "TM"), ("Hz", "TE")])
def test_a_port_of_the_other_polarization_is_refused(fresnel_mesh, polarization, port):
    model = _model(fresnel_mesh, _ports(port, offset=H_FRESNEL * UM))
    k = model.bloch_wave_vector("top", FREQUENCY, theta=0.0)
    with pytest.raises(ValueError, match=PORT_POLARIZATION[polarization]):
        gfem.solve(
            model, gfem.Driven([FREQUENCY], polarization=polarization, wave_vector=k)
        )


def test_the_declared_ports_of_a_2d_cell_name_the_field(fresnel_mesh):
    model = _model(fresnel_mesh, [])
    with pytest.raises(ValueError, match="polarization"):
        gfem.diffraction.floquet_ports(
            model, "top", FREQUENCY, wave_vector=(0.0, 0.0, 0.0)
        )


def test_a_floquet_port_on_a_2d_cell_refuses_other_problems(fresnel_mesh):
    model = _model(fresnel_mesh, _ports("TE", offset=H_FRESNEL * UM))
    with pytest.raises(NotImplementedError, match="Floquet"):
        gfem.solve(model, gfem.Eigenmode(FREQUENCY))


def test_a_floquet_port_on_a_2d_cell_without_a_pair_is_refused(fresnel_mesh):
    with pytest.raises(ValueError, match=r"no gfem\.Periodic pair"):
        gfem.Model(
            fresnel_mesh,
            materials=_materials(),
            ports=_ports("TE"),
        )


# --- more refusals: what a 2D cell does not do yet -----------------------------------

SLAB_REMEDY = "from_gmsh_cross_section"


@pytest.fixture(scope="module")
def solved_cell(fresnel_mesh):
    """A lossless interface cell, its model and its normal-incidence result."""
    model = _model(fresnel_mesh, _ports("TE", offset=H_FRESNEL * UM))
    return model, _s(model, "Ez", 0.0, order=2)


def test_conical_incidence_is_refused_with_the_slab_remedy(fresnel_mesh):
    model = _model(fresnel_mesh, _ports("TE", offset=H_FRESNEL * UM))
    kx = K0 * math.sin(math.radians(30.0))
    problem = gfem.Driven(
        [FREQUENCY], polarization="Ez", wave_vector=(kx, 0.0, 0.1 * K0)
    )
    with pytest.raises(NotImplementedError, match=SLAB_REMEDY):
        gfem.solve(model, problem)


def test_two_pairs_are_refused_with_the_slab_remedy(fresnel_mesh):
    with pytest.raises(NotImplementedError, match="periodic pairs"):
        gfem.Model(
            fresnel_mesh,
            materials=_materials(),
            boundaries=[
                gfem.Periodic(("left", "right")),
                gfem.Periodic(("bottom", "top")),
            ],
        )


def test_a_layered_half_space_is_refused(fresnel_mesh):
    background = gfem.Background(
        [gfem.Material(), gfem.Material(eps_r=2.0)], interfaces=[0.5 * UM]
    )
    with pytest.raises(NotImplementedError, match="layered exterior"):
        gfem.Model(
            fresnel_mesh,
            materials=_materials(),
            boundaries=[gfem.Periodic(("left", "right"))],
            ports=_ports("TE"),
            background=background,
        )


@pytest.mark.parametrize(
    "eps_r",
    [(2.25, 3.0, 2.25), (2.25, 2.25, 3.0)],
    ids=["uniaxial about the face normal", "different along the invariant axis"],
)
def test_an_anisotropic_half_space_is_refused(fresnel_mesh, eps_r):
    materials = {**_materials(), "glass": gfem.Material(eps_r=eps_r)}
    with pytest.raises(NotImplementedError, match="2D"):
        gfem.Model(
            fresnel_mesh,
            materials=materials,
            boundaries=[gfem.Periodic(("left", "right"))],
            ports=_ports("TE"),
        )


def _radiating_cell(mesh):
    return gfem.Model(
        mesh,
        materials=_materials(),
        boundaries=[
            gfem.Periodic(("left", "right")),
            gfem.Absorbing("top"),
            gfem.Absorbing("bottom"),
        ],
        background=gfem.Material(),
    )


@pytest.mark.parametrize(
    "source",
    [
        gfem.PlaneWave("wave", theta=math.pi / 2, phi=-math.pi / 2, polarization="TM"),
        gfem.ElectricDipole("dipole", position=(0.3 * UM, 0.2 * UM), moment=(0, 0, 1)),
    ],
    ids=["a plane wave", "a line dipole"],
)
def test_a_source_on_a_2d_periodic_cell_is_refused(fresnel_mesh, source):
    problem = gfem.Driven([FREQUENCY], polarization="Ez", sources=source)
    with pytest.raises(NotImplementedError, match="periodic"):
        gfem.solve(_radiating_cell(fresnel_mesh), problem)


def test_an_incident_field_on_a_2d_periodic_cell_is_refused(fresnel_mesh):
    source = gfem.IncidentField("field", lambda p: np.zeros((len(p), 3)))
    problem = gfem.Driven([FREQUENCY], polarization="Ez", sources=source)
    with pytest.raises(NotImplementedError, match="periodic"):
        gfem.solve(_radiating_cell(fresnel_mesh), problem)


def test_jones_is_refused_on_a_2d_cell(solved_cell):
    model, result = solved_cell
    with pytest.raises(NotImplementedError, match=r"jones.*2D"):
        gfem.diffraction.jones(result, "top", "top", model=model)


def test_effective_medium_is_refused_on_a_2d_cell(solved_cell):
    model, result = solved_cell
    with pytest.raises(NotImplementedError, match=r"effective_medium.*2D"):
        gfem.diffraction.effective_medium(result, "top", "bottom", model=model)


def test_angle_sweep_is_refused_on_a_2d_cell(solved_cell):
    model, _ = solved_cell
    with pytest.raises(NotImplementedError, match=r"angle_sweep.*2D"):
        gfem.diffraction.angle_sweep(
            model, [FREQUENCY], surface="top", theta=[0.1], phi=[0.0]
        )


def test_cell_response_is_refused_on_a_2d_cell(solved_cell):
    model, _ = solved_cell
    with pytest.raises(NotImplementedError, match=r"cell_response.*2D"):
        gfem.diffraction.cell_response(
            lambda _p, _dp: model, [0.0], frequency=[FREQUENCY], excite=["R0"]
        )


def test_the_emissivity_readers_are_refused_on_a_2d_cell(solved_cell):
    model, result = solved_cell
    rule = gfem.diffraction.hemisphere(2, 2)
    with pytest.raises(NotImplementedError, match=r"emissivity.*2D"):
        gfem.diffraction.emissivity(result, model=model)
    with pytest.raises(NotImplementedError, match=r"hemispherical_emissivity.*2D"):
        gfem.diffraction.hemispherical_emissivity(result, rule, model=model)


def test_a_cascade_of_2d_cells_is_refused(solved_cell):
    _, result = solved_cell
    with pytest.raises(NotImplementedError, match=r"cascade.*2D"):
        gfem.cascade([result, result], {"s": 0.1 * UM})


def test_a_floquet_section_is_not_declared_on_a_2d_cell(fresnel_mesh):
    bare = _model(fresnel_mesh, [])
    k = bare.bloch_wave_vector("top", FREQUENCY, theta=0.0)
    with pytest.raises(NotImplementedError, match=r"section=.*2D"):
        gfem.diffraction.floquet_ports(
            bare,
            "bottom",
            FREQUENCY,
            wave_vector=k,
            polarization="Ez",
            allow_evanescent=True,
            section="s",
        )


def test_an_eigenmode_solve_on_a_2d_periodic_cell_is_refused(fresnel_mesh):
    with pytest.raises(NotImplementedError, match="2D"):
        gfem.solve(
            _model(fresnel_mesh, []), gfem.Eigenmode(FREQUENCY, polarization="Ez")
        )


def test_the_mesh_refinement_and_estimate_are_refused_on_a_2d_cell(solved_cell):
    model, result = solved_cell
    problem = gfem.Driven([FREQUENCY], polarization="Ez")
    with pytest.raises(NotImplementedError, match=r"refine_mesh.*gmsh"):
        gfem.refine_mesh(model, problem)
    with pytest.raises(NotImplementedError, match=r"error_estimate.*gmsh"):
        gfem.error_estimate(result, gfem.FieldEstimator(), model=model)


def test_a_fixed_angle_sweep_names_the_single_frequency_remedy(fresnel_mesh):
    model = _model(fresnel_mesh, _ports("TE", offset=H_FRESNEL * UM))
    k = model.bloch_wave_vector("top", FREQUENCY, theta=0.3)
    problem = gfem.Driven(
        [FREQUENCY, 1.1 * FREQUENCY],
        polarization="Ez",
        wave_vector=k,
        wave_vector_frequency=FREQUENCY,
    )
    with pytest.raises(NotImplementedError, match="one frequency per Driven"):
        gfem.solve(model, problem)


# --- a PEC line against the pair, and the lowest order -------------------------------


@pytest.fixture(scope="module")
def split_mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("split") / "cell.msh"
    return gfem.Mesh.from_gmsh(
        _write_cell(path, a=A_FRESNEL, nx=6, ny=10, split=True), length_unit="um"
    )


def test_a_pec_line_meeting_the_pair_at_twin_points_is_admitted(split_mesh):
    # PEC on both halves of the bottom line meets the left and right lines at
    # twin points (0, -0.5) and (a, -0.5): the cell is a mirror under the glass
    model = gfem.Model(
        split_mesh,
        materials=_materials(),
        boundaries=[
            gfem.Periodic(("left", "right")),
            gfem.PEC("bottom_a"),
            gfem.PEC("bottom_b"),
        ],
        ports=[
            gfem.FloquetPort(
                "R0", "top", order=(0, 0), polarization="TE", offset=H_FRESNEL * UM
            )
        ],
    )
    s = _s(model, "Ez", math.radians(30.0), order=3, excite=["R0"]).s
    # a mirror reflects all the power into the one order of the air: |S| = 1,
    # to the discretization defect of the lossless balance test (1.6e-6
    # measured there at p = 2; gate 1e-5)
    assert abs(abs(complex(s["R0", "R0"][0])) - 1.0) <= 1e-5


def test_a_pec_line_meeting_one_side_of_the_pair_only_is_refused(split_mesh):
    with pytest.raises(ValueError, match=r"PEC 'bottom_a' meets 'left'"):
        gfem.Model(
            split_mesh,
            materials=_materials(),
            boundaries=[gfem.Periodic(("left", "right")), gfem.PEC("bottom_a")],
        )


def test_an_hz_solve_at_the_lowest_order_converges_to_fresnel_as_h_squared(tmp_path):
    # Linear elements have an O(h^2) error: halving the element (6 x 10 to
    # 12 x 20) divides |S - Fresnel| by 4. Measured at 30 degrees in Hz: the
    # reflection 3.6e-2 -> 8.9e-3 (ratio 4.1) and the transmission 1.3e-1 ->
    # 3.3e-2 (ratio 3.8). The ratio gate 3 leaves a quarter of the asymptotic 4 for
    # the pre-asymptotic range; the absolute gate on the fine mesh is three times
    # its measured maximum (3.3e-2), rounded. A missing periodic coupling or a
    # wrong edge orientation would not converge at all.
    theta = math.radians(30.0)
    r, t = _fresnel("Hz", theta)
    errors = []
    for nx, ny in ((6, 10), (12, 20)):
        path = tmp_path / f"cell{nx}.msh"
        mesh = gfem.Mesh.from_gmsh(
            _write_cell(path, a=A_FRESNEL, nx=nx, ny=ny), length_unit="um"
        )
        model = _model(mesh, _ports("TM", offset=H_FRESNEL * UM))
        s = _s(model, "Hz", theta, order=1, excite=["R0"]).s
        errors.append(
            (
                abs(complex(s["R0", "R0"][0]) - r),
                abs(complex(s["T0", "R0"][0]) - t),
            )
        )
    for coarse, fine in zip(*errors, strict=True):
        assert fine <= coarse / 3
        assert fine <= 0.1


# --- wave impedance of an order and a kept evanescent order --------------------------

#: The incidence of the impedance test: 30 degrees, in the air and in the glass.
THETA_Z = math.radians(30.0)


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_the_reference_impedance_of_an_order_and_a_kept_evanescent_port(
    fresnel_mesh, polarization
):
    r"""$Z_\mathrm{ref}$ is $\eta/\cos\theta$ (TE) or $\eta\cos\theta$ (TM).

    $\eta = \eta_0/n$ and $\theta$ the angle in the medium of the line. The
    table's $Z$ is an expression of a few operations on numbers of order 1
    to $10^3$ ($\eta_0$ and $\gamma$), the closed form another few: they differ
    by some units of round-off, $10^{-15}$ relative, and the gate is $10^{-12}$.
    Order 1 of this cell ($k_x/k_0 = 0.5 + 1/0.6 = 2.17$) is evanescent in the
    air and in the glass ($n = 1.5$), and the kept port of it solves, reads a
    complex row and has no reference impedance.
    """
    port = PORT_POLARIZATION[polarization]
    ports = [
        *_ports(port, offset=H_FRESNEL * UM),
        gfem.FloquetPort(
            "K1",
            "top",
            order=(1, 0),
            polarization=port,
            allow_evanescent=True,
        ),
    ]
    model = _model(fresnel_mesh, ports)
    result = _s(model, polarization, THETA_Z, excite=["R0"])
    s = result.s
    eta0 = math.sqrt(const.mu_0 / const.epsilon_0)
    sin_t = math.sin(THETA_Z)
    for name, n in (("R0", 1.0), ("T0", math.sqrt(EPS_GLASS))):
        cos_t = math.sqrt(1 - (sin_t / n) ** 2)
        expected = eta0 / n / cos_t if polarization == "Ez" else eta0 / n * cos_t
        z = np.asarray(s.z_ref)[0, s.ports.index(name)]
        assert complex(z) == pytest.approx(expected, rel=1e-12, abs=0)
        assert bool(np.asarray(result.diffraction_orders[name].propagating)[0])
    kept = result.diffraction_orders["K1"]
    assert not bool(np.asarray(kept.propagating)[0])
    assert np.isnan(np.asarray(s.z_ref)[0, s.ports.index("K1")])
    assert np.isfinite(np.asarray(s.values)).all()
    # the kept pseudo-wave is complex where the order decays
    assert abs(complex(s["K1", "R0"][0])) > 0


def test_a_floquet_line_with_both_ends_on_one_line_of_the_pair_is_refused_by_name():
    # a line cannot lie on a line of the pair (one condition per surface), so the
    # rim check is driven on its inputs: a segment from node 0 to node 1, both
    # on the pair's first line, the second line holding nodes 2 and 3
    pair = types.SimpleNamespace(
        first="left",
        second="right",
        first_nodes=np.array([0, 1]),
        second_nodes=np.array([2, 3]),
    )
    nodes = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    model = types.SimpleNamespace(mesh=types.SimpleNamespace(imported_nodes=nodes))
    with pytest.raises(gfem.PortGeometryError, match=r"both end points .* one line"):
        _floquet._rim_pair(model, "mid", "FloquetPort 'F'", np.array([[0, 1]]), [pair])
