"""Temperature laws: a conductivity that depends on the temperature.

`TemperatureLaw` is the value of `Material`'s ``thermal_conductivity`` or
``conductivity`` when that property follows the temperature. This module also
holds the helpers that refuse a law wherever a reader would otherwise take it
for a constant.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from gfem._checks import is_traced
from gfem._pytree import readonly, register_fields

if TYPE_CHECKING:
    from collections.abc import Iterator

#: The properties that may hold a temperature law, with the physics domains
#: whose solves read them.
LAW_PROPERTIES: dict[str, tuple[str, ...]] = {
    "thermal_conductivity": ("thermal",),
    "conductivity": ("em", "dc_conduction"),
}

_UNITS = {"thermal_conductivity": "W/(m K)", "conductivity": "S/m"}
_FORMS = ("linear", "reciprocal_linear", "power", "table")


def _number(owner: str, name: str, value: Any, *, positive: bool) -> Any:
    """A checked real parameter: a float, or ``value`` itself when traced.

    A traced value skips the check; the host re-checks the concrete law
    before it is read.
    """
    if value is None:
        raise ValueError(f"{owner}: {name} is required.")
    if is_traced(value):
        return value
    arr = np.asarray(value)
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{owner}: {name} must be a real number, got {value!r}.")
    if arr.ndim != 0:
        raise ValueError(f"{owner}: {name} must be a single number, got {value!r}.")
    x = float(arr)
    if not np.isfinite(x):
        raise ValueError(f"{owner}: {name} must be finite, got {value!r}.")
    if positive and x <= 0:
        raise ValueError(f"{owner}: {name} must be > 0, got {value!r}.")
    return x


def _values(owner: str, name: str, value: Any, n: int | None) -> Any:
    """A checked table of positive values: a read-only array, or ``value`` if traced."""
    if is_traced(value):
        return value
    if isinstance(value, jax.Array) and not np.all(np.isfinite(np.asarray(value))):
        raise ValueError(f"{owner}: {name} must be finite, got {value!r}.")
    arr = np.asarray(value)
    if arr.dtype.kind not in "iuf" or arr.ndim != 1:
        raise ValueError(f"{owner}: {name} must be a 1D list of numbers.")
    arr = arr.astype(float)
    if n is not None and arr.size != n:
        raise ValueError(
            f"{owner}: {name} has {arr.size} entries but temperatures has {n}."
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{owner}: {name} must be finite.")
    if (arr <= 0).any():
        raise ValueError(f"{owner}: {name} must all be > 0, got {value!r}.")
    return readonly(arr)


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class TemperatureLaw:
    r"""A conductivity that depends on the temperature :math:`T` (in K).

    The value of `Material`'s ``thermal_conductivity`` (W/(m K)) or
    ``conductivity`` (S/m) for a material whose property follows the
    temperature; the law is scalar, isotropic, and real. Build one with a
    classmethod, from the value :math:`v_0` at a reference temperature
    :math:`T_0`:

    .. math::

        v(T) = v_0\,[1 + \alpha\,(T - T_0)]
        \quad\text{(`linear`)},\qquad
        v(T) = \frac{v_0}{1 + \alpha\,(T - T_0)}
        \quad\text{(`reciprocal_linear`)},

    .. math::

        v(T) = v_0\,(T / T_0)^{a}
        \quad\text{(`power`)},

    or `table` (piecewise linear in :math:`T`, the end values held outside
    the table). A crystal's thermal conductivity falls as a power of
    :math:`T` (silicon, :math:`a \approx -1.3`); a metal's electrical
    conductivity is `reciprocal_linear` when its resistivity grows linearly
    with the temperature coefficient :math:`\alpha`.

    ``law(T)`` evaluates elementwise and differentiates; the parameters are
    pytree leaves, so a law inside a model is a `jax.grad` input (the
    temperatures of a table are static).

    Example:
        .. code-block:: python

            k = gfem.TemperatureLaw.power(148.0, -1.3, reference_temperature=300.0)
            si = gfem.Material(eps_r=12.1, thermal_conductivity=k)
            k(400.0)  # 148 * (400 / 300) ** -1.3

    Raises:
        ValueError: ``value`` or ``reference_temperature`` is not a finite
            number > 0, ``coefficient`` or ``exponent`` is not finite, a
            table has fewer than two temperatures, temperatures that are not
            finite, > 0 and strictly increasing, or values that are not > 0.
    """

    form: str
    value: Any = None
    coefficient: Any = None
    exponent: Any = None
    reference_temperature: Any = None
    temperatures: tuple[float, ...] | None = None
    values: Any = None

    def __post_init__(self) -> None:
        form = self.form
        owner = f"TemperatureLaw.{form}"
        if form not in _FORMS:
            raise ValueError(
                f"TemperatureLaw: unknown form {form!r}; build one with "
                "TemperatureLaw.linear, .reciprocal_linear, .power or .table."
            )
        if form == "table":
            self._init_table(owner)
            return
        for name in ("value", "reference_temperature"):
            object.__setattr__(
                self, name, _number(owner, name, getattr(self, name), positive=True)
            )
        name = "exponent" if form == "power" else "coefficient"
        object.__setattr__(
            self, name, _number(owner, name, getattr(self, name), positive=False)
        )

    def _init_table(self, owner: str) -> None:
        if self.temperatures is None or self.values is None:
            raise ValueError(f"{owner}: temperatures and values are required.")
        if is_traced(self.temperatures):
            raise ValueError(
                f"{owner}: temperatures are static (not traced); only the "
                "values are differentiable."
            )
        t = np.asarray(self.temperatures)
        if t.dtype.kind not in "iuf" or t.ndim != 1:
            raise ValueError(f"{owner}: temperatures must be a 1D list of numbers (K).")
        t = t.astype(float)
        if t.size < 2:
            raise ValueError(f"{owner}: a table needs at least 2 temperatures.")
        if not np.isfinite(t).all() or t[0] <= 0:
            raise ValueError(f"{owner}: temperatures must be finite and > 0 K.")
        if not (np.diff(t) > 0).all():
            raise ValueError(f"{owner}: temperatures must be strictly increasing.")
        object.__setattr__(self, "temperatures", tuple(float(x) for x in t))
        object.__setattr__(
            self, "values", _values(owner, "values", self.values, t.size)
        )

    # ---- constructors -----------------------------------------------------

    @classmethod
    def linear(
        cls, value: float, coefficient: float, *, reference_temperature: float
    ) -> TemperatureLaw:
        r"""The law :math:`v(T) = v_0\,[1 + \alpha\,(T - T_0)]`.

        Args:
            value: :math:`v_0` at the reference temperature, in the unit of
                the property; > 0.
            coefficient: :math:`\alpha` in 1/K.
            reference_temperature: :math:`T_0` in K; > 0.
        """
        return cls(
            form="linear",
            value=value,
            coefficient=coefficient,
            reference_temperature=reference_temperature,
        )

    @classmethod
    def reciprocal_linear(
        cls, value: float, coefficient: float, *, reference_temperature: float
    ) -> TemperatureLaw:
        r"""The law :math:`v(T) = v_0 / [1 + \alpha\,(T - T_0)]`.

        The electrical conductivity of a metal whose resistivity
        :math:`1/v` has the temperature coefficient :math:`\alpha`.

        Args:
            value: :math:`v_0` at the reference temperature, in the unit of
                the property; > 0.
            coefficient: :math:`\alpha` in 1/K.
            reference_temperature: :math:`T_0` in K; > 0.
        """
        return cls(
            form="reciprocal_linear",
            value=value,
            coefficient=coefficient,
            reference_temperature=reference_temperature,
        )

    @classmethod
    def power(
        cls, value: float, exponent: float, *, reference_temperature: float
    ) -> TemperatureLaw:
        r"""The law :math:`v(T) = v_0\,(T / T_0)^{a}`.

        Args:
            value: :math:`v_0` at the reference temperature, in the unit of
                the property; > 0.
            exponent: :math:`a`, dimensionless (about -1.3 for the thermal
                conductivity of crystalline silicon).
            reference_temperature: :math:`T_0` in K; > 0.
        """
        return cls(
            form="power",
            value=value,
            exponent=exponent,
            reference_temperature=reference_temperature,
        )

    @classmethod
    def table(cls, temperatures: Any, values: Any) -> TemperatureLaw:
        r"""A table, linear between its points and constant outside them.

        A solve that reads the law outside ``temperatures`` warns with
        `gfem.TemperatureRangeWarning`.

        Args:
            temperatures: Strictly increasing temperatures in K, at least
                two, all > 0 (static).
            values: The property at each temperature, all > 0.
        """
        return cls(form="table", temperatures=temperatures, values=values)

    # ---- evaluation -------------------------------------------------------

    def __call__(self, temperature: Any) -> jax.Array:
        r"""The property at ``temperature`` (K): a number or an array.

        Returns:
            :math:`v(T)`, elementwise, as a `jax.Array`.
        """
        return self._evaluate(jnp.asarray(temperature, dtype=float), xp=jnp)

    def _evaluate(self, temperature: Any, *, xp: Any = np) -> Any:
        """:math:`v(T)` written once against the array namespace ``xp``."""
        t = temperature
        if self.form == "linear":
            return self.value * (
                1 + self.coefficient * (t - self.reference_temperature)
            )
        if self.form == "reciprocal_linear":
            return self.value / (
                1 + self.coefficient * (t - self.reference_temperature)
            )
        if self.form == "power":
            return self.value * (t / self.reference_temperature) ** self.exponent
        return xp.interp(t, xp.asarray(self.temperatures), xp.asarray(self.values))

    def _slope(self, temperature: Any, *, xp: Any = np) -> Any:
        r""":math:`dv/dT`, in closed form per form.

        A table's slope is that of the segment, the right one at a knot, and 0
        outside the table.
        """
        t = temperature
        if self.form == "linear":
            return self.value * self.coefficient + 0 * t
        if self.form == "reciprocal_linear":
            d = 1 + self.coefficient * (t - self.reference_temperature)
            return -self.value * self.coefficient / d**2
        if self.form == "power":
            return self.exponent * self._evaluate(t, xp=xp) / t
        knots = xp.asarray(self.temperatures)
        slopes = xp.diff(xp.asarray(self.values)) / xp.diff(knots)
        index = xp.clip(xp.searchsorted(knots, t, side="right") - 1, 0, knots.size - 2)
        inside = (t >= knots[0]) & (t < knots[-1])
        return xp.where(inside, slopes[index], 0.0)

    @property
    def _singular_temperature(self) -> float | None:
        r""":math:`T_0 - 1/\alpha`, where a linear form reaches 0 or infinity.

        ``None`` for another form, for :math:`\alpha = 0`, or for a traced
        coefficient.
        """
        if self.form not in ("linear", "reciprocal_linear"):
            return None
        if is_traced(self.coefficient) or is_traced(self.reference_temperature):
            return None
        a = float(self.coefficient)
        return None if a == 0.0 else float(self.reference_temperature) - 1.0 / a

    @property
    def _range(self) -> tuple[float, float] | None:
        """The table's temperature range, ``None`` for a closed form."""
        if self.temperatures is None:
            return None
        return self.temperatures[0], self.temperatures[-1]

    # ---- identity ---------------------------------------------------------

    def _key(self) -> tuple:
        parts: list[Any] = [self.form, self.temperatures]
        for name, v in law_leaves(self):
            if is_traced(v):
                parts.append((name, id(v)))
            else:
                parts.append((name, tuple(np.asarray(v, dtype=float).ravel().tolist())))
        return tuple(parts)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TemperatureLaw):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        def show(v: Any) -> str:
            if is_traced(v):
                return "<traced>"
            a = np.asarray(v, dtype=float)
            return repr(float(a)) if a.ndim == 0 else repr(tuple(a.tolist()))

        if self.form == "table":
            return (
                f"TemperatureLaw.table(temperatures={self.temperatures!r}, "
                f"values={show(self.values)})"
            )
        second = "exponent" if self.form == "power" else "coefficient"
        return (
            f"TemperatureLaw.{self.form}({show(self.value)}, "
            f"{second}={show(getattr(self, second))}, "
            f"reference_temperature={show(self.reference_temperature)})"
        )


def law_leaves(law: TemperatureLaw) -> Iterator[tuple[str, Any]]:
    """The ``(name, value)`` of each parameter the law's form uses."""
    for name in ("value", "coefficient", "exponent", "reference_temperature", "values"):
        v = getattr(law, name)
        if v is not None:
            yield name, v


register_fields(
    TemperatureLaw,
    ("value", "coefficient", "exponent", "reference_temperature", "values"),
)


# ---- refusals ------------------------------------------------------------


def is_temperature_law(value: Any) -> bool:
    """Whether ``value`` is a `TemperatureLaw`."""
    return isinstance(value, TemperatureLaw)


def holds_temperature_law(value: Any) -> bool:
    """Whether ``value`` is a law, or a sequence or array holding one."""
    if isinstance(value, TemperatureLaw):
        return True
    return isinstance(value, (tuple, list)) and any(
        holds_temperature_law(v) for v in value
    )


def temperature_law_regions(model: Any, prop: str) -> tuple[str, ...]:
    """The regions of ``model`` whose ``prop`` is a `TemperatureLaw`, in model order."""
    return tuple(
        region
        for region, material in model.materials.items()
        if isinstance(getattr(material, prop, None), TemperatureLaw)
    )


def temperature_law_message(prop: str, region: str, owner: str, remedy: str) -> str:
    """The one refusal text: owner, region, property, and what to do instead."""
    return (
        f"{owner}: region {region!r} gives {prop} as a gfem.TemperatureLaw "
        f"({_UNITS.get(prop, '')}), which this does not support. {remedy}"
    )


_DEFAULT_REMEDY = (
    "Give the region a constant {prop}, for example the law's value at the "
    "temperature of interest (`law(T)`)."
)


def refuse_temperature_law(
    material: Any,
    prop: str,
    region: str,
    owner: str,
    *,
    remedy: str | None = None,
) -> None:
    """Raise `NotImplementedError` if ``material``'s ``prop`` is a temperature law.

    The error names ``owner`` (the public entry that would read the property),
    the region and the property, with a remedy.
    """
    if isinstance(getattr(material, prop, None), TemperatureLaw):
        raise NotImplementedError(
            temperature_law_message(
                prop, region, owner, remedy or _DEFAULT_REMEDY.format(prop=prop)
            )
        )


def refuse_model_temperature_laws(
    model: Any, owner: str, props: tuple[str, ...] = tuple(LAW_PROPERTIES)
) -> None:
    """Raise for the first region of ``model`` holding a law on one of ``props``."""
    for prop in props:
        for region in temperature_law_regions(model, prop):
            refuse_temperature_law(model.materials[region], prop, region, owner)


# ---- the solve gate -------------------------------------------------------

_GATE_REMEDIES = {
    "DCConduction": (
        "Solve the current and the temperature together with "
        "gfem.ElectroThermal, or give the region a constant conductivity, "
        "for example `law(T)` at one temperature."
    ),
    "TransientThermal": (
        "A transient solve takes constant conductivities: give the region "
        "the law's value at a temperature of interest, or solve the steady "
        "state with gfem.SteadyThermal."
    ),
}


def _gate_remedy(problem_name: str, prop: str) -> str:
    if problem_name in _GATE_REMEDIES:
        return _GATE_REMEDIES[problem_name]
    if prop == "conductivity":
        return (
            "An electromagnetic solve takes a constant conductivity: give the "
            "region one (for example `law(T)` at the operating temperature), "
            "or, for a heater that only conducts current and heat, exclude it "
            "from the electromagnetic problem (Model(excluded={'em': ...}))."
        )
    return (
        f"This version solves no temperature-dependent {prop} here: give the "
        "region a constant value, for example the law's value at the "
        "temperature of interest."
    )


def refuse_unsupported_laws(model: Any, problem: Any, rule_class: Any) -> None:
    """Raise for a temperature law the ``problem``'s rule does not solve.

    A region holding a law on property ``p`` is refused when the problem's
    physics reads ``p`` (a thermal solve reads ``thermal_conductivity``, an
    electromagnetic or DC conduction solve reads ``conductivity``), some
    element of the region lies in that physics' domain, and the rule does not
    list ``p`` in its ``temperature_laws``. A region excluded from the
    physics (a heater left out of the optical solve) is not read, so it stays.

    Raises:
        NotImplementedError: Naming the region, the property and a remedy.
    """
    from gfem._domain import physics_of

    physics = physics_of(problem)
    solved = getattr(rule_class, "temperature_laws", frozenset())
    name = type(problem).__name__
    for prop, reads in LAW_PROPERTIES.items():
        if physics not in reads or prop in solved:
            continue
        for region in temperature_law_regions(model, prop):
            active = model._domain_of(physics).active  # noqa: SLF001
            if active[model.mesh.elements(region)].any():
                refuse_temperature_law(
                    model.materials[region],
                    prop,
                    region,
                    f"{name} solve",
                    remedy=_gate_remedy(name, prop),
                )


def refuse_em_temperature_laws(model: Any, owner: str) -> None:
    """Raise for a conductivity law in a region of the model's electromagnetic domain.

    For a public entry that reads the electromagnetic materials of a model
    without going through `gfem.solve` (a measurement or a shift of a mode
    read on the model). A region excluded from the electromagnetic problem
    (a heater only the thermal and DC problems read) stays allowed.

    Raises:
        NotImplementedError: Naming the region, the property and a remedy.
    """
    if not hasattr(model, "_domain_of"):
        # not a model: the entry's own argument check names the mistake
        return
    active = model._domain_of("em").active  # noqa: SLF001
    for region in temperature_law_regions(model, "conductivity"):
        if active[model.mesh.elements(region)].any():
            refuse_temperature_law(
                model.materials[region],
                "conductivity",
                region,
                owner,
                remedy=_gate_remedy("Driven", "conductivity"),
            )
