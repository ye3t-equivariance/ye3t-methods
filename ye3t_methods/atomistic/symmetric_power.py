"""Optional symmetric-power feature modules for ACE and YE3T-equivariant MP workflows."""

import torch

from ye3t.api import (
    allowed_symmetric_power_outputs,
    symmetric_power_monomial_table,
    symmetric_power_output_multiplicity,
    symmetric_power_outputs_real_tesseral,
    symmetric_power_real_tesseral,
)
from ye3t.runtime import compact_symmetric_pair_product
from ye3t_methods.atomistic._record import recordclass


@recordclass(('source', 'input_L', 'power', 'output_L', 'name'), frozen = True)
class SymmetricPowerFeatureSpec:
    """One repeated-block symmetric-power feature projection."""

    def as_dict(self):
        return {
            "source": str(self.source),
            "input_L": int(self.input_L),
            "power": int(self.power),
            "output_L": int(self.output_L),
            "name": str(self.name),
        }


@recordclass(('input_L', 'power', 'output_Ls', 'multiplicities', 'term_counts', 'optimization_policy', 'coordinate_convention'), frozen = True)
class SymmetricPowerRuntimeSchedule:
    """Device/dtype agnostic runtime schedule for one collapsed repeated block."""

    coordinate_convention = "legacy_orthogonal"

    def as_dict(self):
        return {
            "input_L": int(self.input_L),
            "power": int(self.power),
            "output_Ls": tuple(int(L) for L in self.output_Ls),
            "multiplicities": tuple(int(value) for value in self.multiplicities),
            "term_counts": tuple(int(value) for value in self.term_counts),
            "optimization_policy": str(self.optimization_policy),
            "coordinate_convention": getattr(self, "coordinate_convention", "legacy_orthogonal"),
            "schedule_kind": "symmetric_power_native_repeated_block",
        }


_RUNTIME_SCHEDULE_CACHE = {}


@torch.inference_mode(False)
def build_symmetric_power_runtime_schedule(
    *,
    input_L,
    power,
    output_Ls = None,
    optimization_policy = "auto",
    include_term_counts = True,
    coordinate_convention = "canonical_normalized_blocks_v1",
):
    """Build a cached collapsed symmetric-power runtime schedule.

    The schedule describes ``Sym^power(V_input_L)`` outputs without expanding
    repeated leaves into generic heterogeneous pair products. Preparation warms
    the shared CPU coefficient tables and stores static metadata; device-local
    numerical tables remain owned by ``ye3t.runtime.symmetric_power``.
    """

    input_L = int(input_L)
    power = int(power)
    if coordinate_convention not in {"canonical_normalized_blocks_v1", "legacy_orthogonal"}:
        raise ValueError("Unknown symmetric-power coordinate_convention.")
    if output_Ls is None:
        outputs = tuple(int(L) for L in allowed_symmetric_power_outputs(power, input_L))
    else:
        allowed = set(int(L) for L in allowed_symmetric_power_outputs(power, input_L))
        outputs = tuple(int(L) for L in output_Ls)
        invalid = tuple(L for L in outputs if int(L) not in allowed and int(L) != power * input_L)
        if invalid:
            raise ValueError(f"Invalid Sym^{power}(V_{input_L}) output irreps: {invalid}.")
    key = (input_L, power, outputs, str(optimization_policy), bool(include_term_counts), str(coordinate_convention))
    cached = _RUNTIME_SCHEDULE_CACHE.get(key)
    if cached is not None:
        return cached
    multiplicities = tuple(
        int(symmetric_power_output_multiplicity(power, input_L, output_L))
        for output_L in outputs
    )
    tables = tuple(symmetric_power_monomial_table(power, input_L, output_L,
        coordinate_convention=coordinate_convention) for output_L in outputs)
    if include_term_counts:
        term_counts = tuple(int(table.term_count) for table in tables)
    else:
        term_counts = tuple(0 for _ in outputs)
    schedule = SymmetricPowerRuntimeSchedule(
        input_L=input_L,
        power=power,
        output_Ls=outputs,
        multiplicities=multiplicities,
        term_counts=term_counts,
        optimization_policy=str(optimization_policy),
        coordinate_convention=str(coordinate_convention),
    )
    object.__setattr__(schedule, "_monomial_tables", tables)
    _RUNTIME_SCHEDULE_CACHE[key] = schedule
    return schedule


def evaluate_symmetric_power_runtime_schedule(x, schedule, *, optimization_policy = None):
    """Evaluate a collapsed repeated-block symmetric-power schedule."""

    policy = str(schedule.optimization_policy if optimization_policy is None else optimization_policy)
    return symmetric_power_outputs_real_tesseral(
        x,
        int(schedule.power),
        int(schedule.input_L),
        schedule.output_Ls,
        optimization_policy=policy,
        coordinate_convention=getattr(schedule, "coordinate_convention", "legacy_orthogonal"),
        monomial_tables=getattr(schedule, "_monomial_tables", None),
    )


def compact_symmetric_square(x, backend="auto"):
    """Evaluate the normalized compact coordinate ``Sym^2`` building block."""

    return compact_symmetric_pair_product(x, x, backend=backend)


class SymmetricPowerFeatureProjector(torch.nn.Module):
    """Autograd-compatible repeated-block symmetric-power feature projector."""

    @torch.inference_mode(False)
    def __init__(self, specs, *, optimization_policy = "auto",
                 coordinate_convention = "canonical_normalized_blocks_v1"):
        super().__init__()
        self.specs = tuple(specs)
        self.optimization_policy = str(optimization_policy)
        if coordinate_convention not in {"canonical_normalized_blocks_v1", "legacy_orthogonal"}:
            raise ValueError("Unknown symmetric-power coordinate_convention.")
        self.coordinate_convention = str(coordinate_convention)
        self._monomial_tables = tuple(
            symmetric_power_monomial_table(int(spec.power), int(spec.input_L), int(spec.output_L),
                coordinate_convention=self.coordinate_convention) for spec in self.specs)

    def forward(self, features_by_L, *, optimization_policy = None):
        policy = self.optimization_policy if optimization_policy is None else str(optimization_policy)
        outputs = []
        for index, spec in enumerate(self.specs):
            x = features_by_L[int(spec.input_L)]
            value = symmetric_power_real_tesseral(
                x,
                int(spec.power),
                int(spec.input_L),
                int(spec.output_L),
                optimization_policy=policy,
                coordinate_convention=getattr(self, "coordinate_convention", "legacy_orthogonal"),
                monomial_table=(None if not hasattr(self, "_monomial_tables") else self._monomial_tables[index]),
            )
            outputs.append(value.reshape(value.shape[0], -1))
        if not outputs:
            first = next(iter(features_by_L.values()))
            return torch.zeros((first.shape[0], 0), dtype=first.dtype, device=first.device)
        return torch.cat(outputs, dim=-1)

    def feature_dim(self):
        dim = 0
        for spec in self.specs:
            dim += symmetric_power_output_multiplicity(
                int(spec.power), int(spec.input_L), int(spec.output_L)) * (2 * int(spec.output_L) + 1)
        return int(dim)

    def as_dict(self):
        return {
            "optimization_policy": str(self.optimization_policy),
            "coordinate_convention": getattr(self, "coordinate_convention", "legacy_orthogonal"),
            "feature_dim": self.feature_dim(),
            "specs": [spec.as_dict() for spec in self.specs],
        }


def symmetric_power_specs_from_summary(summary, *, output_selector = "max", max_groups = 1):
    """Build feature specs from a repeated-block kernel summary."""
    specs = []
    for index, group in enumerate(summary.groups[: int(max_groups)]):
        outputs = tuple(int(value) for value in group.outputs)
        if not outputs:
            continue
        if output_selector == "all":
            chosen_outputs = outputs
        elif output_selector == "min":
            chosen_outputs = (min(outputs),)
        else:
            chosen_outputs = (max(outputs),)
        for output_L in chosen_outputs:
            specs.append(
                SymmetricPowerFeatureSpec(
                    source=str(group.source),
                    input_L=int(group.input_L),
                    power=int(group.power),
                    output_L=int(output_L),
                    name=f"{group.source}:sym{group.power}_L{group.input_L}_to_L{output_L}_{index}",
                )
            )
    return tuple(specs)


def build_symmetric_power_feature_projector(
    summary,
    *,
    output_selector = "max",
    max_groups = 1,
    optimization_policy = "auto",
    coordinate_convention = "canonical_normalized_blocks_v1",
):
    """Build an optional symmetric-power feature projector from a schedule summary."""
    return SymmetricPowerFeatureProjector(
        symmetric_power_specs_from_summary(
            summary,
            output_selector=output_selector,
            max_groups=max_groups,
        ),
        optimization_policy=optimization_policy,
        coordinate_convention=coordinate_convention,
    )


__all__ = [
    "SymmetricPowerFeatureSpec",
    "SymmetricPowerRuntimeSchedule",
    "SymmetricPowerFeatureProjector",
    "build_symmetric_power_runtime_schedule",
    "compact_symmetric_square",
    "evaluate_symmetric_power_runtime_schedule",
    "symmetric_power_specs_from_summary",
    "build_symmetric_power_feature_projector",
]
