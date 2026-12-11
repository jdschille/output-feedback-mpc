"""Interval differentiation and gap-free polytopic covers of the CSTR map."""

from dataclasses import dataclass
from operator import add, mul, sub, truediv

import casadi as ca
import numpy as np

import model
from intervals import Interval, matmul, stack, up


@dataclass(frozen=True)
class Dual:
    """Interval value and interval gradient along the last axis."""

    value: Interval
    gradient: Interval | None = None

    def __getitem__(self, key):
        return Dual(self.value[key], None if self.gradient is None else self.gradient[key])

    def __add__(self, other):
        if self.gradient is None:
            derivative = other.gradient
        elif other.gradient is None:
            derivative = self.gradient
        else:
            derivative = self.gradient + other.gradient
        return Dual(self.value + other.value, derivative)

    def __neg__(self):
        return Dual(-self.value, None if self.gradient is None else -self.gradient)

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        if self.gradient is None:
            derivative = None if other.gradient is None else self.value * other.gradient
        elif other.gradient is None:
            derivative = self.gradient * other.value
        else:
            derivative = self.gradient * other.value + self.value * other.gradient
        return Dual(self.value * other.value, derivative)

    def __rmul__(self, scalar):
        return self * Dual(Interval.point(scalar))

    def __truediv__(self, other):
        inverse = 1.0 / other.value
        derivative = None if other.gradient is None else -other.gradient * inverse.square()
        return self * Dual(inverse, derivative)

    def exp(self):
        value = self.value.exp()
        return Dual(value, None if self.gradient is None else value * self.gradient)


def interval_field(field):
    """Run the SX operations in order, treating stored constants as exact."""
    instructions = []
    for i in range(field.n_instructions()):
        op = field.instruction_id(i)
        constant = field.instruction_constant(i) if op == ca.OP_CONST else 0.0
        instructions.append((op, field.instruction_input(i), field.instruction_output(i), constant))
    operators = {ca.OP_ADD: add, ca.OP_SUB: sub, ca.OP_MUL: mul, ca.OP_DIV: truediv}
    zero = Dual(Interval.point(0.0))

    def evaluate(state, control, disturbance):
        variables = ([state[..., 0, :], state[..., 1, :]], [control], [disturbance])
        work = [zero] * field.sz_w()
        result = [zero] * 2
        for op, args, targets, constant in instructions:
            if op == ca.OP_OUTPUT:
                result[targets[1]] = work[args[0]]
            elif op == ca.OP_CONST:
                work[targets[0]] = Dual(Interval.point(constant))
            elif op == ca.OP_INPUT:
                work[targets[0]] = variables[args[0]][args[1]]
            elif op == ca.OP_EXP:
                work[targets[0]] = work[args[0]].exp()
            elif op == ca.OP_NEG:
                work[targets[0]] = -work[args[0]]
            elif op in operators:
                work[targets[0]] = operators[op](work[args[0]], work[args[1]])
            else:
                raise ValueError(f"Unsupported CasADi operation {op}")
        return Dual(stack([r.value for r in result], axis=-2),
                    stack([r.gradient for r in result], axis=-2))

    return evaluate


physical_field = interval_field(model.physical_rhs)
energy_field = interval_field(model.energy_rhs)


def seed(box):
    """Differentiate with respect to (C_A, T_R, T_c, w)."""
    diagonal = Interval.point(np.eye(4))
    return (Dual(box[..., :2, None], diagonal[:2]),
            Dual(box[..., 2, None], diagonal[2]), Dual(box[..., 3, None], diagonal[3]))


def midpoint(box):
    return (box.lo + box.hi) / 2


def intersect(a, b):
    return Interval(np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi))


def partition(lower, upper, divisions):
    """Adjacent closed cells share the same stored edge, so there are no gaps."""
    if any(n < 1 for n in divisions):
        raise ValueError("Partition counts must be positive")
    edges = [np.linspace(a, b, n + 1)
             for a, b, n in zip(lower, upper, divisions, strict=True)]
    axes = tuple(np.arange(n) for n in divisions)
    indices = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(divisions))
    return Interval(np.column_stack([e[indices[:, i]] for i, e in enumerate(edges)]),
                    np.column_stack([e[indices[:, i] + 1] for i, e in enumerate(edges)]))


def vertices(box):
    """All entrywise corners of each interval matrix."""
    rows, cols = box.lo.shape[-2:]
    bits = ((np.arange(2**(rows * cols))[:, None] >> np.arange(rows * cols)) & 1).astype(bool)
    return np.where(bits.reshape(-1, rows, cols), box.hi[..., None, :, :], box.lo[..., None, :, :])


def hulls(jacobian, groups):
    order = np.argsort(midpoint(jacobian)[:, 0, 0], kind="stable")
    packs = np.array_split(order, min(len(order), groups))
    return Interval(np.stack([jacobian.lo[rows].min(axis=0) for rows in packs]),
                    np.stack([jacobian.hi[rows].max(axis=0) for rows in packs]))


def exact_equilibrium(data):
    """Enclose the unique zero in the stored box using a Krawczyk inclusion."""
    center = model.p_ss
    box = Interval(data["lower"], data["upper"])
    if not (np.all(box.lo <= center) and np.all(center <= box.hi) and box.lo[1] > 300):
        raise ValueError("The equilibrium center or box is outside the proof domain")
    fixed = [model.T_c_ss, 0.0]
    domain = Interval(np.r_[box.lo, fixed], np.r_[box.hi, fixed])
    center_value = physical_field(*seed(Interval.point(np.r_[center, fixed]))).value
    derivative = physical_field(*seed(domain)).gradient[..., :2]
    # The numerical inverse proposes a preconditioner. The interval defect proves
    # contraction and also implies that the preconditioner is nonsingular.
    A_c = model.physical_rhs.jacobian()(center, *fixed, np.zeros(2))[0].full()
    Y = Interval.point(np.linalg.solve(A_c, np.eye(2)))
    defect = Interval.point(np.eye(2)) - matmul(Y, derivative)
    contraction = np.max(up(np.sum(np.maximum(-defect.lo, defect.hi), axis=-1)))
    image = Interval.point(center) - (matmul(Y, center_value)
                                    - matmul(defect, (box - center)[..., None]))[..., 0]
    slack = min(np.min((image - box.lo).lo), np.min((box.hi - image).lo))
    if not (contraction < 1 and slack > 0):
        raise ValueError("Exact equilibrium inclusion or contraction failed")
    return image, contraction, slack


def check_temperature(state):
    # The original field agrees here with the everywhere-continuous extension
    # that replaces only the Arrhenius denominator by max(T_R, 300 K).
    if np.any(state.lo[..., 1, 0] <= 300):
        raise ValueError("RK4 stage outside the smooth Arrhenius domain")


def jacobian_cover(box):
    """Enclose the RK4 Jacobian in (z, T_c, w)."""
    # Cancel the reaction in the energy balance before interval evaluation.
    # Recenter each RK4 stage at the trajectory of the cell midpoint. Intersecting
    # the mean-value and natural bounds limits overestimation from repeated
    # occurrences of the same state and input throughout the propagation.
    alpha = model.heat_per_concentration

    def energy_coordinates(x, coefficient):
        first = x[..., 0, :]
        second = x[..., 1, :] + coefficient * first
        return Dual(stack([first.value, second.value], axis=-2),
                    stack([first.gradient, second.gradient], axis=-2))

    state, control, disturbance = seed(box)
    cumulative = energy_coordinates(state, alpha)
    middle = midpoint(box)
    displacement = (box - middle)[..., None]
    point, point_control, point_disturbance = seed(Interval.point(middle))
    center = energy_coordinates(point, alpha)
    centers = []

    def center_field(x, u, w):
        physical = energy_coordinates(x, -alpha)
        check_temperature(physical.value)
        centers.append(physical.value)
        return energy_field(physical, u, w)

    # Convert derivatives from energy to physical variables and compose them
    # with the derivative of the previous substep, keeping T_c and w fixed in time.
    diagonal = Interval.point(np.eye(4))
    physical_basis = np.eye(4)[:2]
    physical_basis[1, 0] = -alpha
    physical_basis = Interval.point(physical_basis)
    shape = (*box.lo.shape[:-1], 2, 4)
    basis = np.broadcast_to(np.eye(4)[2:], shape)

    def augmented(gradient):
        return Interval(np.concatenate((np.broadcast_to(gradient.lo, shape), basis), axis=-2),
                        np.concatenate((np.broadcast_to(gradient.hi, shape), basis), axis=-2))

    def recenter(x, center_value, chain):
        gradient = matmul(x.gradient, chain)
        centered = center_value + matmul(gradient, displacement)
        return Dual(intersect(x.value, centered), gradient)

    def tracked_field(energy, u, w):
        physical = energy_coordinates(energy, -alpha)
        bounds = recenter(physical, next(center_stages), chain).value
        check_temperature(bounds)
        field = energy_field(Dual(bounds, physical_basis), u, w)
        return Dual(field.value, matmul(field.gradient, augmented(energy.gradient)))

    for _ in range(model.rk4_substeps):
        centers.clear()
        center = model.rk4(center_field, center, point_control, point_disturbance, substeps=1)
        center_stages = iter(centers)
        chain = augmented(cumulative.gradient)
        local = Dual(cumulative.value, diagonal[:2])
        successor = model.rk4(tracked_field, local, control, disturbance, substeps=1)
        cumulative = recenter(successor, center.value, chain)

    physical = energy_coordinates(cumulative, -alpha)
    return physical.gradient * np.r_[model.S, 1.0, 1.0] / model.S[:, None]


zero_flow = Interval.point(0.0)


def transition(state, coolant, disturbance=zero_flow):
    """Physical successor, intersecting natural and mean-value RK4 enclosures."""
    shape = np.broadcast_shapes(state.lo.shape[:-1], coolant.lo.shape, disturbance.lo.shape)
    box = Interval(
        np.concatenate((np.broadcast_to(state.lo, (*shape, 2)),
                        np.broadcast_to(coolant.lo, shape)[..., None],
                        np.broadcast_to(disturbance.lo, shape)[..., None]), axis=-1),
        np.concatenate((np.broadcast_to(state.hi, (*shape, 2)),
                        np.broadcast_to(coolant.hi, shape)[..., None],
                        np.broadcast_to(disturbance.hi, shape)[..., None]), axis=-1),
    )

    def smooth_field(p, u, w):
        check_temperature(p.value)
        return physical_field(p, u, w)

    middle = midpoint(box)
    around = model.rk4(smooth_field, *seed(box))
    at_middle = model.rk4(smooth_field, *seed(Interval.point(middle)))
    centered = at_middle.value + matmul(around.gradient, (box - middle)[..., None])
    return intersect(around.value, centered)[..., 0]
