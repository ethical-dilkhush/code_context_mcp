"""Geometry helpers."""
import math
from dataclasses import dataclass
from .base import Shape, registry as reg

PI_TIMES_TWO = math.pi * 2


@dataclass
class Circle(Shape):
    """A circle with a radius."""

    radius: float

    def area(self) -> float:
        """Return the area of the circle."""
        return math.pi * square(self.radius)

    @staticmethod
    def unit() -> "Circle":
        return Circle(1.0)


# Squares a number.
def square(x: float) -> float:
    return x * x


async def load_shapes(path):
    data = await read_file(path)
    return [Circle(r) for r in parse(data)]


if __name__ == "__main__":
    print(square(3))
