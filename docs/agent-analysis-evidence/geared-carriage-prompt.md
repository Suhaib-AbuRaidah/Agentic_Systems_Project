# Object 9 — Geared rack-and-pinion transfer carriage

Build an industrial transfer carriage driven by a compound gear and rack-and-pinion transmission.

Use a 24-tooth input gear driving a 48-tooth gear, both with module 0.01 m.

Attach a separate 24-tooth rack pinion of module 0.01 m to the driven shaft in another axial plane.

Place the rack above the pinion and guide it horizontally along the positive X direction.

Let t range from 0 to 1.

Define:

```
S(u) = 10*u^3 - 15*u^4 + 6*u^5

0 <= t <= 0.4:
    f(t) = S(t/0.4)

0.4 < t <= 0.6:
    f(t) = 1

0.6 < t <= 1:
    f(t) = 1-S((t-0.6)/0.4)
```

The required angular and linear displacements are:

```
theta_in(t) = 4*pi*f(t)

theta_out(t) = -2*pi*f(t)

x(t) = 0.24*pi*f(t)
```

Angles are in radians, with counterclockwise rotation considered positive. Linear displacement is in metres.

The carriage must advance approximately 0.754 m, hold its position and then return smoothly.

Construct realistic gears, rack, shafts, bearings, linear guides, carriage and supporting frame.

Drive only the input gear. All other motion must result from the mechanical constraints.

Provide an animated demonstration.
