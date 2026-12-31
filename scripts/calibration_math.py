"""Hardware-independent reconstruction for a fixed camera and rotating tree."""
import math


def reconstruct(rows, count, axis_x, max_residual=12.0):
    """Fit u = x*cos(angle) + z*sin(angle); y is upward from the lowest LED.

    Angles are clockwise as viewed from above. Pixel coordinates assume weak
    perspective (camera far enough away that near/far scales are similar).
    """
    result = []
    for index in range(count):
        observations = [r for r in rows if int(r['index']) == index and r.get('valid', True)]
        if len(observations) < 2:
            raise ValueError(f'LED {index}: fewer than two usable views; recapture it')
        cs = [(math.cos(math.radians(float(r['angle']))),
               math.sin(math.radians(float(r['angle'])))) for r in observations]
        values = [float(r['x']) - axis_x for r in observations]
        if not all(math.isfinite(v) for v in values + [float(r['y']) for r in observations]):
            raise ValueError(f'LED {index}: non-finite coordinates')
        aa = sum(c*c for c, s in cs)
        bb = sum(s*s for c, s in cs)
        ab = sum(c*s for c, s in cs)
        det = aa*bb-ab*ab
        if det < 0.1:
            raise ValueError(f'LED {index}: views do not determine both horizontal axes')
        au = sum(c*u for (c, s), u in zip(cs, values))
        bu = sum(s*u for (c, s), u in zip(cs, values))
        x, z = (au*bb-bu*ab)/det, (bu*aa-au*ab)/det
        residual = max(abs(c*x+s*z-u) for (c, s), u in zip(cs, values))
        ys = [float(r['y']) for r in observations]
        if residual > max_residual or max(ys)-min(ys) > 2*max_residual:
            raise ValueError(f'LED {index}: inconsistent views (residual {residual:.1f}px); recapture')
        result.append(dict(light_index=index, x=x, y=-sum(ys)/len(ys), z=z))
    floor = min(r['y'] for r in result)
    for row in result:
        row['y'] -= floor
    for axis in ('x', 'y', 'z'):
        if max(r[axis] for r in result) - min(r[axis] for r in result) < 1e-6:
            raise ValueError(f'No spread along {axis}; calibration is incomplete')
    return result
