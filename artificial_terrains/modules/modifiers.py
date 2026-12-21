from .module import Module, debug_decorator
import numpy as np
import os
from ..utils.utils import get_terrains, get_terrain


class Negate(Module):
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 default=None, last=None, **_):
        terrains = get_terrains(
            terrain_temp, terrain_prim, last, remove=False,
            print_fn=self.info)

        # Negate the terrains
        for terrain in terrains:
            terrain.array = -terrain.array


class Scale(Module):
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 factor=2, default=None, last=None, **_):
        factor = default if default is not None else factor

        terrains = get_terrains(
            terrain_temp, terrain_prim, last, remove=False,
            print_fn=self.info)

        # Scale the terrains
        for terrain in terrains:
            terrain.array *= factor


class Add(Module):
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 term=1, default=None, last=None, **_):
        term = default if default is not None else term

        terrains = get_terrains(
            terrain_temp, terrain_prim, last, remove=False,
            print_fn=self.info)

        # Scale the terrains
        for terrain in terrains:
            terrain.array += term


class Absolute(Module):
    ''' Apply the absolute operation on the terrain '''

    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 default=None, last=None, **_):
        terrains = get_terrains(
            terrain_temp, terrain_prim, last, remove=False,
            print_fn=self.info)

        # Scale the terrains
        for terrain in terrains:
            terrain.array = np.absolute(terrain.array)


class Clip(Module):
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 clip_min=0, clip_max=1,
                 default=None, last=None, **_):
        ''' Clip terrains '''

        terrains = get_terrains(
            terrain_temp, terrain_prim, last, remove=False,
            print_fn=self.info)

        # Clip
        for terrain in terrains:
            terrain.array = np.clip(terrain.array, clip_min, clip_max)


class Around(Module):
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 around=1, default=None, last=None, **_):
        ''' Move terrain in z to place mean at some value '''
        # Get value from 'default'
        around = default if default is not None else around

        terrains = get_terrains(
            terrain_temp, terrain_prim, last, remove=False,
            print_fn=self.info)

        # Move to place mean around 1
        for terrain in terrains:
            terrain.array = terrain.array + around - np.nanmean(terrain.array)


class Around1(Around):
    def __call__(self, *args, around=None, **kwargs):
        super().__call__(*args, around=1, **kwargs)


class AsProbability(Module):
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 default=None, last=None, **_):
        ''' Use terrain as a 2d probability '''
        # Get and remove terrain from dict/heap
        terrain = get_terrain(
            terrain_temp, terrain_prim, print_fn=self.info)

        # Clip to remove negative values
        terrain.array = np.clip(terrain.array, 0, None)
        # Normalize
        terrain.array = terrain.array/np.sum(terrain.array)

        return {'position_probability_2d': terrain}


class AsLookupFor(Module):
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 parameter='width',
                 default=None, last=None, **_):
        ''' Use terrain as function f(x, y) to sample values given positions '''
        # Use default input for the parameter
        parameter = default if default is not None else parameter

        # Get and remove terrain from dict/heap
        terrain = get_terrain(
            terrain_temp, terrain_prim, print_fn=self.info)

        return {f'{parameter}_lookup_function': terrain}


class AsFactor(Module):
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 default=None, last=None, **_):
        ''' Use terrain as a 2d factor '''
        # Get and remove terrain from dict/heap
        terrain = get_terrain(
            terrain_temp, terrain_prim, print_fn=self.info, remove=True)

        return {'factor': terrain.array}


class BezierRemap(Module):
    ''' Nonlinear remapping of values using bezier curves

    Uses a 3rd order bezier curve, with p0=(0, 0) and p3=(1, 1).
    p1, and p2 are free, and are used to shape the bezier curve.
    p1 and p2 are set given 1, 2, or 4 input numbers.

    Args:
      bezier_args: (float, or list of length 1, 2, or 4)
        a float in [-1, 1]:  p1=p2=[a, 1-a]
        [a, b] floats in [-1, 1]:  p1=p2=[a, b]
        [a, b, c, d] floats in [-1, 1]:  p1=[a, b], p2=[c, d]

    '''
    create_folder = True

    @debug_decorator
    def __call__(self, bezier_args=0.5, terrain_temp=[], terrain_prim=[],
                 default=None, plot=False, call_number=None, call_total=None,
                 last=None, **pipe):

        bezier_args = default if default is not None else bezier_args
        # Make sure a is a list
        if not isinstance(bezier_args, list):
            bezier_args = [bezier_args]

        terrains = get_terrains(
            terrain_temp, terrain_prim, last, remove=False,
            print_fn=self.info)

        # Get bezier curve
        t_array = np.linspace(0, 1, 50)
        xp, fp, points = self.bezier_function(t_array, *bezier_args)

        # plot
        if plot:
            from ..utils.plots import new_fig
            fig, ax = new_fig()
            ax.plot(xp, fp)
            filename = os.path.join(self.save_dir, 'bezier.png')
            ax.scatter(*points.T)
            for i, point in enumerate(points):
                ax.annotate(i, point)
            fig.savefig(filename)

        # Apply nonlinear bezier remapping
        for terrain in terrains:
            # Normalize array
            z_min = np.min(terrain.array)
            z_max = np.max(terrain.array)
            normalized_array = (terrain.array - z_min) / (z_max - z_min)

            # Use bezier curve to do nonlinear remapping
            transformed_array = np.interp(normalized_array, xp, fp)

            # Rescale to original limits
            rescaled_array = transformed_array * (z_max - z_min) + z_min

            # Assign to terrain
            terrain.array = rescaled_array

    @staticmethod
    def bezier_function(t, *args, p0=[0, 0], p1=None, p2=None, p3=[1, 1]):
        if p1 is None or p2 is None:
            # Set from a
            if len(args) == 1:
                a = args[0]
                p1 = [a, 1-a]
                p2 = [a, 1-a]

            elif len(args) == 2:
                a, b = args
                p1 = [a, b]
                p2 = [a, b]
            elif len(args) == 4:
                a, b, c, d = args
                p1 = [a, b]
                p2 = [c, d]

        p0 = np.array(p0).reshape(-1, 2)
        p1 = np.array(p1).reshape(-1, 2)
        p2 = np.array(p2).reshape(-1, 2)
        p3 = np.array(p3).reshape(-1, 2)

        t = t.reshape(-1, 1)

        curve = (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t**2*p2 + t**3*p3
        xp = curve[:, 0]
        fp = curve[:, 1]

        points = [p0.squeeze(), p1.squeeze(), p2.squeeze(), p3.squeeze()]

        return np.array(xp), np.array(fp), np.array(points)


class Smooth(Module):
    """
    Perform Gaussian smoothing
    """
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 default=None, last=None, sigma_meter=5, **_):
        from scipy.ndimage import gaussian_filter

        # Possibly set sigma (m) using default value
        sigma_meter = default if default is not None else sigma_meter
        self.info(f"smooth using sigma: {sigma_meter} (m)")

        # Get terrains
        terrains = get_terrains(
            terrain_temp, terrain_prim, last, remove=False,
            print_fn=self.info)

        # Loop the terrains, and perform Gaussian smoothing
        for terrain in terrains:
            resolution = terrain.resolution  # spacing per array axis (dx, dy)
            sigma_grid = np.divide(sigma_meter, resolution)

            terrain.array = gaussian_filter(terrain.array, sigma=sigma_grid)


class Crop(Module):
    """
    Cut the last terrain to an extent and sample it on the pipe's grid: e.g. a measured
    terrain (``LoadTIF``) round the area used, as a heightfield of the size asked for.

    Parameters
    ----------
    extent : [x_min, x_max, y_min, y_max]
        The part to keep, in the terrain's own coordinates (a GeoTIFF's: its map grid, e.g.
        SWEREF 99 TM).
    centre : bool
        True (default): the result's extent centred on the origin, as a generated terrain's;
        the cut's centre (in the terrain's coordinates) is put in the pipe as ``crop_centre``,
        to move positions between the two. False: the extent kept.
    endpoint : bool
        False (default): the result's samples from the extent's start, no endpoint, as the
        library places them. True: spread over the whole extent, both ends included, as an
        AGX heightfield places its points (n points over (n - 1) element sizes): the heights
        then sit where AGX puts them.
    set_grid : bool
        True (default): the pipe's ``size``, ``extent`` and ``grid_size`` become the result's,
        so modules after it (noise, rocks, shapes) generate on its grid and combine with it.
        False: the pipe's grid kept.

    The result has the pipe's ``grid_size`` (``GridSize``) if set, else the terrain's own
    spacing; it is sampled linearly (the terrain's samples from its extent's start). It
    replaces the last terrain in place.
    """
    create_folder = False

    @debug_decorator
    def __call__(self, extent=None, centre=True, endpoint=False, set_grid=True, grid_size=None,
                 terrain_temp=[], terrain_prim=[], default=None, **_):
        extent = default if default is not None else extent
        if extent is None:
            raise ValueError("Crop needs an extent: [x_min, x_max, y_min, y_max]")
        x_min, x_max, y_min, y_max = (float(v) for v in extent)

        terrain = get_terrain(
            terrain_temp, terrain_prim, print_fn=self.info, remove=False)
        left, right, bottom, top = terrain.extent
        if x_min < left or x_max > right or y_min < bottom or y_max > top:
            raise ValueError(f"Crop extent {extent} is outside the terrain's {terrain.extent}")
        dx, dy = terrain.resolution
        if grid_size is None:
            grid_size = [int(round((x_max - x_min) / dx)), int(round((y_max - y_min) / dy))]
        nx, ny = (int(n) for n in grid_size)

        from scipy.interpolate import RegularGridInterpolator
        n_x, n_y = terrain.array.shape
        interpolate = RegularGridInterpolator(
            (left + np.arange(n_x) * dx, bottom + np.arange(n_y) * dy), terrain.array,
            bounds_error=False, fill_value=None)
        x = np.linspace(x_min, x_max, nx, endpoint=bool(endpoint))
        y = np.linspace(y_min, y_max, ny, endpoint=bool(endpoint))
        X, Y = np.meshgrid(x, y, indexing='ij')
        heights = interpolate(np.stack([X.ravel(), Y.ravel()], axis=-1)).reshape(nx, ny)

        crop_centre = [(x_min + x_max) / 2, (y_min + y_max) / 2]
        terrain.array = heights
        terrain.size = [x_max - x_min, y_max - y_min]
        if centre:
            terrain.extent = [x_min - crop_centre[0], x_max - crop_centre[0],
                              y_min - crop_centre[1], y_max - crop_centre[1]]
        else:
            terrain.extent = [x_min, x_max, y_min, y_max]
        self.info(f"Cropped to {extent} ({nx} x {ny} points), centre {crop_centre}")

        result = {
            'terrain_temp': terrain_temp,
            'terrain_prim': terrain_prim,
            'crop_centre': crop_centre,
            }
        if set_grid:
            result.update({'size': list(terrain.size), 'extent': list(terrain.extent), 'grid_size': [nx, ny]})
        return result


class Resample(Module):
    """
    Resample the resolution (array shape) of terrains, keeping the same extent.

    Parameters
    ----------
    new_shape : tuple[int, int] | None
        (new_nx, new_ny). If None, `scale` is used instead.
    scale : float | tuple[float, float] | None
        Scale factor(s) applied to (nx, ny). For example:
        - 2.0  -> double resolution in both directions
        - (2.0, 1.0) -> double in x, keep y
    """
    create_folder = False

    @debug_decorator
    def __call__(self, terrain_temp=[], terrain_prim=[],
                 new_shape=None,
                 resolution=None,
                 default=None,
                 last=None,
                 **_):
        # Let "default" act as fallback scale if user wires it that way
        if default is not None and isinstance(default, float):
            # interpret as "resolution" (points per meter)
            resolution = default
        elif default is not None and isinstance(default, int):
            # interpret as new array shape
            new_shape = default

        # Get last terrain terrain
        terrain = get_terrain(
            terrain_temp, terrain_prim, print_fn=self.info,
            remove=False)

        hf_array = terrain.array
        extent = terrain.extent  # (left, right, bottom, top)
        size = terrain.size
        nx, ny = hf_array.shape

        if new_shape is not None:
            new_nx, new_ny = new_shape
        else:
            # TODO: Take into account that resolution could be different for x and y
            new_nx = int(resolution * size[0])
            new_ny = int(resolution * size[1])

        # --- Build interpolator from current terrain ------------------
        from ..utils.interpolator import Interpolator
        interp = Interpolator(hf_array, extent)  # uses RegularGridInterpolator internally

        left, right, bottom, top = extent

        # New grid in same world extent, new resolution
        new_x = np.linspace(left,  right,  new_nx)
        new_y = np.linspace(bottom, top,   new_ny)

        # Be consistent with Interpolator: first dim = x, second dim = y
        X, Y = np.meshgrid(new_x, new_y, indexing='ij')  # (new_nx, new_ny)

        pts = np.stack([X.ravel(), Y.ravel()], axis=-1)  # (N, 2) with cols (x, y)

        new_heights = interp.interpolator(pts).reshape((new_nx, new_ny))

        # --- Write back to terrain -----------------------------------
        terrain.array = new_heights
