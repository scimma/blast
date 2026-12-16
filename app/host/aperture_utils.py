from astropy.wcs import WCS
from bokeh.models import CustomJS
from bokeh.models import ColumnDataSource, FreehandDrawTool, WheelZoomTool
from bokeh.events import PanEnd
import numpy as np
import astropy.units as u
from astropy.coordinates import Angle
from photutils.aperture import EllipticalAperture
from host.models import Aperture
from scipy.optimize import least_squares

from host.log import get_logger
logger = get_logger(__name__)


def activate_aperture_editor(fig, transient_name, cutout_fits_path, aperture_name):
    """Configures the input Bokeh figure object for interactive aperture editing.
    Adds a freehand curve editor tool and a data source to store the elliptical best-fit
    to the drawn curve that is obtained via Ajax request."""
    cutout_fits_path = cutout_fits_path
    aperture_name = aperture_name
    transient_name = transient_name
    freehand_source = ColumnDataSource(data={"xs": [], "ys": []})
    freehand_renderer = fig.multi_line(xs="xs",
                                       ys="ys",
                                       source=freehand_source,
                                       line_width=3,
                                       line_color="red",
                                       line_dash="dashed")
    draw_tool = FreehandDrawTool(renderers=[freehand_renderer], num_objects=1,
                                 description="Edit global aperture")
    # Add the drawing tool to the figure
    fig.add_tools(draw_tool)
    # Make drawing active when the app opens
    fig.toolbar.active_drag = draw_tool
    # Also activate the wheel zoom tool for convenience
    wheel_zoom = fig.select_one(WheelZoomTool)
    fig.toolbar.active_scroll = wheel_zoom
    # Create a rendering layer for the best-fit ellipse
    ellipse_source = ColumnDataSource(data={"xs": [], "ys": []})
    fig.multi_line(
        xs="xs", ys="ys",
        source=ellipse_source,
        line_color="red",
        line_width=4
    )
    with open('host/ellipse_fit_callback.js') as fp:
        js_code = fp.read()
    fit_callback = CustomJS(
        args={
            "freehand_source": freehand_source,
            "ellipse_source": ellipse_source,
            "transient_name": transient_name,
            "cutout_fits_path": cutout_fits_path,
            "aperture_name": aperture_name,
            "toolbar": fig.toolbar,
            "draw_tool": draw_tool,
        },
        code=js_code,
    )
    fig.js_on_event(PanEnd, fit_callback)


def load_wcs_from_cutout(cutout_fits_path):
    import os
    from host.object_store import ObjectStore
    from django.conf import settings
    from astropy.io import fits
    # Load image data from FITS file
    local_tmp_path = os.path.join('/tmp', cutout_fits_path.strip('/').replace('/', '__'))
    object_key = os.path.join(settings.S3_BASE_PATH, cutout_fits_path.strip('/'))
    s3 = ObjectStore()
    if s3.object_exists(object_key):
        # Download FITS file local file cache
        s3.download_object(path=object_key, file_path=local_tmp_path)
    else:
        logger.error(f'''Data object "{object_key}" not found for missing data file "{cutout_fits_path}".''')
    try:
        with fits.open(local_tmp_path) as fits_file:
            wcs = WCS(fits_file[0].header)
    finally:
        # Delete FITS file from local file cache
        os.remove(local_tmp_path)
    return wcs


def update_aperture_from_fit(fit, cutout_fits_path, aperture_name):
    center_xy = np.asarray(fit["center"], dtype=float)

    major_vec = np.asarray(fit["major_vertices"][0], dtype=float) - center_xy
    minor_vec = np.asarray(fit["minor_vertices"][0], dtype=float) - center_xy

    a_pix = float(np.linalg.norm(major_vec))
    b_pix = float(np.linalg.norm(minor_vec))

    if a_pix <= 0 or b_pix <= 0:
        raise ValueError("Ellipse axes must have positive lengths.")

    # Ensure a is the longer pixel-space semi-axis.
    if b_pix > a_pix:
        a_pix, b_pix = b_pix, a_pix
        major_vec = minor_vec

    theta_pix = Angle(np.arctan2(major_vec[1], major_vec[0]), unit=u.rad)

    pixel_aperture = EllipticalAperture(
        positions=tuple(center_xy),
        a=a_pix,
        b=b_pix,
        theta=theta_pix,
    )
    wcs = load_wcs_from_cutout(cutout_fits_path)
    sky_aperture = pixel_aperture.to_sky(wcs)

    # Your model's ra_deg/dec_deg convention is ICRS.
    center_icrs = sky_aperture.positions.icrs
    data = {
        "orientation_deg": float(sky_aperture.theta.to_value(u.deg) % 180.0),
        "ra_deg": float(center_icrs.ra.deg),
        "dec_deg": float(center_icrs.dec.deg),
        "semi_major_axis_arcsec": float(sky_aperture.a.to_value(u.arcsec)),
        "semi_minor_axis_arcsec": float(sky_aperture.b.to_value(u.arcsec)),
    }
    aperture_query = Aperture.objects.filter(name=aperture_name)
    if aperture_query:
        logger.debug(f'''Aperture object "{aperture_name}" exists. Updating with new data...''')
        aperture_query.update(**data)
    aperture = Aperture.objects.get(name=aperture_name)

    return aperture


def fit_ellipse_to_point_list(points):
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    points = np.unique(points, axis=0)

    if len(points) < 5:
        return None

    center0 = points.mean(axis=0)
    covariance = np.cov(points, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    # Skip strokes that are effectively a line or a single point.
    if (
        not np.all(np.isfinite(eigenvalues))
        or eigenvalues[-1] <= 0
        or eigenvalues[0] <= 100 * np.finfo(float).eps * eigenvalues[-1]
    ):
        return None

    # PCA gives a starting orientation and approximate semi-axis lengths.
    semi_major0, semi_minor0 = np.sqrt(2 * eigenvalues[::-1])
    theta0 = np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])

    # Parameters: center x/y, log semi-axis lengths, orientation.
    initial = [
        center0[0], center0[1],
        np.log(semi_major0), np.log(semi_minor0),
        theta0,
    ]

    def residuals(params):
        cx, cy, log_a, log_b, theta = params
        a, b = np.exp(log_a), np.exp(log_b)

        dx = points[:, 0] - cx
        dy = points[:, 1] - cy
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        # Rotate points into the ellipse's coordinate system.
        x_local = cos_t * dx + sin_t * dy
        y_local = -sin_t * dx + cos_t * dy

        # Zero for points on the ellipse.
        return np.sqrt((x_local / a) ** 2 + (y_local / b) ** 2) - 1

    fit = least_squares(
        residuals,
        initial,
        loss="soft_l1",
        x_scale="jac",
        max_nfev=2000,
    )

    if not fit.success or not np.all(np.isfinite(fit.x)):
        return None

    cx, cy, log_a, log_b, theta = fit.x
    a, b = np.exp(log_a), np.exp(log_b)
    center = np.array([cx, cy])

    # Ensure theta refers to the major axis.
    if a >= b:
        semi_major, semi_minor = a, b
        major_angle = theta
    else:
        semi_major, semi_minor = b, a
        major_angle = theta + np.pi / 2

    major_direction = np.array([np.cos(major_angle), np.sin(major_angle)])
    minor_direction = np.array([-major_direction[1], major_direction[0]])

    return {
        "center": tuple(center),
        "major_vertices": (
            tuple(center + semi_major * major_direction),
            tuple(center - semi_major * major_direction),
        ),
        "minor_vertices": (
            tuple(center + semi_minor * minor_direction),
            tuple(center - semi_minor * minor_direction),
        ),
    }
