import os
import json
import re
import time
from io import BytesIO

import astropy.table as at
import astropy.units as u
import astropy.utils.data
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.units import Quantity
from astropy.wcs import WCS
from astroquery.hips2fits import hips2fits
from astroquery.mast import Observations
from astroquery.sdss import SDSS
# from astroquery.skyview import SkyView
from django.conf import settings
# from dl import authClient as ac
# from dl import queryClient as qc
# from dl import storeClient as sc
from pyvo.dal import sia
from host.object_store import ObjectStore
from concurrent.futures import ThreadPoolExecutor, as_completed

from .models import Cutout
from .models import Filter
from host.mast import MastCutoutAPI
from host.log import get_logger
logger = get_logger(__name__)

# from host import SkyServer


def getRADecBox(ra, dec, size):
    RAboxsize = DECboxsize = size

    # get the maximum 1.0/cos(DEC) term: used for RA cut
    minDec = dec - 0.5 * DECboxsize
    if minDec <= -90.0:
        minDec = -89.9
    maxDec = dec + 0.5 * DECboxsize
    if maxDec >= 90.0:
        maxDec = 89.9

    invcosdec = max(
        1.0 / np.cos(dec * np.pi / 180.0),
        1.0 / np.cos(minDec * np.pi / 180.0),
        1.0 / np.cos(maxDec * np.pi / 180.0),
    )

    ramin = ra - 0.5 * RAboxsize * invcosdec
    ramax = ra + 0.5 * RAboxsize * invcosdec
    decmin = dec - 0.5 * DECboxsize
    decmax = dec + 0.5 * DECboxsize

    if ra < 0.0:
        ra += 360.0
    if ra >= 360.0:
        ra -= 360.0

    if ramin != None:
        if (ra - ramin) < -180:
            ramin -= 360.0
            ramax -= 360.0
        elif (ra - ramin) > 180:
            ramin += 360.0
            ramax += 360.0
    return (ramin, ramax, decmin, decmax)


def download_and_save_cutouts(
    transient,
    fov=Quantity(0.1, unit="deg"),
    cutout_base_path=settings.CUTOUT_ROOT,
    overwrite=settings.CUTOUT_OVERWRITE,
    filter_set=None
):
    """
    Download all available imaging from a list of surveys
    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :survey_list : list[Survey]
        List of surveys to download data from
    :fov : :class:`~astropy.units.Quantity`,
    default=Quantity(0.1,unit='deg')
        Field of view of the cutout image, angular length of one of the sides
        of the square cutout. Angular astropy quantity. Default is angular
        length of 0.2 degrees.
    Returns
    -------
    :images dictionary : dict[str: :class:`~astropy.io.fits.HDUList`]
        Dictionary of images with the survey names as keys and fits images
        as values.
    """

    s3 = ObjectStore()

    status_failed = "failed"
    status_succeeded = "processed"

    assert isinstance(overwrite, bool)
    trans_root_path = os.path.join('/tmp', transient.name)

    def download_filter_data(filter):
        # TODO: The "canonical" base path "/data/cutout_cdn" is now hard-coded in the object keys
        #       of 50,000+ transient datasets in the production instance of Blast as of 2026/01/13.
        #       For consistency we need to keep that object key base path for new transients, but
        #       the local temporary base file path can be different.
        temp_save_dir = os.path.join(trans_root_path, filter.survey.name)
        temp_fits_path = os.path.join(temp_save_dir, f"{filter.name}.fits")
        logger.debug(f'''FITS file temp local path: {temp_fits_path}''')
        canonical_fits_path = temp_fits_path.replace('/tmp', cutout_base_path)
        object_key = os.path.join(settings.S3_BASE_PATH, canonical_fits_path.strip('/'))
        logger.debug(f'''FITS file object_key: {object_key}''')
        cutout_name = f"{transient.name}_{filter.name}"
        # Fetch or create the associated cutout object in the database.
        cutout_object, new_cutout_object = Cutout.objects.get_or_create(name=cutout_name, filter=filter,
                                                                        transient=transient)
        # If we know there is no image to download, exit.
        if cutout_object.message == "No image found":
            return status_succeeded
        # If the cutout is in an error state, force an overwrite.
        if cutout_object.message != "":
            overwrite = True
        # Does cutout file exist in the S3 bucket?
        cutout_file_exists = s3.object_exists(object_key)
        # If the FITS file already exists and it is uncropped, update the Cutout object and exit. This
        # supports bypassing source data downloads by detecting files manually uploaded to the local object store.
        # In this case, we must assume that the images are the desired uncropped initial data.
        if not overwrite and cutout_file_exists and not cutout_object.cropped:
            cutout_object.fits.name = canonical_fits_path
            cutout_object.message = ""
            cutout_object.cropped = False
            cutout_object.save()
            return status_succeeded
        # Download data from source catalogs if:
        #   (1) an overwrite is explicitly requested, or
        #   (2) the image file does not exist, or
        #   (3) the image file has been cropped, or
        #   (4) the Cutout object did not already exist.
        if overwrite or not cutout_file_exists or cutout_object.cropped or new_cutout_object:
            logger.debug(f'Downloading cutout "{cutout_name}"...')
            fits, status, err = cutout(transient.sky_coord, filter, fov=fov)
            # If a download error occurred, report it and exit.
            if status == 1:
                logger.error(f'Download error for "{cutout_name}": {err}')
                cutout_object.message = "Download error"
                cutout_object.fits = ""
                cutout_object.save()
                return status_failed
            # If the download was error-free but there is no image data, record and exit.
            if not fits:
                cutout_object.message = "No image found"
                cutout_object.fits.name = ""
                cutout_object.cropped = False
                cutout_object.save()
                return status_succeeded
            # Otherwise the download succeeded, so upload the downloaded data file to object store.
            else:
                upload_succeeded = False
                try:
                    # Write FITS file to local cache
                    os.makedirs(temp_save_dir, exist_ok=True)
                    fits.writeto(temp_fits_path, overwrite=True)
                    assert os.path.isfile(temp_fits_path)
                    # Upload file to bucket and delete local copy
                    s3.put_object(path=object_key, file_path=temp_fits_path)
                    upload_succeeded = s3.object_exists(object_key)
                    assert upload_succeeded
                except AssertionError as err:
                    logger.error(f'Error uploading cutout download: {err}')
                finally:
                    os.remove(temp_fits_path)
                if upload_succeeded:
                    cutout_object.fits.name = canonical_fits_path
                    # Since the file was downloaded from the source data catalog, mark it as uncropped.
                    cutout_object.cropped = False
                    cutout_object.save()
                    return status_succeeded
                else:
                    cutout_object.message = "Upload failed"
                    cutout_object.fits.name = ""
                    cutout_object.save()
                    return status_failed
        # This point is only reached if both the Cutout object and the uncropped image file already existed; in this
        # case, no action is needed to return successfully.
        return status_succeeded

    try:
        results = {}
        if filter_set is None:
            filter_set = Filter.objects.all()
        with ThreadPoolExecutor(max_workers=len(filter_set)) as executor:
            future_to_filter = {executor.submit(download_filter_data, filter): filter for filter in filter_set}
            for future in as_completed(future_to_filter):
                filter = future_to_filter[future]
                try:
                    results[filter.name] = future.result()
                except Exception as exc:
                    print('%r generated an exception: %s' % (filter, exc))
                    results[filter.name] = status_failed
                logger.debug(f'''"{filter}" result: "{results[filter.name]}"''')

        # If any cutout download failures occur for filters not in the exception list,
        # mark the entire task as failed.
        untolerated_failures = {filter: result for filter, result in results.items()
                                if result != status_succeeded and filter not in settings.FILTERS_CAN_FAIL}
        logger.debug(untolerated_failures)
        if not results or untolerated_failures:
            return status_failed
        else:
            return status_succeeded
    except Exception as err:
        logger.error(err)
        return status_failed


def hips_cutout(position, survey, image_size=None):
    """
    Download fits image from hips2fits service.

    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :image_size : int: cutout image size in pixels.
    Returns
    -------
    :cutout : :class:`~astropy.io.fits.HDUList` or None
    """
    fov = Quantity(survey.pixel_size_arcsec * image_size, unit="arcsec")

    fits_image = hips2fits.query(
        hips=survey.hips_id,
        ra=position.ra,
        dec=position.dec,
        width=image_size,
        height=image_size,
        fov=fov,
        projection="TAN",
        format="fits",
    )

    # if the position is outside of the survey footprint
    if np.all(np.isnan(fits_image[0].data)):
        fits_image = None
    return fits_image


def panstarrs_cutout(position, image_size=None, filter=None):
    """
    Download PanSTARRS cutout from the MAST cutout service service

    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :image_size: int: size of cutout image in pixels
    :filter: str: PanSTARRS filter (g r i z y)
    Returns
    -------
    :cutout : :class:`~astropy.io.fits.HDUList` or None
    """

    api = MastCutoutAPI({
        'api_token': settings.MAST_API_TOKEN,
        'positions': [(position.ra.degree, position.dec.degree)],
        'size_px': image_size,
        'filters': filter.split(','),
    })
    fits_data = api.fetch_data()
    try:
        # Assume we are constrained to a single cutout per MAST job for now.
        fits_datum = fits_data[0]
        logger.debug(f'''PanSTARRS_{filter} cutout metadata: {json.dumps(fits_datum['metadata'])}''')
        fits_image = fits_datum['fits']
        extension = 0
        for ext in range(len(fits_image)):
            # Remove the mutable date fields from the FITS header for the sake of dataset version control.
            # For example:
            #     CHECKSUM= 'Qai2SVh2Qah2QUh2'   / HDU checksum updated 2026-11-19T19:29:48
            #     DATASUM = '1230604659'         / data unit checksum updated 2026-11-19T19:29:48
            for keyword, split_str in [('CHECKSUM', '/ HDU checksum updated'),
                                       ('DATASUM', '/ data unit checksum updated')]:
                if keyword in fits_image[ext].header:
                    fits_image[ext].header[keyword] = fits_image[ext].header[keyword].split(split_str)[0]
            data = fits_image[ext].data
            if data is not None:
                extension = ext
        if extension > 0:
            primary = fits.PrimaryHDU(
                data=fits_image[extension].data,
                header=fits_image[extension].header.copy(),
            )
            fits_image = fits.HDUList([primary])
    except Exception as err:
        logger.error(f'''Error fetching cutout data from MAST cutout service: {err}''')
        fits_image = None
    return fits_image


def galex_cutout(position, image_size=None, filter=None):
    """
    Download GALEX cutout from MAST

    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :image_size: int: size of cutout image in pixels
    :filter: str: filter (g r i z y)
    Returns
    -------
    :cutout : :class:`~astropy.io.fits.HDUList` or None
    """

    obs = Observations.query_criteria(
        coordinates=position,
        radius="0.2 deg",
        obs_collection="GALEX",
        filters=filter,
        distance=0
    )
    #obs = obs[
    #    (obs["obs_collection"] == "GALEX")
    #    & (obs["filters"] == filter)
    #    & (obs["distance"] == 0)
    #]

    # avoid masked regions
    center = SkyCoord(obs["s_ra"], obs["s_dec"], unit=u.deg)
    sep = position.separation(center).deg
    obs = obs[(sep < 0.55) & ~np.char.endswith(obs["dataURL"], ".jpeg") &\
              ~np.char.endswith(obs["dataURL"], "rtastar.fits.gz")]
    if len(obs) > 1:
        obs = obs[obs["t_exptime"] == max(obs["t_exptime"])]

    if len(obs):
        fits_image = fits.open(
            obs["dataURL"][0]
            .replace("-exp.fits.gz", "-int.fits.gz")
            .replace("-gsp.fits.gz", "-int.fits.gz")
            .replace("-rr.fits.gz", "-int.fits.gz")
            .replace("-cnt.fits.gz", "-int.fits.gz")
            .replace("-fcat.ds9reg", "-int.fits.gz")
            .replace("-xd-mcat.fits.gz", f"-{filter[0].lower()}d-int.fits.gz"),
            cache=None,
        )

        wcs = WCS(fits_image[0].header)
        cutout = Cutout2D(fits_image[0].data, position, image_size, wcs=wcs)
        fits_image[0].data = cutout.data
        fits_image[0].header.update(cutout.wcs.to_header())
        if not np.any(fits_image[0].data):
            fits_image = None
    else:
        fits_image = None

    return fits_image


def WISE_cutout(position, image_size=None, filter=None):
    """
    Download WISE image cutout from IRSA.
    API documentation: https://irsa.ipac.caltech.edu/ibe/sia.html
    API documentation: https://irsa.ipac.caltech.edu/ibe/docs/wise/allwise/p3am_cdd/

    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :image_size: int: size of cutout image in pixels
    :filter: str: filter (g r i z y)
    Returns
    -------
    :cutout : :class:`~astropy.io.fits.HDUList` or None
    """

    band_to_wavelength = {
        "W1": "3.4e-6",
        "W2": "4.6e-6",
        "W3": "1.2e-5",
        "W4": "2.2e-5",
    }

    url = (f'https://irsa.ipac.caltech.edu/SIA'
           f'?COLLECTION=wise_allwise'
           f'&POS=circle+{position.ra.deg}+{position.dec.deg}+0.002777'
           f'&RESPONSEFORMAT=JSON'
           f'&BAND={band_to_wavelength[filter]}'
           f'&FORMAT=image/fits')
    response = requests.get(url)
    response_data = response.json()
    logger.debug(f'''WISE response:\n{json.dumps(response_data)}''')
    try:
        # Extract the JSON object containing the data in the query results
        results = [item for item in response_data['VOTABLE']['RESOURCE_ARRAY']
                   if item["<xmlattr>"]["type"] == "results"][0]
        # TODO: Why can the TABLEDATA have more than one row of values? Is the first row always
        #       the one we want?
        table_data = results["TABLE"]["DATA"]["TABLEDATA"][0]
        # Parse the data table field metadata to determine which data table index contains the desired parameter values.
        col_idx = {}
        for col_name in ['access_url', 't_exptime']:
            col_idx[col_name] = int([item["<xmlattr>"]["ID"] for item in results["TABLE"]["FIELD_ARRAY"]
                                     if item["<xmlattr>"]["name"] == col_name][0].replace('col_', ''))
    except Exception as err:
        logger.error(f'Error parsing WISE query response: {err}')
        return None
    try:
        exptime = table_data[col_idx['t_exptime']]
    except Exception as err:
        logger.error(f'Error parsing t_exptime from WISE query response: {err}')
        return None
    try:
        url = table_data[col_idx['access_url']]
    except Exception as err:
        logger.error(f'Error parsing t_exptime from WISE query response: {err}')
        return None
    # Intensity FITS image URL example:
    #     https://irsa.ipac.caltech.edu/ibe/data/wise/allwise/p3am_cdd
    #     /{coaddgrp:s}/{coadd_ra:s}/{coadd_id:s}/{coadd_id:s}-w{band:1d}-int-3.fits
    # Discard the prefix to extract the relative image path like "/17/1761/1761p393_ac51/1761p393_ac51-w1-int-3.fits"
    url_rel_path = url.replace('https://irsa.ipac.caltech.edu/ibe/data/wise/allwise/p3am_cdd', '')
    bucket_name = "nasa-irsa-wise"
    images_prefix = "wise/allwise/images/p3am_cdd"
    object_key = f"{bucket_name}/{images_prefix}{url_rel_path}"
    logger.debug(f'''WISE image S3 object key: "{object_key}"''')
    try:
        fits_image = fits.open(f's3://{object_key}', cache=None, use_fsspec=True, fsspec_kwargs={"anon": True})
        wcs = WCS(fits_image[0].header)
        cutout = Cutout2D(fits_image[0].data, position, image_size, wcs=wcs)
        fits_image[0].data = cutout.data
        fits_image[0].header.update(cutout.wcs.to_header())
        fits_image[0].header["EXPTIME"] = exptime
    except Exception as err:
        fits_image = None
        logger.error(f'Error downloading WISE image: {err}')
    return fits_image


def DES_cutout(position, image_size=None, filter=None):
    """
    Download DES image cutout from NOIRLab

    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :image_size: int: size of cutout image in pixels
    :filter: str: filter (g r i z y)
    Returns
    -------
    :cutout : :class:`~astropy.io.fits.HDUList` or None
    """

    # Try DR10 first, fall back to DR9 if data is not returned.
    for url in ["https://datalab.noirlab.edu/sia/ls_dr10",
                "https://datalab.noirlab.edu/sia/ls_dr9"]:
        fits_image = DES_cutout_single_version(
            position, image_size=image_size, filter=filter,
            access_url=url
        )
        if fits_image is not None:
            break

    return fits_image


def DES_cutout_single_version(
    position, image_size=None, filter=None,
    access_url="https://datalab.noirlab.edu/sia/ls_dr10"
):
    """
    Download DES image cutout from NOIRLab

    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :image_size: int: size of cutout image in pixels
    :filter: str: filter (g r i z y)
    Returns
    -------
    :cutout : :class:`~astropy.io.fits.HDUList` or None
    """

    svc_ls = sia.SIAService(access_url)

    imgTable = svc_ls.search(
        (position.ra.deg, position.dec.deg),
        (image_size / np.cos(position.dec.deg * np.pi / 180), image_size),
        verbosity=2,
    ).to_table()

    valid_urls = []
    for img in imgTable:
        if "-depth-" in img["access_url"] and img["obs_bandpass"].startswith(filter):
            valid_urls += [img["access_url"]]
            logger.debug(f'''DES image URL: {valid_urls[-1]}''')

    if not len(valid_urls):
        return None
    # we need both the depth and the image
    time.sleep(1)
    try:
        req = requests.get(valid_urls[0].replace("-depth-", "-image-"), stream=True)
        fits_image = fits.open(BytesIO(req.content))
    except Exception:
        print(f'opening the URL {valid_urls[0].replace("-depth-", "-image-")} failed')
        # found some bad links...
        return None

    if np.shape(fits_image[0].data)[0] == 1 or np.shape(fits_image[0].data)[1] == 1:
        # no idea what's happening here but this is a mess
        return None
    try:
        req = requests.get(valid_urls[0], stream=True)
        depth_image = fits.open(BytesIO(req.content))
    except Exception:
        # wonder if there's some issue with other tasks clearing the cache
        time.sleep(5)
        req = requests.get(valid_urls[0], stream=True)
        depth_image = fits.open(BytesIO(req.content))

    wcs_depth = WCS(depth_image[0].header)
    xc, yc = wcs_depth.wcs_world2pix(position.ra.deg, position.dec.deg, 0)

    # this is ugly - just assuming the exposure time at the
    # location of interest is uniform across the image
    if np.shape(depth_image[0].data) == (1, 1):
        exptime = depth_image[0].data[0][0]
    else:
        exptime = depth_image[0].data[int(yc), int(xc)]
    if exptime == 0:
        fits_image = None
    else:
        wcs = WCS(fits_image[0].header)
        cutout = Cutout2D(fits_image[0].data, position, image_size, wcs=wcs)
        fits_image[0].data = cutout.data
        fits_image[0].header.update(cutout.wcs.to_header())
        fits_image[0].header["EXPTIME"] = exptime

    return fits_image


def TWOMASS_cutout(position, image_size=None, filter=None):
    """
    Download 2MASS image cutout from IRSA

    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :image_size: int: size of cutout image in pixels
    :filter: str: filter (g r i z y)
    Returns
    -------
    :cutout : :class:`~astropy.io.fits.HDUList` or None
    """

    irsaquery = f"https://irsa.ipac.caltech.edu/cgi-bin/2MASS/IM/nph-im_sia?POS={position.ra.deg},{position.dec.deg}&SIZE=0.01"  # noqa
    response = requests.get(url=irsaquery)

    fits_image = None
    for line in response.content.decode("utf-8").split("<TD><![CDATA["):
        if re.match(f"https://irsa.*{filter.lower()}i.*fits", line.split("]]>")[0]):
            fitsurl = line.split("]]")[0]

            fits_image = fits.open(fitsurl, cache=None)
            wcs = WCS(fits_image[0].header)

            if position.contained_by(wcs):
                break

    if fits_image is not None:
        cutout = Cutout2D(fits_image[0].data, position, image_size, wcs=wcs)
        fits_image[0].data = cutout.data
        fits_image[0].header.update(cutout.wcs.to_header())

    else:
        fits_image = None

    return fits_image


def SDSS_cutout(position, image_size=None, filter=None):
    """
    Download SDSS image cutout from astroquery

    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :image_size: int: size of cutout image in pixels
    :filter: str: filter (g r i z y)
    Returns
    -------
    :cutout : :class:`~astropy.io.fits.HDUList` or None
    """

    sdss_baseurl = "https://data.sdss.org/sas"
    logger.debug(f'''SDSS position: {position}''')
    xid = SDSS.query_region(position, radius=0.05 * u.deg)
    logger.debug(f'''SDSS response: {xid}''')
    if xid is None or len(xid) == 0:
        return None

    image_pos = SkyCoord(xid['ra'], xid['dec'], unit=u.deg)
    sep = position.separation(image_pos)
    iSep = np.where(sep == np.min(sep))[0]

    # old (better, but deprecated) version
    # url = f"https://dr12.sdss.org/fields/raDec?ra={position.ra.deg}&dec={position.dec.deg}"
    # print(url)
    # rt = requests.get(url)

    # regex = r"<dt>run<\/dt>.*<dd>.*<\/dd>"
    run = xid['run'][iSep][0]  # re.findall("<dt>run</dt>\n.*<dd>([0-9]+)</dd>", rt.text)[0]
    rerun = xid['rerun'][iSep][0]  # re.findall("<dt>rerun</dt>\n.*<dd>([0-9]+)</dd>", rt.text)[0]
    camcol = xid['camcol'][iSep][0]  # re.findall("<dt>camcol</dt>\n.*<dd>([0-9]+)</dd>", rt.text)[0]
    field = xid['field'][iSep][0]  # re.findall("<dt>field</dt>\n.*<dd>([0-9]+)</dd>", rt.text)[0]

    # a little latency so that we don't look like a bot to SDSS?
    time.sleep(1)
    link = SDSS.IMAGING_URL_SUFFIX.format(
        base=sdss_baseurl,
        run=int(run),
        dr=16,
        instrument="eboss",
        rerun=int(rerun),
        camcol=int(camcol),
        field=int(field),
        band=filter,
    )

    fits_image = fits.open(link, cache=None)

    wcs = WCS(fits_image[0].header)
    cutout = Cutout2D(fits_image[0].data, position, image_size, wcs=wcs)
    fits_image[0].data = cutout.data
    fits_image[0].header.update(cutout.wcs.to_header())

    # else:
    #    fits_image = None

    return fits_image


download_function_dict = {
    "PanSTARRS": panstarrs_cutout,
    "GALEX": galex_cutout,
    "2MASS": TWOMASS_cutout,
    "WISE": WISE_cutout,
    "DES": DES_cutout,
    "SDSS": SDSS_cutout,
}


def cutout(transient, survey, fov=Quantity(0.1, unit="deg"),
           download_max_tries=settings.CUTOUT_DOWNLOAD_MAX_TRIES,
           download_sleep_time=settings.CUTOUT_DOWNLOAD_SLEEP_TIME):
    """
    Download image cutout data from a survey.
    Parameters
    ----------
    :position : :class:`~astropy.coordinates.SkyCoord`
        Target centre position of the cutout image to be downloaded.
    :survey : :class: Survey
        Named tuple containing metadata for the survey the image is to be
        downloaded from.
    :fov : :class:`~astropy.units.Quantity`,
    default=Quantity(0.2,unit='deg')
        Field of view of the cutout image, angular length of one of the sides
        of the square cutout. Angular astropy quantity. Default is angular
        length of 0.2 degrees.
    Returns
    -------
    :cutout : :class:`~astropy.io.fits.HDUList` or None
        Image cutout in fits format or if the image cannot be download due to a
        `ReadTimeoutError` None will be returned.
    """
    # need to make sure the cache doesn't overfill
    astropy.utils.data.clear_download_cache()
    num_pixels = int(fov.to(u.arcsec).value / survey.pixel_size_arcsec)

    status = 1
    n_iter = 0
    error = None
    assert download_max_tries > 0
    assert download_sleep_time >= 0
    while status == 1 and n_iter < download_max_tries:
        if n_iter > 0:
            logger.info(f'Retrying download ({n_iter + 1}/{download_max_tries}) "{survey}"...')
        if survey.image_download_method == "hips":
            try:
                fits = hips_cutout(transient, survey, image_size=num_pixels)
                status = 0
            except Exception as err:
                print(f"Connection timed out, could not download {survey.name} data")
                fits = None
                status = 1
                error = err
        else:
            survey_name, filter = survey.name.split("_")
            try:
                fits = download_function_dict[survey_name](
                    transient, filter=filter, image_size=num_pixels
                )
                status = 0
            except Exception as err:
                print(f"Could not download {survey.name} data")
                print(f"exception: {err}")
                fits = None
                status = 1
                error = err
        n_iter += 1
        if status == 1:
            time.sleep(download_sleep_time)

    return fits, status, error
