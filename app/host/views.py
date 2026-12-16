import django_filters
import os
import json
import csv
import io
import base64
import numpy as np
from dotmap import DotMap
from django.contrib.auth.decorators import login_required, permission_required
from django.db.models import Q
from django.http import HttpResponse, JsonResponse
from django.http import HttpResponseRedirect
from django.shortcuts import get_object_or_404
from django.shortcuts import render
from django.urls import reverse_lazy
from django.core.exceptions import ValidationError
from django.core.cache import cache
import urllib.request
from django_tables2 import RequestConfig
from host.forms import ImageGetForm
from host.forms import TransientUploadForm
from host.host_utils import import_transient_info
from host.host_utils import select_aperture
from host.host_utils import select_best_cutout
from host.host_utils import get_latest_dataset_revision
from host.host_utils import get_all_task_prerequisites
from host.models import Alias
from host.models import Aperture
from host.models import AperturePhotometry
from host.models import Cutout
from host.models import Filter
from host.models import SEDFittingResult
from host.models import TaskRegister
from host.models import Task
from host.models import Status
from host.models import Transient
from host.models import Host
from host.models import HostSpectrum
from host.plotting_utils import plot_bar_chart
from host.plotting_utils import plot_cutout_image
from host.plotting_utils import render_sed_plot
from host.plotting_utils import plot_sed
from host.plotting_utils import render_host_spectrum_plot
from host.tables import TransientTable
from host.tasks import import_transient_list
from host.tasks import retrigger_transient
from host.object_store import ObjectStore
from host.aperture_utils import fit_ellipse_to_point_list, update_aperture_from_fit
# from silk.profiling.profiler import silk_profile
from django.template.loader import render_to_string
from django.conf import settings
from celery import shared_task
from host.decorators import log_usage_metric
from host.host_utils import ARCSEC_DEC_IN_DEG
from host.host_utils import ARCSEC_RA_IN_DEG
from host.host_utils import select_cutout_aperture

from host.log import get_logger
logger = get_logger(__name__)


def filter_transient_categories(qs, value, task_register=None):
    if task_register is None:
        task_register = TaskRegister.objects.all()
    if value == "Transients with Basic Information":
        qs = qs.filter(
            pk__in=task_register.filter(
                task__name="Transient MWEBV", status__message="processed"
            ).values("transient")
        )
    elif value == "Transients with Matched Hosts":
        qs = qs.filter(
            pk__in=task_register.filter(
                task__name="Host match", status__message="processed"
            ).values("transient")
        )
    elif value == "Transients with Photometry":
        qs = qs.filter(
            Q(
                pk__in=task_register.filter(
                    task__name="Local aperture photometry",
                    status__message="processed",
                ).values("transient")
            ) | Q(
                pk__in=task_register.filter(
                    task__name="Global aperture photometry",
                    status__message="processed",
                ).values("transient")
            )
        )
    elif value == "Transients with SED Fitting":
        qs = qs.filter(
            Q(
                pk__in=task_register.filter(
                    task__name="Local host SED inference",
                    status__message="processed",
                ).values("transient")
            ) | Q(
                pk__in=task_register.filter(
                    task__name="Global host SED inference",
                    status__message="processed",
                ).values("transient")
            )
        )
    elif value == "Finished Transients":
        qs = qs.filter(
            ~Q(
                pk__in=task_register.filter(~Q(status__message="processed")).values(
                    "transient"
                )
            )
        )

    return qs


class TransientFilter(django_filters.FilterSet):
    hostmatch = django_filters.ChoiceFilter(
        choices=[
            ("All Transients", "All Transients"),
            ("Transients with Matched Hosts", "Transients with Matched Hosts"),
            ("Transients with Photometry", "Transients with Photometry"),
            ("Transients with SED Fitting", "Transients with SED Fitting"),
            ("Finished Transients", "Finished Transients"),
        ],
        method="filter_transients",
        label="Search",
        empty_label=None,
        null_label=None,
    )
    ex = django_filters.CharFilter(
        field_name="name", lookup_expr="contains", label="Name"
    )

    class Meta:
        model = Transient
        fields = ["hostmatch", "ex"]

    def filter_transients(self, qs, name, value):
        qs = filter_transient_categories(qs, value)

        return qs


# @silk_profile(name="List transients")
@log_usage_metric()
def transient_list(request):
    transients = Transient.objects.order_by("-public_timestamp")
    transientfilter = TransientFilter(request.GET, queryset=transients)

    table = TransientTable(transientfilter.qs)
    RequestConfig(request, paginate={"per_page": 50}).configure(table)

    context = {"transients": transients, "table": table, "filter": transientfilter}
    return render(request, "transient_list.html", context)


@login_required
def api_token(request):
    return render(request, "api_token.html", {})


@permission_required("host.upload_transient", raise_exception=True)
@log_usage_metric()
def add_transient(request):
    def identify_existing_transients(transients=[]):
        '''Input "transients" is a list of dicts of the form:
            [{
                'name': str (required),
                'ra_deg': float (optional),
                'dec_deg': float (optional),
            }]
        '''
        errors = []
        transient_names = [tr['name'] for tr in transients]
        existing_transients = list(Transient.objects.filter(name__in=transient_names))
        # Filter the input transients list for members with names not found in the existing_transients object list
        nonexisting_transients = [new_tr for new_tr in transients
                                  if new_tr['name'] not in [tr.name for tr in existing_transients]]
        # Discard any transients whose coordinates are too close to an existing transient
        new_transients = []
        for transient in nonexisting_transients:
            if ('ra_deg' in transient
                    and 'dec_deg' in transient
                    and isinstance(transient['ra_deg'], float)
                    and isinstance(transient['dec_deg'], float)):
                proximate_transients = list(Transient.objects.filter(
                    Q(ra_deg__gte=transient['ra_deg'] - ARCSEC_RA_IN_DEG)
                    & Q(ra_deg__lte=transient['ra_deg'] + ARCSEC_RA_IN_DEG)
                    & Q(dec_deg__gte=transient['dec_deg'] - ARCSEC_DEC_IN_DEG)
                    & Q(dec_deg__lte=transient['dec_deg'] + ARCSEC_DEC_IN_DEG)))
            else:
                proximate_transients = []
            if proximate_transients:
                # If there are transients too close, discard the input transient
                prox_trans_names = ', '.join([tr.name for tr in proximate_transients])
                err_msg = (f'''Transient "{transient['name']}" is within 1 arcsec of existing transient(s) '''
                           f'''{prox_trans_names}. Discarding.''')
                logger.info(err_msg)
                ctx.errors.append(err_msg)
                # Append proximate transients to the list of existing transients
                for proximate_transient in proximate_transients:
                    if proximate_transient.name not in [tr.name for tr in existing_transients]:
                        existing_transients.append(proximate_transient)
            else:
                # if there are no nearby transients, consider the input transient new
                new_transients.append(transient)
        existing_transient_names = [tr.name for tr in existing_transients]
        new_transient_names = [tr['name'] for tr in new_transients]
        logger.info(f'''Existing transients detected: {','.join(existing_transient_names)}''')
        return existing_transient_names, new_transient_names, errors

    def process_transient_update(existing_transient, row_dict):
        def key_mapping(key):
            '''Map the keys of the form input to the corresponding object field names.'''
            if key == 'specclass':
                return 'spectroscopic_class'
            if key.startswith('host_'):
                return key.replace('host_', '')
            if key.startswith('aperture_'):
                return key.replace('aperture_', '')
            return key

        transient_fields = [
            'redshift',
            'ra_deg',
            'dec_deg',
            'specclass',
            'update_comment',
        ]
        aperture_fields = [
            'aperture_semi_major_axis_arcsec',
            'aperture_semi_minor_axis_arcsec',
            'aperture_orientation_deg',
        ]
        host_fields = [
            'host_name',
            'host_ra_deg',
            'host_dec_deg',
            'host_redshift',
        ]
        float_fields = [
            'redshift',
            'ra_deg',
            'dec_deg',
            'host_ra_deg',
            'host_dec_deg',
            'host_redshift',
            'aperture_semi_major_axis_arcsec',
            'aperture_semi_minor_axis_arcsec',
            'aperture_orientation_deg',
        ]
        # Parse raw string values and convert to appropriate types
        # TODO: There should be error handling here to return HTTP 400 in the case of invalid input
        transient = {}
        logger.debug(f'Parsing row: {row_dict}')
        for key, value in row_dict.items():
            # Strip all extraneous space characters from string values
            transient[key] = value.strip()
            # If the value is "none", set to Python None value
            if transient[key].lower() == "none":
                transient[key] = None
                continue
            # Parse floating point values
            if key in float_fields:
                transient[key] = float(value)
            # Update existing transient with provided values
            if key in transient_fields:
                setattr(existing_transient, key_mapping(key), transient[key])

        # If any of the relevant host-related values were provided, update the associated Host object
        update_host = any([value for key, value in transient.items() if key in host_fields])
        if update_host:
            try:
                host = Host.objects.get(transient__name=transient['name'])
            except Host.DoesNotExist:
                # if any host info is being updated, we might need to create a Host object
                host = Host.objects.create(
                    ra_deg=transient['host_ra_deg'],
                    dec_deg=transient['host_dec_deg'],
                    transient=existing_transient
                )
            # Update the Host object with the provided values
            for key in host_fields:
                setattr(host, key_mapping(key), transient[key])
            logger.debug(f'Updated host: {host.name}, {host.ra_deg}, {host.dec_deg}, {host.redshift}')

        # If any of the relevant aperture-related values were provided, update the associated object
        update_aperture = any([value for key, value in transient.items() if key in aperture_fields])
        if update_aperture:

            cutouts = Cutout.objects.filter(transient=existing_transient).filter(~Q(fits=""))
            aperture_cutout = select_cutout_aperture(cutouts, choice=0)[0]

            # we need to delete any other global apertures associated with this transient
            # if we want to update the parameters.
            other_apertures = Aperture.objects.filter(
                transient__name=transient['name'],
                type='global'
            ).exclude(
                cutout__filter=aperture_cutout.filter
            )
            # we also need to delete any global photometry associated with those apertures
            for other_aperture in other_apertures:
                AperturePhotometry.objects.filter(aperture=other_aperture).delete()
            other_apertures.delete()
            if not update_host:
                host = Host.objects.get(transient__name=transient['name'])
            try:
                aperture = Aperture.objects.get(
                    transient__name=transient['name'],
                    cutout__filter=aperture_cutout.filter,
                    type='global'
                )
                if update_host:
                    aperture.ra_deg = host.ra_deg
                    aperture.dec_deg = host.dec_deg
                # Update the Aperture object with the provided values
                for key in aperture_fields:
                    setattr(aperture, key_mapping(key), transient[key])
            except Aperture.DoesNotExist:
                aperture = Aperture.objects.create(
                    name=f"{existing_transient.name}_{aperture_cutout.filter.name}_global",
                    cutout=aperture_cutout,
                    transient=existing_transient,
                    ra_deg=host.ra_deg,
                    dec_deg=host.dec_deg,
                    orientation_deg=transient['aperture_orientation_deg'],
                    semi_major_axis_arcsec=transient['aperture_semi_major_axis_arcsec'],
                    semi_minor_axis_arcsec=transient['aperture_semi_minor_axis_arcsec'],
                    type='global')
        # Determine which fields were updated and store in the Transient object
        ignored_fields = [
            'update_comment',
            'name',
        ]
        fields_updated = [key for key, value in transient.items()
                          if key not in ignored_fields and value is not None]
        existing_transient.update_fields = ','.join(fields_updated)

        # if we made it all the way to the end, we can save
        existing_transient.save()
        if update_host:
            host.save()
        if update_aperture:
            aperture.save()
        # If only the host name was updated, set update_host to False to avoid unnecessary recalculations.
        significant_host_fields = [field for field in host_fields if field != 'host_name']
        update_host = any([value for key, value in transient.items() if key in significant_host_fields])
        return existing_transient, update_host, update_aperture

    def retrigger_updated_transient_workflow(existing_transient, update_host, update_aperture):
        # reset the relevant task statuses to "not processed" so that they can be re-triggered.
        # this is a pretty annoying set of logic, the goal is not to reprocess any jobs that
        # would override the customized data
        tasknames_to_redo = []
        tasknames_to_skip = []
        fields_updated = existing_transient.update_fields.split(',')
        if 'ra_deg' in fields_updated or 'dec_deg' in fields_updated:
            # If the coordinates change, reprocess the entire workflow.
            tasknames_to_redo += [name for name in get_all_task_prerequisites().keys()]
        if 'redshift' in fields_updated or 'host_redshift' in fields_updated:
            # If the redshift is updated, skip the host-related tasks that could overwrite the value,
            # and rerun local photometry and SED fitting tasks.
            tasknames_to_skip += [
                'Host match',
                'Host information',
            ]
            tasknames_to_redo += [
                'Local aperture photometry',
                'Validate local photometry',
                'Local host SED inference',
                'Global host SED inference',
            ]
        if update_host:
            # If the host info has been updated (name, position, redshift), skip host matching
            # but rerun all other host-related calculations
            tasknames_to_skip += [
                'Host match',
            ]
            tasknames_to_redo += [
                'Cutout download',
                'Transient MWEBV',
                'Host information',  # This task will be skipped if a redshift value was updated
                'Host MWEBV',
                'Global aperture construction',
                'Global aperture photometry',
                'Validate global photometry',
                'Crop transient images',
                'Global host SED inference',
                'Host spectrum download',
                'Generate thumbnail host spectrum',
            ]
        if update_aperture:
            tasknames_to_skip += [
                'Global aperture construction',
            ]
            tasknames_to_redo += [
                'Global aperture photometry',
                'Validate global photometry',
                'Global host SED inference',
            ]
        # Ensure that no tasks are rerun that should be skipped. Skipping tasks takes precedence over rerunning.
        tasknames_to_redo = [tnr for tnr in tasknames_to_redo if tnr not in tasknames_to_skip]
        # Discard any duplicates in the lists if present
        tasknames_to_redo = np.unique(tasknames_to_redo)
        tasknames_to_skip = np.unique(tasknames_to_skip)
        # Reset status of tasks that should be run again based on the updated information.
        tasks_to_redo = TaskRegister.objects.filter(transient=existing_transient,
                                                    task__name__in=tasknames_to_redo)
        logger.debug(f'''Tasks to redo: {tasks_to_redo}''')
        for tr in tasks_to_redo:
            tr.status = Status.objects.get(message='not processed')
            tr.save()
        # Tasks that could alter the updated information if executed should be marked as
        # processed to ensure they will not executed when rerunning the transient workflow,
        # even if they originally had an error or unprocessed status.
        tasks_to_skip = TaskRegister.objects.filter(transient=existing_transient,
                                                    task__name__in=tasknames_to_skip)
        logger.debug(f'''Tasks to skip: {tasks_to_skip}''')
        for tr in tasks_to_skip:
            tr.status = Status.objects.get(message='processed')
            tr.save()
        # Retrigger workflows for updated transients
        logger.info(f'''Retriggering workflow for transient "{existing_transient.name}"''')
        retrigger_transient.delay(transient_name=existing_transient.name)
        return existing_transient.name

    def add_by_archive_file(ctx):
        """Import transient dataset from an uploaded archive file"""
        logger.debug('Importing transient from uploaded archive file...')
        ctx.file_imported_transient_names, import_failures = import_transient_info(request.FILES["file"])
        for import_failure in import_failures:
            ctx.errors.append(f'''Failed to import "{import_failure['transient_name']}": '''
                              f'''"{import_failure['err_msg']}"''')
        return ctx

    def add_by_name(ctx):
        """Schedule a list of transient names to be imported from TNS asynchronously"""
        transient_names = [transient_name.strip() for transient_name in tns_names.splitlines()]
        ctx.existing_transient_names, ctx.imported_transient_names, identify_errors = identify_existing_transients([{
            'name': name,
            'ra_deg': None,
            'dec_deg': None,
        } for name in transient_names])
        ctx.errors.extend(identify_errors)
        # Trigger import and processing of new transients
        import_transient_list.delay(ctx.imported_transient_names)
        return ctx

    def add_by_manual_info(ctx):
        """Add transients from data input as a CSV-formatted table"""
        trans_info_set = []
        reader = csv.DictReader(io.StringIO(full_info), fieldnames=[
            'name',
            'ra',
            'dec',
            'redshift',
            'specclass',
            'display_name',
        ])
        for transient in reader:
            try:
                if transient['display_name'].lower().strip() == "none":
                    display_name = None
                else:
                    display_name = transient['display_name'].strip()
                if transient['specclass'].lower().strip() == "none":
                    spectroscopic_class = None
                else:
                    spectroscopic_class = transient['specclass'].strip()
                if transient['redshift'].lower().strip() == "none":
                    redshift = None
                else:
                    redshift = float(transient['redshift'].strip())
                trans_info = {
                    "name": transient['name'].strip(),
                    "ra_deg": float(transient['ra'].strip()),
                    "dec_deg": float(transient['dec'].strip()),
                    "redshift": redshift,
                    "spectroscopic_class": spectroscopic_class,
                    "tns_id": 0,
                    "tns_prefix": "",
                    "added_by": request.user,
                    "display_name": display_name,
                }
            except Exception as err:
                err_msg = f'''Error parsing line "{transient}": {err}'''
                logger.error(err_msg)
                ctx.errors.append(err_msg)
                continue
            trans_info_set.append(trans_info)
        ctx.existing_transient_names, new_transient_names, identify_errors = identify_existing_transients([{
            'name': trans_info['name'],
            'ra_deg': trans_info['ra_deg'],
            'dec_deg': trans_info['dec_deg'],
        } for trans_info in trans_info_set])
        ctx.errors.extend(identify_errors)
        for transient_name in new_transient_names:
            trans_info = [trans_info for trans_info in trans_info_set
                          if trans_info['name'] == transient_name][0]
            trans_name = trans_info["name"]
            try:
                # This appears redundant to the lower-lever validation of new Transient objects,
                # but it allows us to provide the user specific error information.
                Transient.validate_name(trans_name)
            except ValidationError as err:
                logger.error(err.message)
                ctx.errors.append(err.message)
                continue
            try:
                Transient.objects.create(**trans_info)
                ctx.defined_transient_names += [trans_name]
            except Exception as err:
                err_msg = f'Error creating transient: {err}'
                logger.error(err_msg)
                ctx.errors.append(err_msg)
        # Trigger processing of new transients
        import_transient_list.delay(ctx.defined_transient_names)
        # update transient or host properties
        return ctx

    def update_existing(ctx):
        """Update existing transients from data input as a CSV-formatted table"""
        reader = csv.DictReader(io.StringIO(update_info), fieldnames=[
            'name',
            'ra_deg',
            'dec_deg',
            'redshift',
            'specclass',
            'host_name',
            'host_ra_deg',
            'host_dec_deg',
            'host_redshift',
            'aperture_semi_major_axis_arcsec',
            'aperture_semi_minor_axis_arcsec',
            'aperture_orientation_deg',
            'update_comment',
        ])
        for row_dict in reader:
            try:
                # For each transient in the update table, update/create the associated Host object
                # and update/create the associated global Aperture object if necessary.
                existing_transient = Transient.objects.get(name=row_dict['name'])
                existing_transient, update_host, update_aperture = process_transient_update(existing_transient,
                                                                                            row_dict)
                ctx.updated_transient_names.append(retrigger_updated_transient_workflow(existing_transient,
                                                                                        update_host,
                                                                                        update_aperture))
            except Transient.DoesNotExist:
                ctx.not_existing_transient_names += [row_dict['name']]
                continue
            except Exception as err:
                err_msg = f'''Error parsing line "{row_dict}": {err}'''
                logger.error(err_msg)
                ctx.errors.append(err_msg)
                continue
        return ctx

    # Initialize context for HTML template
    ctx = DotMap({
        "errors": [],
        "defined_transient_names": [],
        "imported_transient_names": [],
        "file_imported_transient_names": [],
        "existing_transient_names": [],
        "not_existing_transient_names": [],
        "updated_transient_names": [],
    })
    # Display empty form awaiting input
    if request.method != "POST":
        ctx.form = TransientUploadForm()
        return render(request, "add_transient.html", ctx)
    # Process submitted form data
    ctx.form = TransientUploadForm(request.POST, request.FILES)
    if not ctx.form.is_valid():
        return render(request, "add_transient.html", ctx)
    tns_names = ctx.form.cleaned_data["tns_names"]
    full_info = ctx.form.cleaned_data["full_info"]
    update_info = ctx.form.cleaned_data["update_info"]

    if "file" in request.FILES:
        # Import transient dataset from an uploaded archive file
        ctx = add_by_archive_file(ctx)
    elif tns_names:
        # Schedule a list of transient names to be imported from TNS asynchronously
        ctx = add_by_name(ctx)
    elif full_info:
        # Add transients from data input as a CSV-formatted table
        ctx = add_by_manual_info(ctx)
    elif update_info:
        # Update existing transients from data input as a CSV-formatted table
        ctx = update_existing(ctx)
    return render(request, "add_transient.html", ctx)


# @silk_profile(name="Transient result for some transient")
@log_usage_metric()
def results(request, transient_name):
    param_var_ptype = (
        [
            "{\\rm log}_{10}(M_{\\ast}/M_{\\odot})\\,",
            "{\\rm log}_{10}({\\rm SFR})",
            "{\\rm log}_{10}({\\rm sSFR})",
            "{\\rm stellar\\ age}",
            "{\\rm log}_{10}(Z_{\\ast}/Z_{\\odot})",
            "{\\rm log}_{10}(Z_{gas}/Z_{\\odot})\\,",
            "\\tau_2",
            "\\delta",
            "\\tau_1/\\tau_2",
            "Q_{PAH}",
            "U_{min}",
            "{\\rm log}_{10}(\\gamma_e)\\,",
            "{\\rm log}_{10}(f_{AGN})\\,",
            "{\\rm log}_{10}(\\tau_{AGN})\\,"
        ],
        [
            "log_mass",
            "log_sfr",
            "log_ssfr",
            "log_age",
            "logzsol",
            "gas_logz",
            "dust2",
            "dust_index",
            "dust1_fraction",
            "duste_qpah",
            "duste_umin",
            "log_duste_gamma",
            "log_fagn",
            "log_agn_tau"
        ],
        [
            "normal",
            "normal",
            "normal",
            "normal",
            "Metallicity",
            "Metallicity",
            "Dust",
            "Dust",
            "Dust",
            "Dust",
            "Dust",
            "Dust",
            "AGN",
            "AGN"]
    )

    def user_warning(transient):
        # check for user warnings
        is_warning = False
        for u in transient.taskregister_set.all().values_list("user_warning", flat=True):
            is_warning |= u
        return {'warning': is_warning}

    def compile_workflow_status(transient):
        class workflow_diagram():
            def __init__(self, name='', message='', badge='', fill_color=''):
                self.name = name
                self.message = message
                self.badge = badge
                self.fill_color = fill_color
                self.fill_colors = {
                    'success': '#d5e8d4',
                    'error': '#f8cecc',
                    'warning': '#fff2cc',
                    'blank': '#aeb6bd',
                }

        # Compile a filtered and sorted TaskRegister object list for display.
        # Omit some utility tasks like thumbnail generation and cutout crop.
        transient_taskregister_set = []
        unsorted_taskregs = transient.taskregister_set.all()
        taskreg_order = [
            'Cutout download',
            'Transient MWEBV',
            'Host match',
            'Host information',
            'Host MWEBV',
            'Host spectrum download',
            'Global aperture construction',
            'Global aperture photometry',
            'Validate global photometry',
            'Global host SED inference',
            'Local aperture photometry',
            'Validate local photometry',
            'Local host SED inference',
        ]
        for task_name in taskreg_order:
            try:
                transient_taskregister_set.append(
                    [taskreg for taskreg in unsorted_taskregs if taskreg.task.name == task_name][0])
            except IndexError:
                missing_tr = TaskRegister()
                missing_tr.task = Task(name=task_name)
                missing_tr.status = Status.objects.get(message__exact="not processed")
                transient_taskregister_set.append(missing_tr)
        workflow_diagrams = []
        for item in transient_taskregister_set:
            # Configure workflow diagram
            diagram_settings = workflow_diagram(
                name=item.task.name,
                message=item.status.message,
                badge=item.status.badge,
                fill_color=workflow_diagram().fill_colors[item.status.type],
            )
            workflow_diagrams.append(diagram_settings)

        # Determine CSS class for workflow processing status
        if transient.processing_status == "blocked":
            processing_status_badge_class = "badge bg-danger"
        elif transient.processing_status == "processing":
            processing_status_badge_class = "badge bg-warning"
        elif transient.processing_status == "completed":
            processing_status_badge_class = "badge bg-success"
        else:
            processing_status_badge_class = "badge bg-secondary"
        return {
            "transient": transient,
            "transient_taskregister_set": transient_taskregister_set,
            "workflow_diagrams": workflow_diagrams,
            "processing_status_badge_class": processing_status_badge_class,
        }

    def compile_photometry_results(transient, scope):
        '''Compile aperture photometry results'''
        assert scope in ["local", "global"]
        if scope == 'local':
            aperture_photometry = AperturePhotometry.objects.filter(
                transient=transient,
                aperture__type__exact=scope,
                flux__isnull=False,
                is_validated="true",
            ).order_by(
                'filter__wavelength_eff_angstrom'
            ).prefetch_related()
            return {
                "local_aperture_photometry": aperture_photometry,
            }
        elif scope == 'global':
            aperture_photometry = AperturePhotometry.objects.filter(
                transient=transient,
                aperture__type__exact=scope,
                flux__isnull=False,
            ).filter(
                Q(is_validated="true") | Q(is_validated="contamination warning")
            ).order_by(
                'filter__wavelength_eff_angstrom'
            ).prefetch_related()
            contam_warning = len(aperture_photometry.filter(is_validated="contamination warning")) > 0
            return {
                "global_aperture_photometry": aperture_photometry,
                "contam_warning": contam_warning,
            }

    def compile_sed_results(transient, category, scope):
        '''Compile SED results for data tables'''
        assert scope in ["local", "global"]
        assert category in ["base", "sfh"]

        sed_obj = SEDFittingResult.objects.filter(transient=transient, aperture__type__exact=scope)
        results = ()
        obj_id = None
        if sed_obj.exists():
            obj_id = sed_obj[0].id
        if category == 'base':
            # Compile spectral energy distribution results
            for param, var, ptype in zip(*param_var_ptype):
                if sed_obj.exists():
                    results += (
                        (
                            param,
                            sed_obj[0].__dict__[f"{var}_16"],
                            sed_obj[0].__dict__[f"{var}_50"],
                            sed_obj[0].__dict__[f"{var}_84"],
                            ptype,
                        ),
                    )
        elif category == 'sfh':
            # Compile star formation history results
            if sed_obj.exists():
                for sh in sed_obj[0].logsfh.all():
                    results += (
                        (
                            sh.logsfr_16,
                            sh.logsfr_50,
                            sh.logsfr_84,
                            sh.logsfr_tmin,
                            sh.logsfr_tmax
                        ),
                    )
        return results, obj_id

    # Acquire the transient object or return 404 not found
    try:
        transient = Transient.objects.get(name__exact=transient_name)
        transient_aliases = Alias.objects.filter(transient=transient)
        host_aliases = Alias.objects.filter(host=transient.host)
    except Transient.DoesNotExist:
        return render(request, "transient_404.html", status=404)

    # Collect all cutouts with FITS files
    all_cutouts = Cutout.objects.filter(transient__name__exact=transient.name).filter(~Q(fits=""))
    filters = [cutout.filter.name for cutout in all_cutouts]
    filter_status = {
        filter_.name: ("yes" if filter_.name in filters else "no")
        for filter_ in Filter.objects.all()
    }
    cutout_ids = {
        cutout.filter.name: cutout.pk
        for cutout in all_cutouts
    }

    # Compile aperture details
    global_aperture = select_aperture(transient)
    local_aperture = Aperture.objects.filter(type__exact="local", transient=transient)

    # Generate filter selection form and choose cutout to display
    cutout = select_best_cutout(transient.name)
    image_data = b''
    image_data_encoded = ''
    bokeh_cutout_context = {}
    if request.method == "GET":
        filter_select_form = ImageGetForm(filter_choices=filters)
        # Choose the cutout from the available filters using the priority define in select_cutout_aperture()
        if cutout:
            # Download thumbnail image from object store
            # TODO: Replace this with something like Django's template fragment caching
            #       or perhaps serve the thumbnails directly from the bucket using an S3-to-HTTP proxy.
            s3 = ObjectStore()
            thumbnail_filepath = cutout.fits.name.replace(".fits", ".jpg")
            thumbnail_object_key = os.path.join(settings.S3_BASE_PATH, thumbnail_filepath.strip('/'))
            try:
                image_data = s3.get_object(path=thumbnail_object_key)
            except Exception as err:
                logger.debug(f'''Error downloading thumbnail object: "{thumbnail_object_key}": {err}''')
                image_data = b''
            image_data_encoded = base64.b64encode(image_data).decode()
        # If the thumbnail is not available, display the Bokeh cutout plot
        if image_data == b'':
            try:
                bokeh_cutout_context = plot_cutout_image(
                    cutout=cutout,
                    transient=transient,
                    global_aperture=global_aperture.prefetch_related(),
                    local_aperture=local_aperture.prefetch_related(),
                    can_edit_aperture=request.user.has_perm("host.upload_transient"),
                )
            except Exception as err:
                logger.error(f'''Error rendering cutout plot: {err}''')
                bokeh_cutout_context = {}
            image_data_encoded = base64.b64encode(image_data).decode()

    # Download the SED thumbnails if they exist
    s3 = ObjectStore()
    interactive_sed_plot = {}
    image_data_encoded_sed = {}
    for scope in ['local', 'global']:
        image_data = b''
        interactive_sed_plot[scope] = {}
        image_data_encoded_sed[scope] = ''
        sed_obj = SEDFittingResult.objects.filter(transient=transient, aperture__type__exact=scope)
        if sed_obj.exists():
            sed_filepath = sed_obj[0].posterior.name
            thumbnail_filepath = sed_filepath.replace(".h5", ".jpg")
            thumbnail_object_key = os.path.join(settings.S3_BASE_PATH, thumbnail_filepath.strip('/'))
            try:
                logger.debug(f'''Downloading thumbnail object: "{thumbnail_object_key}"...''')
                image_data = s3.get_object(path=thumbnail_object_key)
            except Exception as err:
                logger.debug(f'''Error downloading thumbnail object: "{thumbnail_object_key}": {err}''')
                image_data = b''
            image_data_encoded_sed[scope] = base64.b64encode(image_data).decode()
            interactive_sed_plot[scope] = {}
        # If there are no SED plot thumbnails, render the interactive plots
        if image_data == b'':
            try:
                interactive_sed_plot[scope] = render_sed_plot(transient, scope)
            except Exception as err:
                logger.error(f'''Error rendering SED plot: {err}''')
                try:
                    interactive_sed_plot[scope] = plot_sed(
                        transient=transient,
                        type=scope,
                        sed_results_file=None,
                        sed_modeldata_file=None,
                    )
                except Exception as err2:
                    logger.error(f'''Error rendering SED plot: {err2}''')
                    interactive_sed_plot[scope] = {}

    # Download the host spectrum thumbnail if it exists
    interactive_host_spec_plot = {}
    image_data = b''
    host_spectrum = HostSpectrum.objects.filter(host=transient.host).first() if transient.host else None
    if host_spectrum is not None and host_spectrum.spectrum_file:
        thumbnail_filepath = host_spectrum.spectrum_file.name.replace(".fits", ".jpg")
        thumbnail_object_key = os.path.join(settings.S3_BASE_PATH, thumbnail_filepath.strip('/'))
        try:
            logger.debug(f'''Downloading thumbnail object: "{thumbnail_object_key}"...''')
            image_data = s3.get_object(path=thumbnail_object_key)
        except Exception as err:
            logger.debug(f'''Error downloading thumbnail object: "{thumbnail_object_key}": {err}''')
            image_data = b''
    image_data_encoded_host_spec = base64.b64encode(image_data).decode()
    # If there is no spectrum plot thumbnail, render the interactive plot
    if image_data == b'':
        try:
            interactive_host_spec_plot = render_host_spectrum_plot(transient)
        except Exception as err:
            logger.error(f'''Error rendering host spectrum plot: {err}''')
            interactive_host_spec_plot = {}
    # Determine latest dataset revision (consistent with displayed data)
    dataset_revision = get_latest_dataset_revision(transient.name)
    dataset_version = dataset_revision.revision if dataset_revision else 0
    # Construct the Django render() function context
    results_local_sed_results, obj_id_local_sed_results = compile_sed_results(transient, 'base', 'local')
    results_global_sed_results, obj_id_global_sed_results = compile_sed_results(transient, 'base', 'global')
    results_local_sfh_results, obj_id_local_sfh_results = compile_sed_results(transient, 'sfh', 'local')
    results_global_sfh_results, obj_id_global_sfh_results = compile_sed_results(transient, 'sfh', 'global')
    context = {
        **{
            "transient": transient,
            "transient_aliases": ', '.join([alias.alias for alias in transient_aliases]),
            "host_aliases": ', '.join([alias.alias for alias in host_aliases]),
            "filter_select_form": filter_select_form,
            "filter_status": filter_status,
            "cutout_ids": cutout_ids,
            "local_aperture": local_aperture[0] if local_aperture.exists() else None,
            "global_aperture": global_aperture[0] if global_aperture.exists() else None,
            "local_sed_results": results_local_sed_results,
            "global_sed_results": results_global_sed_results,
            "local_sfh_results": results_local_sfh_results,
            "global_sfh_results": results_global_sfh_results,
            "obj_id_local_sed_results": obj_id_local_sed_results,
            "obj_id_global_sed_results": obj_id_global_sed_results,
            "is_auth": request.user.is_authenticated,
            "image_data_encoded": image_data_encoded,
            "image_data_encoded_sed_local": image_data_encoded_sed['local'],
            "image_data_encoded_sed_global": image_data_encoded_sed['global'],
            "image_data_encoded_host_spec": image_data_encoded_host_spec,
            "dataset_version": dataset_version,
        },
        **bokeh_cutout_context,
        **user_warning(transient),
        **compile_photometry_results(transient, 'local'),
        **compile_photometry_results(transient, 'global'),
        **compile_workflow_status(transient),
        **interactive_sed_plot['local'],
        **interactive_sed_plot['global'],
        **interactive_host_spec_plot,
    }
    # Return rendered HTML content
    return render(request, "results.html", context)


@log_usage_metric()
def acknowledgements(request):
    context = {}
    return render(request, "acknowledgements.html", context)


@log_usage_metric()
def team(request):
    context = {}
    return render(request, "team_members.html", context)


@log_usage_metric()
def status_monitor_proxy(request):
    """Server-side pass-through for the status monitor API (it doesn't allow browser CORS reads)."""
    if settings.SERVICE_MONITOR_API_URL == "":
        return HttpResponse({}, content_type="application/json")
    try:
        data = cache.get("status_monitor_json")
    except Exception:
        logger.info("cache unavailable for status monitor, fetching directly")
        data = None
    if data is None:
        try:
            with urllib.request.urlopen(settings.SERVICE_MONITOR_API_URL, timeout=5) as resp:
                data = resp.read()
        except OSError:
            return JsonResponse({"error": "status monitor unreachable"}, status=502)
        try:
            cache.set("status_monitor_json", data, 300)
        except Exception:
            pass
    return HttpResponse(data, content_type="application/json")


@log_usage_metric()
def home(request):
    # This view can only reached in development mode where the webserver proxy, which serves
    # static content and governs endpoints, either does not exist or can be bypassed.
    # In this case it is assumed that the home page should be rendered on-the-fly without
    # reliance on the periodic task in Celery Beat that typically updates the rendering.
    update_home_page_statistics()
    with open(os.path.join(settings.STATIC_ROOT, 'index.html'), 'r') as fp:
        html_content = fp.read()
    return HttpResponse(html_content)


@shared_task
def update_home_page_statistics():
    analytics_results = {}

    task_register_qs = TaskRegister.objects.filter(
        status__message="processed"
    ).prefetch_related()
    for aggregate, qs_value in zip(
        [
            "Basic Information",
            "Host Identification",
            "Host Photometry",
            "Host SED Fitting",
        ],
        [
            "Transients with Basic Information",
            "Transients with Matched Hosts",
            "Transients with Photometry",
            "Transients with SED Fitting",
        ],
    ):
        analytics_results[aggregate] = len(
            filter_transient_categories(
                Transient.objects.all(), qs_value, task_register=task_register_qs
            )
        )

    processed = len(Transient.objects.filter(
        Q(processing_status="blocked") | Q(processing_status="completed")))

    in_progress = len(Transient.objects.filter(
        Q(progress__lt=100) | Q(processing_status='processing')))

    # bokeh_processing_context = plot_pie_chart(analytics_results)
    bokeh_processing_context = plot_bar_chart(analytics_results)

    html_body = render_to_string(
        "index.html",
        {
            "processed": processed,
            "in_progress": in_progress,
            **bokeh_processing_context,
            "show_profile": True,
        },
    )
    with open(os.path.join(settings.STATIC_ROOT, 'index.html'), 'w') as fp:
        fp.write(html_body)


@login_required
@log_usage_metric()
def issue_handling(request, item_id, action):
    item = get_object_or_404(TaskRegister, pk=item_id)
    if action == 'report':
        item.user_warning = True
    elif action == 'resolve':
        item.user_warning = False
    item.save()
    return HttpResponseRedirect(
        reverse_lazy("results", kwargs={"transient_name": item.transient.name})
    )


# Handler for 403 errors
def error_view(request, exception, template_name="403.html"):
    return render(request, template_name)


# Handler for 404 errors
def resource_not_found_view(request, exception, template_name="generic_404.html"):
    return render(request, template_name, status=404)


# View for the privacy policy
@log_usage_metric()
def privacy_policy(request):
    return render(request, "privacy_policy.html")


# View for the privacy policy
def healthz(request):
    return HttpResponse()


# Function for getting the SED data plot
@log_usage_metric()
def fetch_sed_plot(request):
    transient_name = request.GET.get('transient_name')
    # Acquire the transient object or return 404 not found
    try:
        transient = Transient.objects.get(name__exact=transient_name)
    except Transient.DoesNotExist:
        return JsonResponse(status=404, data={'message': 'Transient not found.'})
    scope = request.GET.get('scope')
    context = render_sed_plot(transient, scope)
    data = {
        f'bokeh_sed_{scope}_div': context[f'bokeh_sed_{scope}_div'],
        f'bokeh_sed_{scope}_script': context[f'bokeh_sed_{scope}_script'],
    }
    return JsonResponse(data)


# Function for getting the host spectrum data plot
@log_usage_metric()
def fetch_host_spectrum_plot(request):
    transient_name = request.GET.get('transient_name')
    # Acquire the transient object or return 404 not found
    try:
        transient = Transient.objects.get(name__exact=transient_name)
    except Transient.DoesNotExist:
        return JsonResponse(status=404, data={'message': 'Transient not found.'})
    context = render_host_spectrum_plot(transient)
    data = {
        'bokeh_host_spec_div': context['bokeh_host_spec_div'],
        'bokeh_host_spec_script': context['bokeh_host_spec_script'],
    }
    return JsonResponse(data)


# Function for getting the cutout FITS plot
@log_usage_metric()
def cutout_fits_plot(request):
    if request.method == 'GET':
        transient_name = request.GET.get('transient_name')
        filter = request.GET.get('filter')

        # Acquire the transient object or return 404 not found
        try:
            transient = Transient.objects.get(name__exact=transient_name)
        except Transient.DoesNotExist:
            return JsonResponse(status=404, data={'message': 'Transient not found.'})

        global_aperture = select_aperture(transient)
        local_aperture = Aperture.objects.filter(type__exact="local", transient=transient)
        if filter == '':
            cutout = select_best_cutout(transient.name)
        else:
            cutout_name = f"{transient.name}_{filter}"
            cutout = Cutout.objects.get(name__exact=cutout_name)
        bokeh_context = plot_cutout_image(
            cutout=cutout,
            transient=transient,
            global_aperture=global_aperture.prefetch_related(),
            local_aperture=local_aperture.prefetch_related(),
            can_edit_aperture=request.user.has_perm("host.upload_transient"),
        )
        return JsonResponse(bokeh_context)


@log_usage_metric()
def fit_ellipse(request):
    """Fits an ellipse to an input curve defined by discrete points using a least squares fit."""
    if request.method != 'POST':
        return JsonResponse(status=400, data={'Method not allowed.'})
    try:
        payload = json.loads(request.body)
        points = payload["points"]
        logger.debug(points[:3])
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        return JsonResponse({"error": "Expected JSON containing a points field."}, status=400)
    fit = fit_ellipse_to_point_list(points)
    if fit:
        fit['status'] = 'success'
    else:
        fit = {'status': 'failure'}
    response = fit
    logger.debug(json.dumps(response))
    return JsonResponse(response)


@log_usage_metric()
def update_global_aperture(request):
    """Updates the global aperture geometry to match a user-drawn ellipse."""
    if request.method != 'POST':
        return JsonResponse(status=400, data={'Method not allowed.'})
    try:
        payload = json.loads(request.body)
        center = payload["center"]
        major_vertices = payload["major_vertices"]
        minor_vertices = payload["minor_vertices"]
        transient_name = payload["transient_name"]
        cutout_fits_path = payload["cutout_fits_path"]
        aperture_name = payload["aperture_name"]
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError) as err:
        return JsonResponse({"error": rf"Error parsing input JSON: {err}"}, status=400)
    # Compile fit parameters and update aperture
    logger.debug(f'Updating global aperture for transient "{transient_name}": '
                 f'center: {center}, vertices: {major_vertices}, {minor_vertices}')
    update_aperture_from_fit(aperture_name=aperture_name,
                             cutout_fits_path=cutout_fits_path,
                             fit={'center': center,
                                  'major_vertices': major_vertices,
                                  'minor_vertices': minor_vertices,
                                  })
    # Delete the existing thumbnail so the new aperture is visible immediately upon page reload
    object_key = os.path.join(settings.S3_BASE_PATH,
                              cutout_fits_path.replace(".fits", ".jpg").strip('/'))
    s3 = ObjectStore()
    if s3.object_exists(object_key):
        logger.info(f'''Removing obsolete thumbnail image: "{object_key}".''')
        s3.delete_object(path=object_key)
    else:
        logger.debug(f'''Cutout file not found: "{object_key}".''')
    # Set affected workflow tasks to "not processed" and retrigger the workflow
    logger.debug(f'Resetting affected workflow tasks and retriggering transient "{transient_name}"')
    not_processed_status = Status.objects.get(message__exact="not processed")
    processed_status = Status.objects.get(message__exact="processed")
    update_task_statuses = {
        'Global aperture construction': processed_status,
        'Global aperture photometry': not_processed_status,
        'Validate global photometry': not_processed_status,
        'Global host SED inference': not_processed_status,
        'Generate thumbnail final': not_processed_status,
        'Generate thumbnail SED global': not_processed_status,
    }
    for task_name, status in update_task_statuses.items():
        tr = TaskRegister.objects.get(transient__name=transient_name, task__name=task_name)
        tr.status = status
        tr.save()
    retrigger_transient.delay(transient_name=transient_name)
    return JsonResponse({"message": f'Aperture {aperture_name} updated and transient workflow retriggered.'})
