from celery import chain
from celery import group
from celery import shared_task
from host.transient_tasks import crop_transient_images
from host.transient_tasks import generate_thumbnail
from host.transient_tasks import generate_thumbnail_final
from host.transient_tasks import global_aperture_construction
from host.transient_tasks import global_aperture_photometry
from host.transient_tasks import global_host_sed_fitting
from host.transient_tasks import host_information
from host.transient_tasks import host_match
from host.transient_tasks import host_spectrum_download
from host.transient_tasks import image_download
from host.transient_tasks import local_aperture_photometry
from host.transient_tasks import local_host_sed_fitting
from host.transient_tasks import mwebv_host
from host.transient_tasks import mwebv_transient
from host.transient_tasks import final_progress
from host.transient_tasks import dataset_version_control
from host.base_tasks import task_soft_time_limit
from host.base_tasks import task_time_limit
from host.transient_tasks import validate_global_photometry
from host.transient_tasks import validate_local_photometry
from host.transient_tasks import generate_thumbnail_sed_local
from host.transient_tasks import generate_thumbnail_sed_global
from host.transient_tasks import generate_thumbnail_host_spec
from django.urls import reverse_lazy
from django.http import HttpResponseRedirect

from .base_tasks import initialize_all_tasks_status
from .models import Transient
from .transient_name_server import get_transients_from_tns_by_name
from django.contrib.auth.decorators import login_required, permission_required
from host.decorators import log_usage_metric
from .host_utils import wait_for_free_space

from host.log import get_logger
logger = get_logger(__name__)


@login_required
@permission_required("host.reprocess_transient", raise_exception=True)
@log_usage_metric()
def reprocess_transient_view(request=None, transient_name=''):
    return reprocess_transient(request, transient_name)


@shared_task(
    name="Workflow init",
    time_limit=task_time_limit,
    soft_time_limit=task_soft_time_limit,
)
def workflow_init(transient_name=None):
    wait_for_free_space()


def reprocess_transient(request=None, transient_name=''):
    assert transient_name
    try:
        transient = Transient.objects.get(name__exact=transient_name)
        # Setting tasks_initialized to false will cause the
        # transient tasks to be reset/created when the workflow starts.
        transient.tasks_initialized = "False"
        transient.save()
        result = transient_workflow.delay(transient_name)
    except Transient.DoesNotExist:
        result = None
    if request:
        return HttpResponseRedirect(reverse_lazy("results", kwargs={"transient_name": transient_name}))
    else:
        return result


@shared_task(
    name="Transient Workflow",
    time_limit=task_time_limit,
    soft_time_limit=task_soft_time_limit,
)
def transient_workflow(name=None):
    """Primary definition and launcher of transient workflows."""
    assert name
    try:
        Transient.objects.get(name__exact=name)
        logger.debug(f'Starting workflow for existing transient "{name}"')
    except Transient.DoesNotExist:
        logger.info(f'''Workflow triggered for transient that does not exist: {name}''')
        logger.info(f'''Downloading transient info from TNS for "{name}"''')
        blast_transients = get_transients_from_tns_by_name([name])
        for transient in blast_transients:
            transient.save()
            logger.debug(f'New transient downloaded from TNS: "{name}"')
    # Initialize the tasks if necessary
    for transient in Transient.objects.filter(tasks_initialized__exact="False", name__exact=name):
        logger.debug(f'Initializing all transient tasks for "{name}"')
        initialize_all_tasks_status(transient)
        transient.tasks_initialized = "True"
        transient.save()
    # Execute the workflow
    workflow = chain(
        # workflow_init.si(transient_name),
        image_download.si(name),
        group(
            generate_thumbnail.si(name),
            chain(
                mwebv_transient.si(name),
                host_match.si(name),
                host_information.si(name),
                group(
                    mwebv_host.si(name),
                    chain(
                        global_aperture_construction.si(name),
                        global_aperture_photometry.si(name),
                        validate_global_photometry.si(name),
                        host_spectrum_download.si(name),
                        generate_thumbnail_host_spec.si(name),
                    ),
                    chain(
                        global_aperture_construction.si(name),
                        global_aperture_photometry.si(name),
                        validate_global_photometry.si(name),
                    ),
                    chain(
                        local_aperture_photometry.si(name),
                        validate_local_photometry.si(name),
                    ),
                ),
                crop_transient_images.si(name),
            ),
        ),
        group(
            generate_thumbnail_final.si(name),
            chain(
                global_host_sed_fitting.si(name),
                generate_thumbnail_sed_global.si(name),
            ),
            chain(
                local_host_sed_fitting.si(name),
                generate_thumbnail_sed_local.si(name),
            ),
        ),
        dataset_version_control.si(name),
        final_progress.si(name),
    )
    workflow.delay()

    return name

def async_transient_update_workflow(name):

    # run only update_host and update_aperture tasks (?)
    # use order given by transient_workflow above

    workflow = chain(
        mwebv_transient.si(name),
        host_match.si(name),
        image_download.si(name),
        host_information.si(name), 
        # mwebv_host.si(name), # keep

        group(
            mwebv_host.si(name),
            # chain(
            #     global_aperture_construction.si(name),
            #     global_aperture_photometry.si(name),
            #     validate_global_photometry.si(name),
            #     host_spectrum_download.si(name),
            #     generate_thumbnail_host_spec.si(name),
            # ),
            chain(
                global_aperture_construction.si(name),
                global_aperture_photometry.si(name),
                validate_global_photometry.si(name),
            ),
            chain(
                local_aperture_photometry.si(name),
                validate_local_photometry.si(name),
            ),
        ),
        # group(
        #     generate_thumbnail_final.si(name),
        #     chain(
        #         global_host_sed_fitting.si(name),
        #         generate_thumbnail_sed_global.si(name),
        #     ),
        #     chain(
        #         local_host_sed_fitting.si(name),
        #         generate_thumbnail_sed_local.si(name),
        #     ),
        # ),
        dataset_version_control.si(name),
        final_progress.si(name),
    )
    workflow.delay()

    return name