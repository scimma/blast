import os
import json
from pandas import isna
from celery import shared_task
from dateutil import parser
from django.conf import settings
from django.core import serializers
from django.db.models import Q
from datetime import datetime, timedelta, timezone
from host.base_tasks import SystemTaskRunner
from host.base_tasks import task_soft_time_limit
from host.base_tasks import task_time_limit
from host.workflow import reprocess_transient
from host.workflow import transient_workflow
from host.host_utils import inspect_worker_tasks
from host.host_utils import wait_for_free_space
from host.host_utils import reset_workflow_if_not_processing
from app.celery import app
from celery.contrib.abortable import AbortableTask, AbortableAsyncResult
import gzip
from influxdb_client import InfluxDBClient, Point

from .models import Transient
from .models import UsageMetricsLog
from .object_store import ObjectStore
from .transient_name_server import get_daily_tns_staging_csv
from .transient_name_server import get_tns_credentials
from .transient_name_server import get_transients_from_tns
from .transient_name_server import tns_staging_blast_transient
from .transient_name_server import tns_staging_file_date_name
from .transient_name_server import update_blast_transient
from host.log import get_logger
logger = get_logger(__name__)


class TNSDataIngestion(SystemTaskRunner):
    def run_process(self, interval_minutes=200):
        logger.info("Querying TNS...")
        # # When testing periodic task management and behavior, use this short-circuit to avoid contacting TNS.
        # # START TESTING SHORT CIRCUIT
        # import random
        # sleep_time = random.choice([8, 12, 43, 43])
        # print(f'Sleeping {sleep_time} seconds...')
        # sleep(sleep_time)
        # print("TNS COMPLETED")
        # return
        # # END TESTING SHORT CIRCUIT
        now = datetime.now(timezone.utc)
        time_delta = timedelta(minutes=interval_minutes)
        tns_credentials = get_tns_credentials()
        transients_from_tns = get_transients_from_tns(
            now - time_delta, tns_credentials=tns_credentials
        )
        logger.info("TNS query complete.")
        count = 0
        logger.info(f'Processing transient imported from TNS: "{[tr.name for tr in transients_from_tns]}"')
        # Search for existing transients in a single database query to avoid unnecessary database load
        # when iterating over incoming transient data.
        existing_transients = Transient.objects.filter(name__in=[tr.name for tr in transients_from_tns])
        for transient_from_tns in transients_from_tns:
            # If the transient has not already been ingested, save the TNS
            # data and proceed to the next transient
            saved_transient = existing_transients.filter(name__exact=transient_from_tns.name)
            if not saved_transient:
                transient_from_tns.save()
                count += 1
                transient_workflow.delay(transient_from_tns.name)
                continue
            # If the transient was previously ingested, compare to the incoming TNS data.
            saved_transient = saved_transient[0]

            # Determine if the redshift value changed or was added.
            redshift_updated = False
            if transient_from_tns.redshift:
                redshift_updated = \
                    not saved_transient.redshift or \
                    saved_transient.redshift != transient_from_tns.redshift

            # Determine if the timestamps are different.
            saved_timestamp = saved_transient.public_timestamp.replace(tzinfo=None)
            tns_timestamp = parser.parse(transient_from_tns.public_timestamp)
            identical_timestamps = saved_timestamp - tns_timestamp == timedelta(0)
            # If the timestamps are identical and there was no redshift update, skip to the next TNS transient.
            if identical_timestamps and not redshift_updated:
                continue

            # Update the saved transient data with the latest TNS data
            saved_transient.tns_id = transient_from_tns.tns_id
            saved_transient.ra_deg = transient_from_tns.ra_deg
            saved_transient.dec_deg = transient_from_tns.dec_deg
            saved_transient.tns_prefix = transient_from_tns.tns_prefix
            saved_transient.public_timestamp = transient_from_tns.public_timestamp
            saved_transient.spectroscopic_class = transient_from_tns.spectroscopic_class
            saved_transient.redshift = transient_from_tns.redshift
            # Reinitialize the transient state so that its processing workflow will run again if necessary.
            saved_transient.tasks_initialized = "False"
            saved_transient.save()

            # If the redshift value was updated, reprocess the entire workflow.
            if redshift_updated:
                reprocess_transient(transient_name=saved_transient.name)

        if count:
            logger.info(f"Added {count} new transients from TNS.")

    @property
    def task_name(self):
        return "TNS data ingestion"

    @property
    def task_frequency_seconds(self):
        return 240

    @property
    def task_initially_enabled(self):
        return True


class IngestMissedTNSTransients(SystemTaskRunner):
    def run_process(self, days=1):
        """
        Gets missed transients from TNS and update them using the daily staging CSV
        Ref: https://www.wis-tns.org/content/tns-getting-started#Daily%20CSV%20staging/
        """
        yesterday = datetime.now(timezone.utc) - timedelta(days=days)
        date_string = tns_staging_file_date_name(yesterday)
        data = get_daily_tns_staging_csv(
            date_string,
            tns_credentials=get_tns_credentials(),
            save_dir=settings.TNS_STAGING_ROOT,
        )
        saved_transients = Transient.objects.filter(name__in=[transient["name"] for _, transient in data.iterrows()])
        for transient in data.itertuples(index=False):
            # Convert the dataframe record to a dictionary for compatibility with existing functions
            transient_dict = {
                key: (None if isna(value) else value)
                for key, value in transient._asdict().items()
            }
            logger.info(f'Transient from TNS daily staging table: {json.dumps(transient_dict)}')
            try:
                # if transient exists update it
                blast_transient = saved_transients.get(name__exact=transient.name)
                logger.info(f'Updating existing transient: "{transient.name}"')
                was_updated = update_blast_transient(blast_transient, transient_dict)
                # TODO: Determine what values have changed and reset individual workflow tasks to "not processed" so
                #       that the more efficient retriggering function can be used instead of reprocessing.
                if was_updated:
                    logger.info(f'Updates were made to transient "{transient.name}". Reprocessing.')
                    reprocess_transient(transient_name=blast_transient.name)
                else:
                    logger.info(f'No updates were made to transient "{transient.name}"')
            except Transient.DoesNotExist:
                # if transient does not exist add it
                logger.info(f'Adding new transient: "{transient.name}"')
                blast_transient = tns_staging_blast_transient(transient_dict)
                blast_transient.save()
                transient_workflow.delay(transient.name)
            except Exception as err:
                logger.error(rf'Error processing TNS transient "{transient.name}": {err}')

    @property
    def task_name(self):
        return "Ingest missed TNS transients"

    @property
    def task_frequency_seconds(self):
        return 86400

    @property
    def task_initially_enabled(self):
        return False


class GarbageCollector(SystemTaskRunner):
    def run_process(self):
        """
        Run garbage collector. This should be redundant with the scratch file pruning
        that occurs at the beginning of each transient workflow, and may no longer be
        necessary.
        """
        wait_for_free_space(force_prune=True)

    @property
    def task_name(self):
        return "Garbage collector"

    @property
    def task_frequency_seconds(self):
        return 3600

    @property
    def task_initially_enabled(self):
        return False


class RetriggerIncompleteWorkflows(SystemTaskRunner):
    def run_process(self):
        """
        Retrigger incomplete workflows.
        """
        all_worker_tasks = inspect_worker_tasks()
        # Iterate over incomplete transient workflows and retrigger stalled
        for incomplete_transient in Transient.objects.filter(Q(progress__lt=100) | Q(processing_status='processing')):
            logger.debug(f'''Analyzing incomplete transient workflow "{incomplete_transient.name}"...''')
            if reset_workflow_if_not_processing(incomplete_transient, all_worker_tasks):
                transient_workflow.delay(incomplete_transient.name)

    @property
    def task_name(self):
        return "Retrigger incomplete workflows"

    @property
    def task_frequency_seconds(self):
        return 1200

    @property
    def task_initially_enabled(self):
        return True


@shared_task(
    time_limit=task_time_limit,
    soft_time_limit=task_soft_time_limit,
)
def retrigger_incomplete_workflows():
    RetriggerIncompleteWorkflows().run_process()


@shared_task(
    time_limit=task_time_limit,
    soft_time_limit=task_soft_time_limit,
    bind=True,
    base=AbortableTask,
)
def tns_data_ingestion(self):
    def get_all_active_tasks():
        inspect = app.control.inspect()
        active_task_info = inspect.active(safe=True)
        all_active_tasks = []
        if active_task_info:
            for worker, worker_active_tasks in active_task_info.items():
                logger.debug(f'''{worker}: {worker_active_tasks}''')
                all_active_tasks.extend(worker_active_tasks)
        logger.debug(f'''active tasks: {len(all_active_tasks)}''')
        return all_active_tasks
    # Ensure that there are no concurrent executions of the TNS ingestion to avoid exceeding the TNS API rate limits.
    # Use the Celery app control system to list all active tns_data_ingestion tasks, and only contact TNS if there are
    # no running instances. Running or stalled instances that are older than the TNS_INGEST_TIMEOUT value should be
    # aborted and terminated so they do not permanently block the ingest; however, the methods available to terminate
    # these processes in Celery are unreliable, so additional monitoring may be necessary.
    task_name = 'host.system_tasks.tns_data_ingestion'
    task_id = self.request.id
    all_active_tasks = get_all_active_tasks()
    active_tasks = [task for task in all_active_tasks if task['name'] == task_name and task['id'] != task_id]
    time_threshold = datetime.now(timezone.utc) - timedelta(seconds=settings.TNS_INGEST_TIMEOUT)
    # Attempt to abort expired tasks
    for task in active_tasks:
        time_start = datetime.fromtimestamp(task['time_start'], tz=timezone.utc)
        if time_start < time_threshold:
            logger.debug(f'''Active task {task['id']} has expired: {time_start.strftime('%Y/%m/%d %H:%M:%S')}''')
            logger.info(f'''Aborting expired task {task['id']}...''')
            abortable_task = AbortableAsyncResult(task['id'])
            abortable_task.abort()
            logger.info(f'''Revoking expired task {task['id']}...''')
            app.control.terminate(task['id'], signal='SIGKILL')
    # If there is still an active task other than this current task, abort.
    if [task for task in get_all_active_tasks() if task['name'] == task_name and task['id'] != task_id]:
        # # When testing TNS query mutex locking mechanism, use the following line instead to allow some concurrency:
        # if len([task for task in get_all_active_tasks() if task['name'] == task_name and task['id'] != task_id]) > 2:
        logger.info(f'''There is already an active "{task_name}" task. Aborting.''')
        return
    # Run the TNS ingestion
    TNSDataIngestion().run_process()


@shared_task(
    time_limit=task_time_limit,
    soft_time_limit=task_soft_time_limit,
)
def ingest_missed_tns_transients():
    IngestMissedTNSTransients().run_process()


class UsageLogRoller(SystemTaskRunner):
    def export_to_files(self, num_logs, logs):
        s3 = ObjectStore()
        remaining_logs = logs
        while len(remaining_logs) >= num_logs:
            # Slice off the number of logs for the next archive file
            archive_logs = remaining_logs[:num_logs]
            logger.debug([str(log) for log in archive_logs])
            # Rely on the microsecond precision of the timestamp to ensure unique filename
            timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d%H%M%S.%f")
            file_name = f"usage_logs.{timestamp}.json.gz"
            file_path = os.path.join("/tmp", file_name)
            max_retries = 3
            while max_retries > 0:
                max_retries -= 1
                try:
                    # Export to a compressed JSON file and upload to the object store
                    logs_json = serializers.serialize("json", archive_logs)
                    with gzip.open(file_path, "wb") as archive_file:
                        archive_file.write(logs_json.encode())
                    object_key = os.path.join(settings.S3_LOGS_PATH, file_name)
                    s3.put_object(path=object_key, file_path=file_path)
                    assert s3.object_exists(object_key)
                except Exception as err:
                    logger.error(err)
                    # If the archive process has errored max_retries times, break the archive file generation loop
                    if max_retries < 0:
                        logger.error(f'''Failed to archive logs {max_retries} times. Aborting log roller.''')
                        remaining_logs = []
                else:
                    # Only delete the log entries and continue processing the next set if the archive file was uploaded.
                    # Otherwise, retry the archiving process up to `max_retries` times.
                    for log in archive_logs:
                        logger.debug(f'''({type(log)}) {str(log)}''')
                        log.delete()
                    remaining_logs = remaining_logs[num_logs:]
                    # Break retry loop
                    max_retries = 0
                finally:
                    try:
                        os.remove(file_path)
                    except FileNotFoundError:
                        logger.warning(f'''Unable to delete temporary log archive file: "{file_path}" not found.''')

    def export_to_influxdb(self, logs):
        points = []
        for log_entry in logs:
            logger.debug(log_entry)
            if not log_entry.request_time or not log_entry.request_url:
                print("Skipping invalid item:", log_entry)
                continue

            point = Point('requests')
            point.field('request_url', log_entry.request_url)
            point.field('request_method', log_entry.request_method)
            point.field('submitted_data', log_entry.submitted_data)
            point.field('request_user', log_entry.request_user)
            point.field('request_ip', log_entry.request_ip)
            point.field('request_user_agent', log_entry.request_user_agent)
            point.time(log_entry.request_time)
            logger.debug(point)
            points.append(point)

        token = os.getenv('INFLUXDB_INIT_ADMIN_TOKEN', '')
        org = os.getenv('INFLUXDB_INIT_ORG', '')
        bucket = os.getenv('INFLUXDB_INIT_BUCKET', '')
        url = os.getenv('INFLUXDB_URL', 'http://influxdb:8086')

        client = InfluxDBClient(url=url, token=token, org=org)
        write_api = client.write_api()
        write_api.write(bucket=bucket, record=points)
        write_api.close()

    def run_process(self):
        """
        Roll the usage logs by generating archive files and uploading them to the object store.
        Prune the archived usage logs from the database.
        """
        logs = UsageMetricsLog.objects.all().order_by('request_time')
        num_logs = settings.USAGE_METRICS_LOGS_PER_ARCHIVE
        if len(logs) < num_logs:
            logger.info(f'''Not enough log entries to archive: {len(logs)} < {num_logs}''')
            return
        # Export to files in object store
        self.export_to_files(num_logs, logs)
        if settings.USAGE_METRICS_LOGROLLER_INFLUXDB_ENABLED:
            # Export to InfluxDB
            self.export_to_influxdb(logs)

    @property
    def task_name(self):
        return "Usage log roller"

    @property
    def task_frequency_seconds(self):
        return settings.USAGE_METRICS_LOGROLLER_FREQUENCY

    @property
    def task_initially_enabled(self):
        return settings.USAGE_METRICS_LOGROLLER_ENABLED


@shared_task(
    time_limit=task_time_limit,
    soft_time_limit=task_soft_time_limit,
)
def usage_log_roller():
    UsageLogRoller().run_process()


@shared_task(
    time_limit=task_time_limit,
    soft_time_limit=task_soft_time_limit,
)
def garbage_collector():
    GarbageCollector().run_process()
