"""
This module contains functions designed to be invoked as arguments to the `dev`
custom Django management command. See the `dev.py` module docstring for usage instructions.
"""

import json
from time import sleep
from django.db import close_old_connections
from celery import chain
from host.models import Status
from host.models import DatasetRevision
from host.models import TaskRegister
from host.models import Transient
from host.object_store import ObjectStore
from host.transient_tasks import generate_thumbnail_sed_global
from host.transient_tasks import generate_thumbnail_sed_local
from host.transient_tasks import dataset_version_control
from host.transient_tasks import host_spectrum_download
from host.transient_tasks import generate_thumbnail_host_spec
from host.transient_tasks import final_progress
from sparcl.client import SparclClient
from sparcl.exceptions import TooManyRequests
from django_celery_beat.models import PeriodicTask, IntervalSchedule


def log_json(msg, level='info', data=None):
    print(json.dumps({'level': level, 'message': msg, 'data': data}, indent=2))


def render_homepage():
    from host.views import update_home_page_statistics
    # Render the initial version of the static home page
    update_home_page_statistics()


def show_usage_log_buffer():
    from host.models import UsageMetricsLog
    logs = UsageMetricsLog.objects.all().order_by('request_time')
    print(logs)


def list_periodic_tasks():
    for task in PeriodicTask.objects.all():
        print(f'Periodic task: {task} [{'enabled' if task.enabled else 'disabled'}]')


def update_periodic_task(task_name='', interval=None, enabled=None):
    """Toggle periodic task activation and/or update timing interval."""
    task = PeriodicTask.objects.filter(name__exact=task_name).last()
    if not task:
        return
    print(f'Periodic task: {task} [{'enabled' if task.enabled else 'disabled'}]')
    if interval is not None:
        interval, created = IntervalSchedule.objects.get_or_create(period=IntervalSchedule.SECONDS, every=interval)
        task.interval = interval
    if enabled is not None:
        task.enabled = enabled
    if (interval is not None) or (enabled is not None):
        task.save()
        print(f'Updated: {task} [{'enabled' if task.enabled else 'disabled'}]')
    else:
        print('No changes made.')


def delete_transient_list(transients_to_delete=[]):
    """
    python manage.py dev delete_transient_list --input_args \
        '{"transients_to_delete": ["tran_1", "tran_2", ...]}'
    """
    from host.host_utils import delete_transient

    print(f'''Deletion requested for {len(transients_to_delete)} transients.''')

    transients_deleted = []
    for transient_name in transients_to_delete:
        print(f'''Deleting transient "{transient_name}"...''')
        err_msg = delete_transient(transient_name)
        if err_msg:
            print(err_msg)
        else:
            transients_deleted.append(transient_name)
    for transient_name in [transient_name for transient_name in transients_to_delete
                           if transient_name not in transients_deleted]:
        print(f'''Unknown transient: "{transient_name}"...''')

    print(f'''Deleted {len(transients_deleted)} transients.''')


def celery_task_queue_query():
    from app.celery import app
    import yaml
    import sys

    report = {
        'tasks': {}
    }

    inspect = app.control.inspect()
    all_tasks = []
    for inspect_func, task_type in [
            (inspect.active, 'active'),
            (inspect.scheduled, 'scheduled'),
            (inspect.reserved, 'reserved')]:
        try:
            items = inspect_func(safe=True).items()
            tasks = [task for worker, worker_tasks in items for task in worker_tasks]
            all_tasks.extend([{'name': task['name'],
                               'type': task_type,
                               'args': task['args'],
                               } for task in tasks])
        except Exception:
            continue
    report['tasks'] = all_tasks
    print(f'''{yaml.dump(report)}''')
    sys.exit(0)


def transient_stats():
    def download():
        from host.models import Transient
        import json
        from datetime import datetime, timezone
        transients = Transient.objects.all()
        all_trans_data = []
        for transient in transients:
            try:
                public_timestamp = None
                if isinstance(transient.public_timestamp, datetime):
                    public_timestamp = transient.public_timestamp.isoformat()
                trans_data = {
                    'name': transient.name,
                    'public_timestamp': public_timestamp,
                    'processing_status': transient.processing_status,
                    'software_version': transient.software_version,
                    'tns_id': transient.tns_id,
                    'tns_prefix': transient.tns_prefix,
                    'host': {'name': transient.host.name} if transient.host else None,
                    'redshift': transient.redshift,
                    'spectroscopic_class': transient.spectroscopic_class,
                    'photometric_class': transient.photometric_class,
                    # 'milkyway_dust_reddening': transient.milkyway_dust_reddening,
                }
            except Exception as err:
                print(f'''Error parsing transient: {err}''')
            # print(json.dumps(trans_data, indent=2))
            all_trans_data.append(trans_data)

        report = {
            'date_collected': datetime.now(tz=timezone.utc).isoformat(),
            'transients': all_trans_data,
        }

        with open('/tmp/transients.json', 'w') as trans_file:
            json.dump(report, trans_file, indent=2)

    def order_by_time():
        import json
        from datetime import datetime, timezone
        with open('/var/tmp/transients.json', 'r') as trans_file:
            report = json.load(trans_file)
        # report = {}
        # report['number_of_transients'] = len(report)
        transients = []
        for transient in report['transients']:
            if not transient['public_timestamp']:
                transient['public_timestamp'] = datetime.fromtimestamp(0, tz=timezone.utc)
            else:
                transient['public_timestamp'] = datetime.fromisoformat(transient['public_timestamp'])
            # print(transient['public_timestamp'])
            assert isinstance(transient['public_timestamp'], datetime)
            transient['public_timestamp'] = datetime.isoformat(transient['public_timestamp'])
            transients.append(transient)
        # Sort by public timestamp
        transients = sorted(transients, key=lambda tr: tr['public_timestamp'])
        report['transients'] = transients
        with open('/var/tmp/transients.sorted.json', 'w') as trans_file:
            json.dump(report, trans_file, indent=2)

    def bin_by_week():
        import json
        from datetime import datetime, timedelta
        # Load time-ordered file
        with open('/var/tmp/transients.sorted.json', 'r') as trans_file:
            report = json.load(trans_file)
        trans_binned_by_week = {}
        start_time = None
        weekly_transients = []
        for transient in report['transients']:
            transient['public_timestamp'] = datetime.fromisoformat(transient['public_timestamp'])
            assert isinstance(transient['public_timestamp'], datetime)
            if transient['public_timestamp'] < datetime.fromisoformat('2024-01-01T00:00:00.000000+00:00'):
                continue
            if not start_time:
                start_time = transient['public_timestamp']
                transient['public_timestamp'] = datetime.isoformat(transient['public_timestamp'])
                weekly_transients = [transient]
                continue
            if start_time + timedelta(days=7) >= transient['public_timestamp']:
                # Convert back to time string
                transient['public_timestamp'] = datetime.isoformat(transient['public_timestamp'])
                weekly_transients.append(transient)
            else:
                trans_binned_by_week[start_time.isoformat()] = weekly_transients
                start_time = None
        # transients = []
        # for transient in report['transients']:
        #     transients.append(transient)

        report = trans_binned_by_week
        with open('/var/tmp/transients.weekly.json', 'w') as trans_file:
            json.dump(report, trans_file, indent=2)

    def analyze():
        import json
        import yaml
        from datetime import datetime
        # Load time-ordered file
        with open('/var/tmp/transients.weekly.json', 'r') as trans_file:
            trans_binned_by_week = json.load(trans_file)
        report = {}
        report['num_weeks'] = len(trans_binned_by_week)
        rows = []
        for week, transients in trans_binned_by_week.items():
            rows.append(f'''{datetime.fromisoformat(week).strftime('%Y/%m/%d')},{len(transients)}\n''')
        from statistics import mean
        report['avg_transients_per_week'] = round(
            mean([len(transients) for week, transients in trans_binned_by_week.items()]))
        print(yaml.dump(report))

        with open('/var/tmp/transients.weekly.csv', 'w') as trans_file:
            trans_file.writelines(rows)

    def plot():
        import csv
        import matplotlib.pyplot as plt
        weeks = []
        xvals = []
        num_transients = []
        idx = 1
        with open('/var/tmp/transients.weekly.csv', 'r') as trans_file:
            reader = csv.reader(trans_file)
            for row in reader:
                xvals.append(int(idx))
                weeks.append(row[0])
                num_transients.append(int(row[1]))
                idx += 1
        # plt.style.use('_mpl-gallery')
        fig, ax = plt.subplots(1, 1)
        ax.plot(xvals[:], num_transients[:], 'd', label='num_transients', linestyle='-', linewidth=2)
        ax.set_xticks(xvals[:], labels=weeks[:], rotation=70, ha="right", rotation_mode="anchor")
        ax.set_xlabel('Week')
        ax.set_ylabel('Number of transients')
        # plt.figure(figsize=(6.4, 4.8), dpi=50)
        # print(plt.figure().get_figheight())
        # print(plt.figure().get_figwidth())
        # plt.savefig('/var/tmp/transients_by_week.png')
        plt.rc('font', size=10)
        plt.show()

    # download()
    order_by_time()
    bin_by_week()
    analyze()
    plot()


def trigger_usage_log_roller():
    from host.models import UsageMetricsLog
    from host.system_tasks import usage_log_roller
    import sys

    for log in UsageMetricsLog.objects.all():
        print(
            f'''{log.request_time}, {log.request_method}, {log.request_url}, {log.request_user}, {log.request_ip},
            {log.submitted_data} ''')
    sys.exit()
    usage_log_roller.delay()


def api_test():

    from urllib.request import urlopen
    import json
    import yaml
    import sys

    def download_data(filepath):
        transient_name = sys.argv[1]
        # Download basic transient data
        url = f'https://blast.scimma.org/api/transient/?name={transient_name}&format=json'
        # Download all transient data
        url = f'https://blast.scimma.org/api/dataset/{transient_name}'
        # Download all transients
        url = 'https://blast.scimma.org/api/transient'
        # print(url)
        response = urlopen(url)
        data = json.loads(response.read())
        with open(filepath, 'w') as fp:
            yaml.dump(data, fp)

    def analyze_data(filepath):
        with open(filepath, 'r') as fp:
            transients = yaml.safe_load(fp)
        print(f'''Number of transients (total): {len(transients)}''')
        print(f'''Number of transients (100%): {len([tr for tr in transients if tr['progress'] == 100])}''')
        print(f'''Number of transients (0%): {len([tr for tr in transients if tr['progress'] == 0])}''')
        print(f'''Number of transients (1-99%): {len([tr for tr in transients if tr['progress'] not in [0, 100]])}''')

    if __name__ == "__main__":
        download_data('temp.yaml')
        # analyze_data('/home/andrew/tmp/blast_data.202412161050.yaml')


def export_logs_to_influxdb():
    import json
    import os
    import gzip
    from influxdb_client import InfluxDBClient, Point
    from host.object_store import ObjectStore
    import tempfile
    # import sys
    from datetime import datetime

    DATA_INIT_S3_CONF = {
        'endpoint-url': 'https://rice1.osn.mghpcc.org',
        'region-name': 'osn',
        'aws_access_key_id': '',
        'aws_secret_access_key': '',
        'bucket': 'blast-astro-data',
    }

    s3 = ObjectStore(conf=DATA_INIT_S3_CONF)

    def download_data(object_key):
        with tempfile.NamedTemporaryFile(delete=False) as fp:
            temp_file_path = fp.name
            fp.close()
            s3.download_object(
                path=object_key,
                file_path=temp_file_path)
            with gzip.open(temp_file_path) as archive_file:
                data = json.loads(archive_file.read())
        return data

    def construct_points(data):
        points = []
        for item in data:
            fields = item.get("fields")
            request_url = fields.get('request_url')
            request_method = fields.get('request_method')
            request_time = fields.get('request_time')
            submitted_data = fields.get('submitted_data')
            request_user = fields.get('request_user')
            request_ip = fields.get('request_ip')
            if not request_time or not request_url:
                print("Skipping invalid item:", item)
                continue

            point = Point('requests')
            point.field('request_url', request_url)
            point.field('request_method', request_method)
            point.field('submitted_data', submitted_data)
            point.field('request_user', request_user)
            point.field('request_ip', request_ip)
            point.time(request_time)
            points.append(point)
        return points

    def main():
        min_time = datetime.fromisoformat('2026-04-20T15:00:00')
        max_time = datetime.fromisoformat('2026-04-20T20:00:00')
        print(f'Analyzing logs starting from {min_time} ...')

        log_root = "/apps/blast/logs"
        objs = s3.client.list_objects(
            bucket_name=s3.bucket,
            prefix=log_root.strip('/'),
            recursive=True,
        )
        logs = []
        for object_key in [obj.object_name for obj in objs]:
            # print(object_key)
            log_date_str = object_key.split('.')[1]
            log_date_iso = (f'''{log_date_str[0:4]}-{log_date_str[4:6]}-{log_date_str[6:8]}T'''
                            f'''{log_date_str[8:10]}:{log_date_str[10:12]}:{log_date_str[12:14]}''')
            # print(log_date_iso)
            log_time = datetime.fromisoformat(log_date_iso)
            if log_time > min_time and log_time < max_time:
                print(f'''Downloading logs for {log_time}...''')
                data = download_data(object_key)
                logs.extend(data)
        # with open('/tmp/logs.json', 'w') as fp:
        #     json.dump(logs, fp, indent=2)

        points = construct_points(logs)

        token = os.getenv('INFLUXDB_INIT_ADMIN_TOKEN', '')
        org = os.getenv('INFLUXDB_INIT_ORG', 'blast')
        bucket = os.getenv('INFLUXDB_INIT_BUCKET', 'logs')
        url = os.getenv('INFLUXDB_URL', 'http://influxdb.blast.svc.cluster.local')

        client = InfluxDBClient(url=url, token=token, org=org)
        write_api = client.write_api()
        write_api.write(bucket=bucket, record=points)
        write_api.close()

    main()


def generate_all_sed_thumbnails(dry_run=True, prefix='', batch_size=0, force=False):
    s3 = ObjectStore()
    dry_run_msg = '[dry-run] ' if dry_run else ''
    thumbnail_tasks = [
        ('Generate thumbnail SED local', generate_thumbnail_sed_local),
        ('Generate thumbnail SED global', generate_thumbnail_sed_global),
    ]
    transients = []
    print(f'''{dry_run_msg}DEBUG: Querying Transient objects...''')
    transients = Transient.objects.filter(name__startswith=prefix)
    if batch_size:
        transients = transients[:batch_size]
    print(f'''{dry_run_msg}DEBUG: Querying TaskRegister objects...''')
    trs = TaskRegister.objects.all()
    print(f'''{dry_run_msg}DEBUG: Iterating TaskRegister objects...''')
    print(f'''{dry_run_msg}DEBUG: {len(transients)} transients found.''')
    for transient in transients:
        trans_name = transient.name
        print(f'''{dry_run_msg}DEBUG: Analyzing {trans_name}...''')
        for task_name, task_func in thumbnail_tasks:
            try:
                thumb_tr = trs.get(transient__name=trans_name, task__name=task_name)
            except TaskRegister.DoesNotExist:
                print(f'''{dry_run_msg}WARNING: "{trans_name}" missing task "{task_name}"''')
                continue
            print(f'''{dry_run_msg}DEBUG: "{trans_name}" status "{task_name}" : {thumb_tr.status.message}''')
            run_task = False
            if thumb_tr.status.message != 'processed':
                run_task = True
                print(f'''{dry_run_msg}DEBUG: "{trans_name}" status is "{thumb_tr.status.message}".''')
            else:
                # exists = s3.object_exists(thumbnail_object_key)
                trans_obj_keys = s3.list_directory(f'apps/blast/astro-data/data/sed_output/{trans_name}/')
                # print(trans_obj_keys)
                # If there are any JPEGs in the transient directory, assume one is the thumbnail
                for scope in ['local', 'global']:
                    jpg_obj_keys = [key for key in trans_obj_keys if key.lower().endswith(f'_{scope}.jpg')]
                    exists = True if jpg_obj_keys else False
                    print(f'''{dry_run_msg}DEBUG: "{trans_name}" JPEG files ({scope}): {jpg_obj_keys}''')
                    # Run the task if the thumbnail is missing or if the force option is set to true
                    run_task = force or not exists
                    if run_task:
                        print(f'''{dry_run_msg} DEBUG: "{trans_name}
                                " marked "processed" but {scope} JPG is missing. Resetting task status...''')
                        if not dry_run:
                            thumb_tr.status = Status.objects.get(message='not processed')
                            thumb_tr.save()
            if run_task:
                print(f'''{dry_run_msg}WARNING: "{trans_name}" needs to run "{task_name}".''')
                if dry_run:
                    continue
                task_func.delay(trans_name)
            else:
                print(f'''{dry_run_msg}DEBUG: "{trans_name}" thumbnail already generated.''')


def test_sparcl_rate_limit(transient_name='2026dix'):
    '''Test SPARCL query rate limit logic in host.host_spectrum.fetch_host_spectrum().'''
    transient = Transient.objects.get(name=transient_name)
    position = transient.host.sky_coord
    ra = position.ra.deg
    dec = position.dec.deg
    radius_deg = 3.0 / 3600.0
    ra_min, ra_max = ra - radius_deg, ra + radius_deg
    dec_min, dec_max = dec - radius_deg, dec + radius_deg

    # Query SPARCL for DESI or SDSS or BOSS spectrum
    client = SparclClient(announcement=False, read_timeout=5500, connect_timeout=5600)
    outfields = ['sparcl_id', 'specid', 'data_release', 'survey', 'ra', 'dec']
    constraints = {
        'ra': [ra_min, ra_max],
        'dec': [dec_min, dec_max],
        'data_release': ['DESI-DR1', 'SDSS-DR17', 'BOSS-DR17'],
    }
    max_requests = 100
    request_idx = 0
    while max_requests - request_idx > 0:
        request_idx += 1
        try:
            print(f'''[{request_idx}/{request_idx}] Querying SPARCL...''')
            found = client.find(outfields=outfields, constraints=constraints, fmt='pandas')
            records = found.to_dict('records')
            print(records)
        except TooManyRequests:
            print('Too many requests. Waiting')
            print(found)
            wait_time_sec = 2
            sleep(wait_time_sec)
        except Exception as err:
            print(err)
            break


def generate_initial_dataset_revisions():
    all_transients = Transient.objects.all()
    num_trans = len(all_transients)
    all_drs = DatasetRevision.objects.all()
    for idx, transient in enumerate(all_transients):
        print(f'''[{idx + 1}/{num_trans}] Analyzing transient "{transient.name}"...''')
        if not all_drs.filter(transient=transient):
            print(f'''    "{transient.name}" does not have a dataset revision. Triggering initial DR...''')
            dataset_version_control.delay(transient.name)
        else:
            print(f'''    "{transient.name}" has at least one dataset revision.''')


def trigger_host_spectra_downloads():
    """This finds all transients whose "Host information" task is processed and "Host spectrum download" task is
    unprocessed, meaning that the "Host spectrum download" task prerequisites should be satisfied. These download tasks
    are then launched in async Celery Canvas sub-workflows that include download, thumbnail generation, dataset
    revision, and final progress recalculation."""

    def query_unprocessed_host_spectrum_downloads():
        """Returns all "Host spectrum download" TaskRegister objects  that are unprocessed and whose
        associated transient's "Host information" task is processed."""
        trs = TaskRegister.objects.filter(task__name="Host spectrum download", status__message='not processed')
        host_info_trs = [tr for tr in trs
                         if TaskRegister.objects.filter(task__name='Host information', status__message='processed',
                                                        transient=tr.transient).exists()]
        log_json(f'''{len(host_info_trs)} transients with unprocessed host spectrum download tasks.''', 'info',
                 [tr.transient.name for tr in host_info_trs])
        return host_info_trs

    def ad_hoc_host_spectrum_download_workflow(transient_name):
        workflow = chain(
            host_spectrum_download.si(transient_name),
            generate_thumbnail_host_spec.si(transient_name),
            dataset_version_control.si(transient_name),
            final_progress.si(transient_name),
        )
        workflow.delay()

    # There are many unexplained failures related to the Django database connections, so this loop will retry in
    # the event of any failure until the list of transients to process goes to zero.
    try_again = False
    attempt_idx = 0
    while try_again or attempt_idx == 0:
        try_again = False
        attempt_idx += 1
        log_json(f'[Attempt {attempt_idx}] Collecting "Host spectrum download" task registers', level='info')
        try:
            host_info_trs = query_unprocessed_host_spectrum_downloads()
        except Exception as err:
            log_json('''Error querying TaskRegister objects''', 'error', str(err))
            try_again = True
            sleep(10)
            continue
        num_trs = len(host_info_trs)
        for tr_idx, tr in enumerate(host_info_trs):
            # There are eventually failures due to database connections "already being closed". Using
            # close_old_connections() is an attempt to avoid failures due to connection timeouts.
            close_old_connections()
            try:
                log_json(f'[{tr_idx + 1}/{num_trs}] Launching host spectrum download task for "{tr.transient.name}"')
                ad_hoc_host_spectrum_download_workflow(tr.transient.name)
            except Exception as err:
                log_json(f'Error launching host spectrum download task for "{tr.transient.name}"', 'error', str(err))
                try_again = True
                break
