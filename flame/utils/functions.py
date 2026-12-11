import random
import requests
import tarfile
import zipfile
import shutil
import os

def generate_random_list(shape):
    if len(shape) == 0:
        return []
    else:
        inner_shape = shape[1:]
        if len(inner_shape) == 0:
            return [random.uniform(-1, 1) for _ in range(shape[0])]
        else:
            return [generate_random_list(inner_shape) for _ in range(shape[0])]

def download_from_url(url, save_path, chunk_size=128):
    response = requests.get(url, stream=True)
    total = response.headers.get('content-length')
    with open(save_path, 'wb') as f:
        if total is None:
            f.write(response.content)
        else:
            downloaded = 0
            total = int(total)
            for data in response.iter_content(chunk_size=max(int(total / 1000), 1024 * 1024)):
                downloaded += len(data)
                f.write(data)
                progress_bar(downloaded, total, "Downloading...")

def extract_to_dir(filename, dirpath='.'):
    name, ext = os.path.splitext(filename)
    print(dirpath)
    print("Extracting...", end="")
    if tarfile.is_tarfile(filename):
        tarfile.open(filename, 'r').extractall(dirpath)
    elif zipfile.is_zipfile(filename):
        zipfile.ZipFile(filename, 'r').extractall(dirpath)
    elif ext == '.gz':
        if not os.path.exists(dirpath):
            os.mkdir(dirpath)
        shutil.move(filename, os.path.join(dirpath, os.path.basename(filename)))
        print(f" | NOTE: gzip files are not extracted, and moved to {dirpath}", end="")
    print(" | Done !")
    return os.path.abspath(dirpath)

def progress_bar(current_index, max_index, prefix=None, suffix=None, start_time=None):
    prefix = "" if prefix is None else str(prefix) + " "

    percentage = current_index * 100 // max_index
    loading = "[" + "=" * (percentage // 2) + " " * (50 - percentage // 2) + "]"
    progress_display = "\r{0}{1:3d}% | {2}".format(prefix, percentage, loading)

    progress_display += "" if suffix is None else " | " + str(suffix)

    if start_time is not None:
        time_min, time_sec = get_time(start_time, time.time())
        time_display = " | Time: {0}m {1}s".format(time_min, time_sec)
        progress_display += time_display

    print(progress_display, end="{}".format("" if current_index < max_index else " | Done !\n"))

def get_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))

    return elapsed_mins, elapsed_secs
