# Run the entire protocol. Keep the kernel connected for downloads.
import subprocess, sys, os, json
from pathlib import Path
from google.colab import files
def execute_v3():
    process = subprocess.Popen([sys.executable, '-Bu', 'final.py'], cwd=WORK3,
        env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg'),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    with (WORK3 / 'run.log').open('a', encoding='utf8') as log:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line.rstrip(), flush=True)
            if line.startswith('{') and '"phase": "seed_backup"' in line:
                try:
                    files.download(str(WORK3/json.loads(line)['file']))
                except Exception as err:
                    print('Seed archive retained in runtime', str(err))
    if process.wait():
        raise RuntimeError('Inspect run.log. Re-run this cell in the same runtime to resume.')
    files.download(str(WORK3/'HD_V3_results.zip'))
execute_v3()
