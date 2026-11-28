"""Exercise actual old/new atomic_json functions with concurrent processes."""
from pathlib import Path
import ast
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time


def function_text(path):
    source = path.read_text()
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'atomic_json')
    return ast.get_source_segment(source, node)


def writer(code, target, barrier, outcomes, worker):
    namespace = {'Path': Path, 'json': json, 'os': os}
    exec(code, namespace)
    write = namespace['atomic_json']
    errors = []
    barrier.wait()
    for iteration in range(64):
        payload = f'{worker}:{iteration}:' + 'payload' * 2048
        value = {'worker': worker, 'iteration': iteration, 'payload': payload,
                 'sha256': hashlib.sha256(payload.encode()).hexdigest()}
        try:
            write(Path(target), value)
        except Exception as error:
            errors.append(type(error).__name__ + ': ' + str(error))
    outcomes.put(errors)


def exercise(code, target):
    ctx = mp.get_context('fork')
    barrier = ctx.Barrier(4)
    outcomes = ctx.Queue()
    processes = [ctx.Process(target=writer, args=(code, str(target), barrier, outcomes, worker))
                 for worker in range(4)]
    for process in processes:
        process.start()
    reader_errors = []
    read_count = 0
    while any(process.is_alive() for process in processes):
        if target.exists():
            try:
                value = json.loads(target.read_text())
                assert hashlib.sha256(value['payload'].encode()).hexdigest() == value['sha256']
                read_count += 1
            except Exception as error:
                reader_errors.append(type(error).__name__ + ': ' + str(error))
        time.sleep(0.001)
    errors = []
    for process in processes:
        process.join()
        assert process.exitcode == 0
        errors.extend(outcomes.get(timeout=5))
    value = json.loads(target.read_text())
    assert hashlib.sha256(value['payload'].encode()).hexdigest() == value['sha256']
    return {'writers': len(processes), 'attempted_writes': len(processes)*64,
            'writer_errors': len(errors), 'writer_error_examples': errors[:3],
            'reader_errors': len(reader_errors), 'reader_error_examples': reader_errors[:3],
            'valid_concurrent_reads': read_count, 'final_payload_valid': True}


root = Path(sys.argv[1])
with tempfile.TemporaryDirectory(prefix='atomic-json-check-', dir=root) as directory:
    temporary = Path(directory)
    old = exercise(function_text(root/'run.before_atomic_fix.py'), temporary/'old.json')
    new = exercise(function_text(root/'run.py'), temporary/'new.json')
assert new['writer_errors'] == new['reader_errors'] == 0
assert old['writer_errors'] or old['reader_errors'], 'Concurrent fault did not reproduce; investigate before accepting this check.'
print(json.dumps({'old': old, 'new': new,
                  'repair_verified': True,
                  'scope': 'Actual old/new function bodies, concurrent writes and independent JSON/payload-integrity reads. No model training or source mutation.'}, indent=2))
