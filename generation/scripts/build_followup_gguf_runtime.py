"""Build the pinned text-only llama.cpp Python runtime on a CPU.

The package CMake file forces compilation of an unused common utility library.
This documented, hash-checked build-only patch disables it. Multimodal helpers
are disabled through their normal option. Generic libllama orchestration is
compiled at O0 to reduce compiler memory; the GGML numerical kernels retain
their native Release optimization. Numerical inference sources are not edited.
A persistent build directory permits incremental recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = 'https://files.pythonhosted.org/packages/d7/0f/b26ceec20294f5d592ac137ccc2f10e91fa1f35bb8555906b5718a625ac1/llama_cpp_python-0.3.19.tar.gz'
SOURCE_SHA256 = '6816e4a0a74ae9a356e7a0546e13147543f01f695c86a28d940e4b86519acf13'
BEFORE = 'set(LLAMA_BUILD_COMMON ON CACHE BOOL "Build llama.cpp common library" FORCE)'
AFTER = 'set(LLAMA_BUILD_COMMON OFF CACHE BOOL "Build llama.cpp common library" FORCE)'
VENDOR_LINE = '    add_subdirectory(vendor/llama.cpp)'
LOW_MEMORY_LINE = '    target_compile_options(llama PRIVATE -O0)'


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        raise ValueError('jobs must be positive')
    work = args.work_dir.resolve(); work.mkdir(parents=True, exist_ok=True)
    archive = work/'native_source/llama_cpp_python-0.3.19.tar.gz'
    archive.parent.mkdir(exist_ok=True)
    if not archive.is_file():
        with urllib.request.urlopen(SOURCE_URL, timeout=120) as response, archive.open('wb') as handle:
            while block := response.read(2**20):
                handle.write(block)
    if file_sha(archive) != SOURCE_SHA256:
        raise ValueError('Source distribution checksum mismatch')
    source = archive.parent/'llama_cpp_python-0.3.19'
    if not source.is_dir():
        with tarfile.open(archive) as bundle:
            bundle.extractall(archive.parent, filter='data')
    cmake = source/'CMakeLists.txt'
    content = cmake.read_text()
    if content.count(BEFORE) == 1 and AFTER not in content:
        cmake.write_text(content.replace(BEFORE, AFTER))
    elif content.count(AFTER) != 1 or BEFORE in content:
        raise ValueError('Unexpected CMake source; refusing an unreviewed patch')
    content = cmake.read_text()
    previous_line = '    target_compile_options(llama PRIVATE -O1)'
    if previous_line in content:
        content = content.replace(previous_line, LOW_MEMORY_LINE)
        cmake.write_text(content)
    if LOW_MEMORY_LINE not in content:
        if content.count(VENDOR_LINE) != 1:
            raise ValueError('Unexpected vendor declaration; refusing an unreviewed build change')
        cmake.write_text(content.replace(VENDOR_LINE, VENDOR_LINE+'\n'+LOW_MEMORY_LINE))
    temporary = work/'buildtmp'; temporary.mkdir(exist_ok=True)
    build = work/'native_build_cpu'
    environment = dict(os.environ)
    environment.update(TMPDIR=str(temporary), CC='gcc', CXX='g++',
                       CMAKE_BUILD_PARALLEL_LEVEL=str(args.jobs),
                       CMAKE_ARGS='-DGGML_CUDA=OFF -DGGML_NATIVE=ON -DGGML_BLAS=OFF -DLLAVA_BUILD=OFF')
    command = [sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--no-deps',
               '--no-build-isolation', '--config-settings=build-dir='+str(build), str(source)]
    record = {'package': 'llama-cpp-python', 'version': '0.3.19',
              'source_sha256': SOURCE_SHA256, 'cmake_patch': {'before': BEFORE, 'after': AFTER,
              'added_after_vendor': LOW_MEMORY_LINE},
              'patched_cmake_sha256': file_sha(cmake), 'numerical_inference_sources_modified': False,
              'cmake_args': environment['CMAKE_ARGS'], 'compiler': 'gcc/g++',
              'optimization': 'libllama generic code O0; GGML numerical kernels Release O3/native',
              'build_parallel_level': args.jobs, 'command': command}
    output = ROOT/'results/followup_operations'; output.mkdir(parents=True, exist_ok=True)
    log = output/'native_text_runtime_build.console.log'
    start = time.monotonic()
    with log.open('a') as handle:
        handle.write(json.dumps(record)+'\n'); handle.flush()
        result = subprocess.run(command, env=environment, stdout=handle, stderr=subprocess.STDOUT)
    record.update(exit_code=result.returncode, wall_seconds=time.monotonic()-start)
    (output/'native_text_runtime_build.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps({'exit_code': result.returncode, 'wall_seconds': record['wall_seconds'],
                      'console': str(log)}), flush=True)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
