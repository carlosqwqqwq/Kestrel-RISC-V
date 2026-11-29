"""Build the standalone OpenVINO C API runner with g++ and a local runtime SDK."""
import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', type=Path, help='OpenVINO root containing include/ and libs/ or lib/')
    parser.add_argument('--library', type=Path, help='Explicit target openvino_c library for cross builds')
    parser.add_argument('--cxx', default='g++')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.sdk is None:
        import openvino
        args.sdk = Path(openvino.__file__).parent
    library = args.library
    if library is None:
        libraries = [p for pattern in ('openvino_c.dll', 'libopenvino_c.so', 'libopenvino_c.so.*', 'libopenvino_c.dylib')
                     for p in sorted(args.sdk.rglob(pattern))]
        if not libraries:
            parser.error('openvino_c library missing from SDK')
        library = libraries[0]
    flags = ['-static-libgcc', '-static-libstdc++'] if library.suffix == '.dll' else []
    subprocess.run([args.cxx, '-std=c++17', '-O2', *flags, '-I', str(args.sdk / 'include'),
                    str(Path(__file__).with_name('kitten_native.cpp')), str(library), '-o', str(args.out)], check=True)
    print(f'{args.out} requires the target OpenVINO Runtime IR frontend and CPU plugin from {library.parent}')


if __name__ == '__main__':
    main()
