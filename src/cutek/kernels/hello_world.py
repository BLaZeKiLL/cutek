import functools

import cutlass
import cutlass.cute as cute


@cute.kernel
def _hello_world_kernel():
    # Get the x component of the thread index (y and z components are unused)
    tidx, _, _ = cute.arch.thread_idx()
    # Only the first thread (thread 0) prints the message
    if tidx == 0:
        cute.printf("Hello world")


@cute.jit
def _hello_world():
    # Print hello world from host code
    cute.printf("hello world")

    # Launch kernel
    _hello_world_kernel().launch(
        grid=(1, 1, 1),  # Single thread block
        block=(32, 1, 1),  # One warp (32 threads) per thread block
    )


@functools.cache
def _get_compiled_hello_world_kernel():
    compiled_kernel = cute.compile(_hello_world)

    return compiled_kernel


def hello_world():
    kernel = _get_compiled_hello_world_kernel()
    kernel()
