"""CPU walkthrough of the index math in vector_add.cu.

Each CUDA thread handles one element:

    i = blockIdx.x * blockDim.x + threadIdx.x

The host launches enough blocks to cover the array. Threads whose i
falls past the end are skipped, which is the `if (i < size)` in the kernel.

See every thread on a tiny problem:

    python vector_add_cpu.py --size 10 --threads 4

Match the .cu file (1_000_000 elements, 256 threads per block):

    python vector_add_cpu.py --size 1000000 --threads 256
"""

import argparse


def vector_add(size: int, threads_per_block: int, show_threads: bool) -> None:
    h_a = [i for i in range(size)]
    h_b = [i * 2 for i in range(size)]
    dev_c = [None] * size

    blocks_per_grid = (size + threads_per_block - 1) // threads_per_block
    launched = blocks_per_grid * threads_per_block

    print(f"size             = {size}")
    print(f"threadsPerBlock  = {threads_per_block}")
    print(f"blocksPerGrid    = {blocks_per_grid}")
    print(f"threads launched = {launched}")
    print(f"idle threads     = {launched - size}")
    print()

    if show_threads:
        print(f"{'block':>6} {'thread':>7} {'i':>8}  action")

    for block_idx in range(blocks_per_grid):
        for thread_idx in range(threads_per_block):
            i = block_idx * threads_per_block + thread_idx
            if i < size:
                dev_c[i] = h_a[i] + h_b[i]
                action = f"c[{i}] = {h_a[i]} + {h_b[i]} = {dev_c[i]}"
            else:
                action = "skipped (i >= size)"
            if show_threads:
                print(f"{block_idx:6d} {thread_idx:7d} {i:8d}  {action}")

    h_c = dev_c
    last = size - 1
    print()
    print(f"Vector addition of {size} elements")
    print(f"Verification: c[0]={h_c[0]}, c[{last}]={h_c[last]}")
    matched = sum(value == 3 * i for i, value in enumerate(h_c))
    print(f"elements equal to 3*i: {matched} / {size}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU model of vector_add.cu")
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--show-threads",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Print every thread. Defaults to on when size <= 64.",
    )
    args = parser.parse_args()
    if args.size <= 0 or args.threads <= 0:
        raise SystemExit("size and threads must be positive")
    show = args.show_threads if args.show_threads is not None else args.size <= 64
    if show and args.size > 4096:
        raise SystemExit("size is too large to print every thread; use --no-show-threads")
    vector_add(args.size, args.threads, show)


if __name__ == "__main__":
    main()
