"""Triton Vector Addition — Annotated with the School / Students Analogy.

Based on the official Triton tutorial (01-vector-add):
  https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html

KEY MENTAL FLIP vs. CUDA:
  - CUDA   : kernel = recipe run by ONE INDIVIDUAL STUDENT (threadIdx.x).
  - Triton : kernel = recipe run by ONE WHOLE CLASS (program / block) on a school (SM).

HARDWARE SUBTLETY:
  - BLOCK_SIZE (e.g. 1024) is the number of *elements* on the class's worksheet,
    NOT the number of physical students!
  - Physical students = num_warps * 32 (default num_warps=4 -> 128 students = 1 warp
    per teacher on a T4). Here each of those 128 students silently handles
    1024 / 128 = 8 elements in registers, managed automatically by the Triton compiler.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(
    x_ptr,                    # Storeroom (GDDR6) address of list X
    y_ptr,                    # Storeroom (GDDR6) address of list Y
    output_ptr,               # Storeroom (GDDR6) address of output list
    n_elements,               # Total items in the district's job (N)
    BLOCK_SIZE: tl.constexpr, # Compile-time constant: items ONE CLASS handles (power of 2)
):
    # 1. "Which class am I?" (Exact equivalent of CUDA's `blockIdx.x`)
    pid = tl.program_id(axis=0)

    # 2. Where on the storeroom shelf does MY class's chunk start?
    block_start = pid * BLOCK_SIZE

    # 3. Hand the WHOLE class its item indices at once: [0, 1, ..., BLOCK_SIZE - 1].
    #    Replaces CUDA's `threadIdx.x` — compiler maps this tile across `num_warps`
    #    rigid 32-seat warps in registers automatically.
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # 4. Boundary guard for the last class (equivalent of CUDA's `if (i < n)`).
    mask = offsets < n_elements

    # 5. Coalesced bus load from the storeroom (GDDR6) into students' desks (registers).
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # 6. Every student adds their assigned numbers on their desk (no whiteboard needed).
    output = x + y

    # 7. Coalesced write back down the storeroom road to GDDR6.
    tl.store(output_ptr + offsets, output, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)
    assert x.is_cuda and y.is_cuda and output.is_cuda
    n_elements = output.numel()

    # How many CLASSES to queue across the 40 schools (equivalent of CUDA's `gridDim.x`).
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    # Launch: notice no `blockDim` / `threadIdx`! Default num_warps=4 (128 students/class).
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output


if __name__ == "__main__":
    torch.manual_seed(0)
    size = 1_000_000
    x = torch.arange(size, device="cuda", dtype=torch.float32)
    y = 2.0 * x
    out = add(x, y)
    assert torch.allclose(out, 3.0 * x)
    print(f"vector_add_triton: {size:,} elements verified | max err = {(out - 3.0 * x).abs().max().item():.1e}")
