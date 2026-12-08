import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _swish_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # swish(x) = x * sigmoid(x) = x / (1 + exp(-x)), fused in registers.
    y = x * (1.0 / (1.0 + tl.exp(-x)))
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    """
    Simple model that performs a Swish activation (fused Triton kernel).
    """

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Swish activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Swish applied, same shape as input.
        """
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return y
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _swish_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
        return y


batch_size = 4096
dim = 393216


def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]


def get_init_inputs():
    return []  # No special initialization inputs needed
