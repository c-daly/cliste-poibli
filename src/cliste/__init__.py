"""Cliste learns and recalls experiences through vector symbolic representations."""

import os

# Sleep makes temporary copies sized to Cliste's growing memory. With the default caching
# allocator those blocks fragment over a long life (reserved memory grew ~1 GiB per thousand
# moments while a reader read) until the GPU spills into system memory and slows ~6x.
# Expandable segments keep reserved memory flat. Read when CUDA first allocates, so set here,
# before any of Cliste's modules touch the GPU; an explicit setting is left alone.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
