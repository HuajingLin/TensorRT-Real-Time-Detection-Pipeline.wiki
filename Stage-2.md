## Why design it this way?

Suppose there are three slots; at any given moment, the state might look like this:

Slot 0: The GPU is currently running TensorRT inference.

Slot 1: The next frame is being copied from the CPU to the GPU.

Slot 2: The CPU is writing a newly decoded frame into `h_frame`.

By overlapping decoding, transmission, and computation in this way, the GPU is not left idling while waiting for data, which significantly increases throughput.