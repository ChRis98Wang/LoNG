"""Time the dense height queries and intermediate 50 Hz camera ticks in isolation."""

import argparse
import statistics
import time

import torch

from long_t1.isaac.foothold import HeightIndex
from long_t1.isaac.frames import FrameBuffer
from long_t1.isaac.task import elevation
from long_t1.isaac.tof import TensorToF
from long_t1.run import load_config


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    dev, n = args.device, args.batch
    torch.set_num_threads(1)
    torch.manual_seed(47)

    def sync():
        if torch.device(dev).type == "cuda":
            torch.cuda.synchronize(dev)

    def ms(fn):
        fn()
        times = []
        for _ in range(args.repeat):
            sync()
            start = time.perf_counter()
            fn()
            sync()
            times.append((time.perf_counter() - start) * 1000)
        return statistics.median(times)

    x, y = torch.meshgrid(torch.arange(16), torch.arange(6), indexing="ij")
    centres = torch.stack((x.flatten() * 0.15 + 0.55, y.flatten() * 0.16 - 0.4), 1)
    boxes = torch.cat((centres, torch.full((96, 3), 0.05)), 1)[None]
    index = HeightIndex(boxes, dev)
    boxes = boxes.to(dev).expand(n, -1, -1)
    levels = torch.zeros(n, device=dev, dtype=torch.long)
    queries = torch.rand(n, 2368, 2, device=dev) * 4 - 1
    torch.testing.assert_close(index.height(levels, queries), elevation(boxes, queries))
    print("height_ms", ms(lambda: elevation(boxes, queries)), ms(lambda: index.height(levels, queries)))
    c = TensorToF(load_config(), n, dev)
    pose = torch.eye(4, device=dev).repeat(n, 1, 1)
    cam = pose.clone()
    cam[:, :3, :3] = c.optical
    c.sensor.push(torch.rand(n, 190, 288, device=dev) * 2 + 0.25, cam, 0.0)
    fb = FrameBuffer(n, dev, 0.30)
    original = c.sensor.observe(pose, 0.0)[0]
    fb.push(original, pose, 0.0, levels == 0)
    torch.testing.assert_close(fb.observe(pose, 0.02)[0], original)
    print(
        "stationary_intermediate_ms",
        ms(lambda: c.sensor.observe(pose, 0.02)),
        ms(lambda: fb.observe(pose, 0.02)),
    )


if __name__ == "__main__":
    main()
