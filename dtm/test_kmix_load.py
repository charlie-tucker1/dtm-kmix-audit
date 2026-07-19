"""CPU smoke-test for kmix_sweep: load a real checkpoint, rebuild generation
specs at a custom (K, beta-mode), generate a tiny batch, verify shapes.

Run with JAX_PLATFORMS=cpu so it never contends with GPU training:
    JAX_PLATFORMS=cpu python dtm/test_kmix_load.py <model_saving_dir> <epoch>
"""

import sys

import jax.random as jr

from thrmlDenoising.DTM import DTM

sys.path.insert(0, "dtm")
from kmix_sweep import gen_final_images, rebuild_generation_specs  # noqa: E402


def main(base, epoch):
    dtm = DTM.load(base, epoch=epoch)
    print(f"loaded: {len(dtm.steps)} steps, {dtm.n_image_pixels}px")
    for beta_mode in ("anneal", "fixed"):
        dtm.steps, schedule = rebuild_generation_specs(dtm, 12, beta_mode)
        for free in (True, False):
            imgs = gen_final_images(dtm, jr.PRNGKey(0), free, 2, schedule)
            assert imgs.shape == (10, 2, 784), imgs.shape
            assert float(imgs.min()) >= 0.0 and float(imgs.max()) <= 1.0
            print(f"  {beta_mode} free={free}: OK {imgs.shape}")
    print("PASS: kmix load/rebuild/generate path works")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
