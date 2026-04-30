from copy import copy
from functools import partial
import os
import numpy as np
import logging
from PIL import Image
import scipy

# Module-level logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
from plotoptix.materials import (
    m_plastic,
    m_clear_glass,
    m_transparent_plastic,
)

from threading import Event

event = Event()


def main():

    # Set to True for a close-up view of the inset box region, False for a wider view of the full domain
    zoom = True

    parent = os.path.dirname(os.path.abspath(__file__))
    out_fname = parent + f"/domain.png"
    initialize = partial(init, wall_inset=True, zoom=zoom)
    write_image_to_file = partial(save_image, fname=out_fname)

    headless = False
    if headless:
        from plotoptix import NpOptiX as OptiX
    else:
        from plotoptix import TkOptiX as OptiX

    optix = OptiX(
        on_rt_accum_done=write_image_to_file,
        on_initialization=initialize,
        start_now=True,
        width=4096,
        height=4096,
    )
    if headless:
        event.wait()
        logger.info("done")
        optix.close()


def save_image(rt, fname):
    """Headless save: fetch OptiX framebuffer and write PNG/JPG with Pillow."""
    logger.debug("camera: %s", rt.get_camera("cam1"))

    img = rt.get_rt_output()
    if img is None:
        raise RuntimeError("rt.get_rt_output() returned None (no framebuffer).")
    if img.ndim != 3 or img.shape[-1] not in (3, 4):
        raise ValueError(f"Unexpected image shape from OptiX: {img.shape}")
    if img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype is not np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    Image.fromarray(img, mode="RGB").save(fname)
    logger.info("Saved image to %s", os.path.abspath(fname))
    event.set()
    logger.info("rt completed!")


def init(rt, wall_inset=False, zoom=False):

    scale_fact = 0.2
    a = 1.0 * scale_fact

    rt.set_param(
        min_accumulation_step=8,
        max_accumulation_frames=512,
        light_shading="Soft",
    )

    eps = 1.0 * a if zoom else 1e-2 * a
    rt.set_uint("path_seg_range", 5, 20)
    rt.set_float("scene_epsilon", eps)
    rt.set_background(10.5)
    rt.set_ambient(1.0)

    exposure = 5.0
    gamma = 3.0
    rt.set_float("tonemap_exposure", exposure)
    rt.set_float("tonemap_igamma", 1 / gamma)
    rt.set_float("denoiser_blend", 0.6)
    rt.add_postproc("Denoiser")

    #### MATERIALS
    rt.setup_material("plastic", m_plastic)
    rt.setup_material("transparent_plastic", m_transparent_plastic)
    rt.setup_material("glass", m_clear_glass)
    refrac = 1.5
    m_clear_glass["VarFloat3"]["refraction_index"] = [refrac, refrac, refrac]
    rt.update_material("glass", m_clear_glass)

    glass_mat = copy(m_clear_glass)
    pank = 40.0 * np.array([255, 0, 144]) / 255.0
    glass_color = pank

    rt.setup_material("glass_plastic", glass_mat)

    mat = m_plastic
    mat["VarFloat"]["reflectivity_range"] = 0.6
    mat["VarFloat3"]["surface_albedo"] = [0.3, 0.3, 0.3]
    mat["VarFloat3"]["refraction_index"] = [1.3, 1.3, 1.3]
    mat["VarFloat"]["base_roughness"] = 0.8

    Lx = 1500 * a if zoom else 5000 * a
    Ly = 1500 * a if zoom else 5000 * a
    H = 40 * a

    kbt = 4.07e-3  # aJ
    mg = 0.0303  # pN
    beta = kbt / mg

    wall_color = np.array([20, 20, 20]) / 255.0
    inner_color = np.array([0, 0, 0]) / 255.0
    if zoom:
        outer_color = np.array([80, 80, 80]) / 255.0
    else:
        outer_color = inner_color

    phi = 0.32 if zoom else 0.05 # modify density for visual appeal

    # adjusting L gives space for walls without overlapping particles
    pos = place_colloids(Lx=Lx - 4 * a, Ly=Ly - 4 * a, beta=beta, phi=phi, a=a)
    pos += np.array([2 * a, 2 * a, 0.0])
    pos -= np.array([Lx / 2, Ly / 2, 0.0])

    particle_walls = place_particle_walls(Lx, Ly, a, H)

    # this makes the bottom floor
    box_size = 500 * a
    vertices, triangles = make_rectangle(-Lx / 2, -Ly / 2, Lx, Ly)
    rt.set_mesh("bottom_wall", vertices, triangles, c=0.3, mat="diffuse")
    ceil_color = 100.0 * np.array([100, 100, 100]) / 255.0
    vertices, triangles = make_rectangle(-Lx / 2, 0, Lx, Ly / 2, z=H)
    rt.set_mesh("top_wall", vertices, triangles, c=ceil_color, mat="glass")

    if wall_inset:
        place_inset_walls(rt, a, H, box_size, glass_color)
        # select particles inside the inset box region and store in inner_pos
        ix0 = -box_size / 2
        ix1 = +box_size / 2
        iy0 = -box_size / 2
        iy1 = +box_size / 2

        mask = (
            (pos[:, 0] >= ix0)
            & (pos[:, 0] <= ix1)
            & (pos[:, 1] >= iy0)
            & (pos[:, 1] <= iy1)
        )
        inner_pos = pos[mask]
        pos = pos[~mask]

    rt.setup_material("m_colloid", mat)

    rad_scale = 1.0 if zoom else 2.5
    wall_rad_scale = 3.5
    rt.set_data(
        "colloids_inner",
        mat="m_colloid",
        pos=inner_pos,
        r=rad_scale * a,
        geom="ParticleSetConstSize",
        c=inner_color,
    )

    rt.set_data(
        "colloids_outer",
        mat="m_colloid",
        pos=pos,
        r=rad_scale * a,
        geom="ParticleSetConstSize",
        c=outer_color,
    )

    rt.set_data(
        "walls",
        mat="plastic",
        pos=particle_walls,
        r=wall_rad_scale * a,
        geom="ParticleSetConstSize",
        c=wall_color,
    )

    if zoom:
        rt.setup_camera(
            "cam1",
            cam_type="DoF",
            eye=[-225.0, -150.0, 300],
            up=[0.40, 0.2, 0.9],
            target=[0.0, 0.0, 0.0],
            aperture_radius=0.001,
            fov=15.0,
            focal_scale=1.0,
        )
    else:
        rt.setup_camera(
            "cam1",
            cam_type="DoF",
            eye=[-0, 0, 700],
            up=[1.0, 0.0, 0.0],
            target=[0.0, 0.0, 0.0],
            aperture_radius=0.001,
            fov=80.0,
            focal_scale=1.0,
        )

def place_inset_walls(rt, a, H, box_size, glass_color):
    wall_width = 3.0 * a
    wallmat = "glass_plastic"
    box_size += wall_width  # helps inner particles not pop through the walls
    corner = np.array([-box_size / 2, -box_size / 2, 0])
    rt.set_data(
        "glass_box1",
        geom="Parallelepipeds",
        mat=wallmat,
        pos=corner,
        u=[box_size, 0, 0],
        v=[0, wall_width, 0],
        w=[0, 0, H],
        c=glass_color,
    )
    rt.set_data(
        "glass_box2_",
        geom="Parallelepipeds",
        mat=wallmat,
        pos=corner,
        u=[wall_width, 0, 0],
        v=[0, box_size, 0],
        w=[0, 0, H],
        c=glass_color,
    )
    corner = np.array([box_size / 2, box_size / 2, H])
    rt.set_data(
        "glass_box3_",
        geom="Parallelepipeds",
        mat=wallmat,
        pos=corner,
        u=[-wall_width, 0, 0],
        v=[0, -box_size, 0],
        w=[0, 0, -H],
        c=glass_color,
    )
    rt.set_data(
        "glass_box4_",
        geom="Parallelepipeds",
        mat=wallmat,
        pos=corner,
        u=[-box_size, 0, 0],
        v=[0, -wall_width, 0],
        w=[0, 0, -H],
        c=glass_color,
    )


def place_particle_walls(Lx, Ly, a, H):
    spacing = 2 * a

    # wall coordinates (inward by a)
    x_min = -Lx / 2 + a
    x_max = Lx / 2 - a
    y_min = -Ly / 2 + a
    y_max = Ly / 2 - a

    nx = int(np.floor((Lx - 2 * a) / spacing)) + 1
    ny = int(np.floor((Ly - 2 * a) / spacing)) + 1
    nz = int(np.floor(H / spacing)) + 1

    positions = []

    z_vals = np.linspace(a, H - a, nz)

    x_vals = np.linspace(x_min, x_max, nx)
    for z in z_vals:
        for x in x_vals:
            positions.append((x, y_min, z))  # front wall
            positions.append((x, y_max, z))  # back wall

    y_vals = np.linspace(y_min, y_max, ny)
    for z in z_vals:
        for y in y_vals:
            positions.append((x_min, y, z))  # left wall
            positions.append((x_max, y, z))  # right wall

    return positions


def place_colloids(Lx, Ly, beta, phi, a):
    N = int(phi * (Lx * Ly) / (np.pi * a**2))
    print(f"Placing {N} particles in box {Lx} x {Ly} with phi={phi}")
    L = np.array([Lx, Ly, np.inf])
    rng = np.random.default_rng()

    def sample_positions(n):
        x = rng.uniform(0, Lx, size=n)
        y = rng.uniform(0, Ly, size=n)
        z = a + rng.exponential(scale=beta, size=n)
        return np.stack((x, y, z), axis=1)

    pos = sample_positions(N)
    r_min = a * (2 + 0.02)

    # Initial batch-based resolution: repeatedly resample only the particles
    # that were newly placed in the previous batch. On the very first iteration
    # we replace any particle that participates in an overlap (original behavior),
    # then on subsequent iterations we only replace indices that were resampled
    # in the previous batch. This reduces KD-tree rebuilds while avoiding
    # throwing away all accepted particles each time.
    tree = scipy.spatial.KDTree(pos, boxsize=L, compact_nodes=True)
    pairs = tree.query_pairs(r=r_min)
    if not pairs:
        return pos

    # initial overlapping set: replace all participants
    overlapping = set(i for pair in pairs for i in pair)
    overlapping = sorted(overlapping)
    print(
        f"Initial placement: found {len(pairs)} overlaps, resampling {len(overlapping)} particles"
    )

    # Resample the overlapping indices as a batch
    pos[overlapping] = sample_positions(len(overlapping))
    new_indices = set(overlapping)

    max_iters = 100
    it = 0
    while it < max_iters:
        it += 1
        tree = scipy.spatial.KDTree(pos, boxsize=L)
        pairs = tree.query_pairs(r=r_min)
        if not pairs:
            # no overlaps, done
            break

        overlapping = set(i for pair in pairs for i in pair)

        # Only remove/replace those that were newly placed in the last batch
        to_replace = sorted(list(overlapping & new_indices))

        if not to_replace:
            # If there are overlaps but none involve newly placed particles,
            # we're stuck (previously accepted particles overlap). Fall back to
            # replacing all overlapping participants to make progress.
            to_replace = sorted(overlapping)
            print(
                f"Iteration {it}: overlaps exist but none are newly placed."
                " Falling back to replace all overlapping participants"
            )
        else:
            print(f"Iteration {it}: replacing {len(to_replace)} newly placed particles")

        pos[to_replace] = sample_positions(len(to_replace))

        new_indices = set(to_replace)

    if it >= max_iters:
        print(
            f"Warning: reached max iterations ({max_iters}) with {len(pairs)} overlaps remaining"
        )

    return pos


def make_rectangle(x0, y0, lx, ly, z=0.0):
    vertices = np.array(
        [
            [x0, y0, z],
            [x0 + lx, y0, z],
            [x0, y0 + ly, z],
            [x0 + lx, y0 + ly, z],
        ]
    )
    triangles = np.array([[0, 1, 2], [1, 3, 2]])
    return vertices, triangles


if __name__ == "__main__":
    main()
