pub mod vec3simd;

use std::time::SystemTime;

use glam::{IVec3, Vec2, Vec3, ivec3, vec3};
use minifb::{Key, KeyRepeat, MouseButton, MouseMode, Scale, ScaleMode, Window, WindowOptions};
use wide::{f32x16, i32x16, u32x16};

#[cfg(all(target_arch = "x86_64"))]
use core::arch::x86_64::*;

use crate::vec3simd::{IVec3Simd, Vec3Simd};

const WIDTH: usize = 320;
const HEIGHT: usize = 180;
const SCALE: Scale = Scale::X4;

const MAX_ITERATONS: usize = 200;

fn hit_aabb(
    min: Vec3Simd,
    max: Vec3Simd,
    ray_origin: Vec3Simd,
    inv_ray_direction: Vec3Simd,
) -> (f32x16, f32x16, Vec3Simd) {
    let mut tmin = f32x16::splat(0.0);
    let mut tmax = f32x16::splat(f32::MAX);
    let mut tnear = Vec3Simd::default();

    for i in 0..3 {
        let ray_origin_componenent = ray_origin.component(i);
        let dir_inv_component = inv_ray_direction.component(i);
        let t1 = (min.component(i) - ray_origin_componenent) * dir_inv_component;
        let t2 = (max.component(i) - ray_origin_componenent) * dir_inv_component;

        let t_near = t1.min(t2);
        let t_far = t1.max(t2);

        tmin = tmin.max(t_near);
        tmax = tmax.min(t_far);
        tnear.set_component(i, t_near);
    }

    (tmin, tmax, tnear)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn gather_u32x16_avx2(data: &[u32], indices: u32x16, mask: u32x16) -> u32x16 {
    unsafe {
        // Reinterpret the 16-lane vectors as pairs of 256-bit AVX2 registers
        let [idx_lo, idx_hi]: [__m256i; 2] = bytemuck::cast(indices);
        let [mask_lo, mask_hi]: [__m256i; 2] = bytemuck::cast(mask);

        let fallback = _mm256_setzero_si256();
        let base_ptr = data.as_ptr() as *const i32;

        // Gather lower 8 lanes and upper 8 lanes (SCALE = 4 bytes per u32)
        let res_lo = _mm256_mask_i32gather_epi32::<4>(fallback, base_ptr, idx_lo, mask_lo);
        let res_hi = _mm256_mask_i32gather_epi32::<4>(fallback, base_ptr, idx_hi, mask_hi);

        return bytemuck::cast([res_lo, res_hi]);
    }
}

#[inline(always)]
fn gather_u32x16_scalar(data: &[u32], indices: u32x16, mask: u32x16) -> u32x16 {
    // Portable scalar fallback for non-AVX2 targets (ARM NEON, SSE, etc.)
    let idx_arr = indices.as_array();
    let mask_arr = mask.as_array();
    let mut out = [0u32; 16];

    for lane in 0..16 {
        if mask_arr[lane] != 0 {
            out[lane] = data[idx_arr[lane] as usize];
        }
    }
    u32x16::new(out)
}

#[inline(always)]
fn gather_u32x16<const USE_AVX2: bool>(data: &[u32], indices: u32x16, mask: u32x16) -> u32x16 {
    if USE_AVX2 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            gather_u32x16_avx2(data, indices, mask)
        }
        #[cfg(not(target_arch = "x86_64"))]
        unreachable!()
    } else {
        gather_u32x16_scalar(data, indices, mask)
    }
}

#[derive(Debug)]
struct Camera {
    origin: Vec3,
    target: Vec3,
    fov_y: f32,
    aspect_ratio: f32,
    #[allow(unused)]
    forward: Vec3,
    #[allow(unused)]
    right: Vec3,
    #[allow(unused)]
    up: Vec3,
    pixel_delta_u: Vec3,
    pixel_delta_v: Vec3,
    pixel00_loc: Vec3,
}

impl Camera {
    fn new(position: Vec3, target: Vec3, fov_y: f32, aspect_ratio: f32) -> Self {
        let mut camera = Camera {
            origin: position,
            target,
            fov_y,
            aspect_ratio,
            forward: Vec3::ZERO,
            right: Vec3::ZERO,
            up: Vec3::ZERO,
            pixel_delta_u: Vec3::ZERO,
            pixel_delta_v: Vec3::ZERO,
            pixel00_loc: Vec3::ZERO,
        };

        camera.update();

        camera
    }

    fn update(&mut self) {
        self.forward = (self.target - self.origin).normalize();
        self.right = self.forward.cross(Vec3::Y).normalize();
        self.up = self.right.cross(self.forward).normalize();

        let viewport_height = 2.0 * (self.fov_y * 0.5).tan();
        let viewport_width = viewport_height * self.aspect_ratio;
        let focal_length = 1.0;

        let viewport_u = self.right * viewport_width;
        let viewport_v = self.up * -viewport_height;

        self.pixel_delta_u = viewport_u / WIDTH as f32;
        self.pixel_delta_v = viewport_v / HEIGHT as f32;

        let viewport_upper_left =
            self.origin + self.forward * focal_length - viewport_u * 0.5 - viewport_v * 0.5;
        self.pixel00_loc = viewport_upper_left + 0.5 * (self.pixel_delta_u + self.pixel_delta_v);
    }
}

fn main() {
    let mut buffer = vec![0u32; WIDTH * HEIGHT];

    let use_avx2: bool = std::is_x86_feature_detected!("avx2");

    let mut window = Window::new(
        "Toy Voxel Engine",
        WIDTH,
        HEIGHT,
        WindowOptions {
            resize: false,
            scale_mode: ScaleMode::Stretch,
            scale: SCALE,
            ..WindowOptions::default()
        },
    )
    .expect("Unable to create the window");

    window.set_target_fps(60);

    let mut mouse_pos = window
        .get_mouse_pos(MouseMode::Pass)
        .map_or_default(|pos| Vec2::from(pos));
    let mut mouse_pos_delta = Vec2::ZERO;

    let mut time_since_last_metrics = SystemTime::now();
    let mut average_frame_time = 0.0f64;

    let mut heat_overlay = false;

    const MOVEMENT_SPEED: f32 = 0.2;
    const SCROLL_MOVEMENT_SPEED: f32 = 1.0;
    const ROTATION_SPEED: f32 = 0.1;
    const MOUSE_SENSITIVITY: f32 = 0.2;

    let mut camera = Camera::new(
        vec3((VOLUME_EDGE / 2) as f32, (VOLUME_EDGE / 2) as f32, 0.0),
        vec3((VOLUME_EDGE / 2) as f32, 0.0, (VOLUME_EDGE / 2) as f32),
        90.0_f32.to_radians(),
        WIDTH as f32 / HEIGHT as f32,
    );

    let background_color = vec3(0.5, 0.7, 1.0);

    let light_dir = vec3(-1.0, 1.0, -1.0).normalize();
    let light_color = vec3(1.0, 1.0, 1.0);

    const VOXEL_SIZE: f32 = 1.0;
    const INV_VOXEL_SIZE: f32 = 1.0 / VOXEL_SIZE;

    const VOLUME_EDGE: i32 = 64;
    const VOLUME_DIM: IVec3 = ivec3(VOLUME_EDGE, 8, VOLUME_EDGE);
    const VOLUME_SIZE: usize = (VOLUME_DIM.x * VOLUME_DIM.y * VOLUME_DIM.z) as usize;
    let volume_center = VOLUME_DIM.as_vec3() / 2.0 * VOXEL_SIZE;
    let volume_min = volume_center - VOLUME_DIM.as_vec3() / 2.0 * VOXEL_SIZE;
    let volume_max = volume_center + VOLUME_DIM.as_vec3() / 2.0 * VOXEL_SIZE;

    let mut volume: [u32; VOLUME_SIZE] = [0; VOLUME_SIZE]; // 4x4x4 volume
    for i in 0..VOLUME_DIM.x {
        for j in 0..VOLUME_DIM.y {
            for k in 0..VOLUME_DIM.z {
                let local_coord = Vec3::new(i as f32, j as f32, k as f32) + 0.5;
                let centered_coord = local_coord - (VOLUME_EDGE / 2) as f32;
                if centered_coord.length() >= VOLUME_EDGE as f32 * 0.65
                    || centered_coord.length() < VOLUME_EDGE as f32 * 0.4
                {
                    // let ratio = centered_coord.length() / VOLUME_EDGE as f32;
                    // let mut color = Vec3::splat(ratio);
                    let color = vec3(
                        i as f32 / VOLUME_DIM.x as f32,
                        j as f32 / VOLUME_DIM.y as f32,
                        k as f32 / VOLUME_DIM.z as f32,
                    );
                    let color_r = ((color.x * 255.0f32) as u32) << 16; // 0R00
                    let color_g = ((color.y * 255.0f32) as u32) << 08; // 00G0
                    let color_b = ((color.z * 255.0f32) as u32) << 00; // 000B
                    let color_u32 = color_r | color_g | color_b; // 0RGB
                    let index = i + j * VOLUME_DIM.x + k * VOLUME_DIM.x * VOLUME_DIM.y;
                    volume[index as usize] = color_u32;
                }
            }
        }
    }

    let local_x = i32x16::new([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]);
    let local_y = i32x16::new([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);

    while window.is_open() && !window.is_key_down(Key::Escape) {
        let frame_start = SystemTime::now();

        window
            .get_keys_pressed(KeyRepeat::No)
            .iter()
            .for_each(|key| match key {
                // Miscs
                Key::F1 => heat_overlay = !heat_overlay,
                _ => (),
            });
        {}

        let mut rotation = Vec2::ZERO;
        let mut forward_translation = Vec3::ZERO;

        window.get_keys().iter().for_each(|key| match key {
            // Camera controls
            Key::W => forward_translation += MOVEMENT_SPEED,
            Key::S => forward_translation -= MOVEMENT_SPEED,
            Key::A => rotation.y -= ROTATION_SPEED,
            Key::D => rotation.y += ROTATION_SPEED,
            Key::Space => rotation.x -= ROTATION_SPEED,
            Key::LeftShift => rotation.x += ROTATION_SPEED,
            _ => (),
        });

        if let Some(scroll) = window.get_scroll_wheel() {
            forward_translation += scroll.1 / 12.0 * SCROLL_MOVEMENT_SPEED;
        }

        if let Some(pos) = window.get_mouse_pos(MouseMode::Pass) {
            let p = Vec2::from(pos);
            mouse_pos_delta = mouse_pos - p;
            mouse_pos = p;
        }

        if window.get_mouse_down(MouseButton::Left) {
            rotation.y += mouse_pos_delta.x * MOUSE_SENSITIVITY * ROTATION_SPEED;
            rotation.x += mouse_pos_delta.y * MOUSE_SENSITIVITY * ROTATION_SPEED;
        }

        // Move camera along its forward axis
        camera.origin += camera.forward * forward_translation;
        if camera.origin.distance(camera.target) < 1.0 {
            camera.origin = camera.target - camera.forward * 1.0;
        }

        // Rotate camera around target
        let mut pos = camera.origin - camera.target;

        pos = pos.rotate_y(rotation.y);

        let dir = pos.normalize();
        let current_pitch = dir.y.clamp(-1.0, 1.0).asin();
        let max_pitch = std::f32::consts::FRAC_PI_2 - 1.0_f32.to_radians();
        let min_pitch = -max_pitch;
        let target_pitch = (current_pitch - rotation.x).clamp(min_pitch, max_pitch);
        let clamped_rot_x = current_pitch - target_pitch;
        pos = pos.rotate_axis(camera.right, clamped_rot_x);

        camera.origin = pos + camera.target;

        camera.update();

        let patches_to_dbg = vec![
            // 1 / 4
            // (WIDTH / 16, HEIGHT / 16),
            // 1 / 2
            // (WIDTH / 8, HEIGHT / 8),
        ];

        // Process image in blocks of 4x4 pixels
        for chunk_y in 0..(HEIGHT / 4) {
            for chunk_x in 0..(WIDTH / 4) {
                let x = i32x16::splat((chunk_x as i32) * 4) + local_x;
                let y = i32x16::splat((chunk_y as i32) * 4) + local_y;

                let x_f32 = f32x16::from_i32x16(x);
                let y_f32 = f32x16::from_i32x16(y);

                let to_dbg = patches_to_dbg.contains(&(chunk_x, chunk_y));

                let pixel_center = Vec3Simd::from(camera.pixel00_loc)
                    + x_f32 * Vec3Simd::from(camera.pixel_delta_u)
                    + y_f32 * Vec3Simd::from(camera.pixel_delta_v);

                let ray_direction = (pixel_center - Vec3Simd::from(camera.origin)).normalize();
                let inv_ray_direction = f32x16::splat(1.0) / ray_direction;

                let grad = 0.5 * ray_direction.y + 1.0;

                let bg_color = (1.0 - grad) * 1.0 + grad * Vec3Simd::from(background_color);
                let mut color = bg_color;

                // Volume
                let (_tmin, _tmax, tnear) = hit_aabb(
                    Vec3Simd::from(volume_min),
                    Vec3Simd::from(volume_max),
                    Vec3Simd::from(camera.origin),
                    inv_ray_direction,
                );

                let mut last_step_x = bytemuck::cast::<f32x16, i32x16>(
                    tnear.x.simd_ge(tnear.y) & tnear.x.simd_ge(tnear.z),
                );
                let mut last_step_y =
                    !last_step_x & bytemuck::cast::<f32x16, i32x16>(tnear.y.simd_ge(tnear.z));
                let mut last_step_z = !last_step_x & !last_step_y;

                let mut flipped = i32x16::ZERO;

                let grid_origin = camera.origin * INV_VOXEL_SIZE;
                let grid_min = (volume_min * INV_VOXEL_SIZE).round();

                let mut voxel = IVec3Simd::from(grid_origin.floor().as_ivec3());

                let mut step = ray_direction.signum().fast_round_int();

                let mut t_delta = Vec3Simd::new(
                    ray_direction
                        .x
                        .simd_ne(0.0)
                        .select((1.0 / ray_direction.x).abs(), f32x16::splat(1e30f32)),
                    ray_direction
                        .y
                        .simd_ne(0.0)
                        .select((1.0 / ray_direction.y).abs(), f32x16::splat(1e30f32)),
                    ray_direction
                        .z
                        .simd_ne(0.0)
                        .select((1.0 / ray_direction.z).abs(), f32x16::splat(1e30f32)),
                );

                let mut t_max = Vec3Simd::new(
                    ray_direction.x.is_sign_positive().select(
                        ((voxel.x + 1).round_float() - grid_origin.x) * t_delta.x,
                        (grid_origin.x - voxel.x.round_float()) * t_delta.x,
                    ),
                    ray_direction.y.is_sign_positive().select(
                        ((voxel.y + 1).round_float() - grid_origin.y) * t_delta.y,
                        (grid_origin.y - voxel.y.round_float()) * t_delta.y,
                    ),
                    ray_direction.z.is_sign_positive().select(
                        ((voxel.z + 1).round_float() - grid_origin.z) * t_delta.z,
                        (grid_origin.z - voxel.z.round_float()) * t_delta.z,
                    ),
                );

                // let mut active_mask =
                //     bytemuck::cast::<f32x16, i32x16>(tmin.simd_le(tmax) & tmax.is_sign_positive());
                let mut active_mask = i32x16::splat(-1);
                let mut hit_data = u32x16::splat(0);

                const SEGMENT_STEPS: usize = 16; // Tune: 16-32 gives smooth curves with <5% overhead
                // Should be "planet" radius, but probably need way bigger grid for this to work visually
                let inv_planet_radius = f32x16::splat(1.0 / (VOLUME_EDGE * 2) as f32);

                // Track exact floating-point position in unwrapped grid space
                let mut pos = Vec3Simd::from(camera.origin); // Start at camera position
                let mut dir = ray_direction; // Normalized initial direction
                let mut total_t = f32x16::ZERO;

                // Outer loop: bends the ray every SEGMENT_STEPS
                for _segment in 0..(MAX_ITERATONS / SEGMENT_STEPS) {
                    if active_mask.simd_eq(i32x16::ZERO).all() {
                        break;
                    }

                    let mut t_current = f32x16::ZERO;

                    let mut iterations = i32x16::splat(0);
                    for _step in 0..SEGMENT_STEPS {
                        let local_coord = voxel - IVec3Simd::from(grid_min.as_ivec3());

                        let indices = local_coord.x
                            + local_coord.y * i32x16::splat(VOLUME_DIM.x)
                            + local_coord.z * i32x16::splat(VOLUME_DIM.x * VOLUME_DIM.y);

                        let in_volume_bounds = local_coord.x.simd_ge(0)
                            & local_coord.x.simd_lt(VOLUME_DIM.x)
                            & local_coord.y.simd_ge(0)
                            & local_coord.y.simd_lt(VOLUME_DIM.y)
                            & local_coord.z.simd_ge(0)
                            & local_coord.z.simd_lt(VOLUME_DIM.z);

                        let sampled = if use_avx2 {
                            gather_u32x16::<true>(
                                &volume,
                                bytemuck::cast(indices),
                                bytemuck::cast(in_volume_bounds & active_mask),
                            )
                        } else {
                            gather_u32x16::<false>(
                                &volume,
                                bytemuck::cast(indices),
                                bytemuck::cast(in_volume_bounds & active_mask),
                            )
                        };

                        let hit_mask =
                            bytemuck::cast::<u32x16, i32x16>(sampled).simd_ne(0) & active_mask;

                        if hit_mask.any() {
                            hit_data = bytemuck::cast::<i32x16, u32x16>(hit_mask)
                                .select(sampled, hit_data);
                            // Stop advancing rays that hit a solid voxel
                            active_mask &= !hit_mask;
                        }

                        if active_mask.none() {
                            break;
                        }

                        let mask_x = t_max.x.simd_lt(t_max.y) & t_max.x.simd_lt(t_max.z);
                        let mask_y = !mask_x & t_max.y.simd_lt(t_max.z);
                        let mask_z = !mask_x & !mask_y;

                        let i_mask_x = bytemuck::cast::<f32x16, i32x16>(mask_x) & active_mask;
                        let i_mask_y = bytemuck::cast::<f32x16, i32x16>(mask_y) & active_mask;
                        let i_mask_z = bytemuck::cast::<f32x16, i32x16>(mask_z) & active_mask;

                        // Record the t-value of the plane we are crossing right now
                        let step_t = mask_x.select(t_max.x, mask_y.select(t_max.y, t_max.z));
                        t_current = (active_mask.simd_ne(i32x16::ZERO)).select(step_t, t_current);

                        last_step_x = active_mask.select(i_mask_x, last_step_x);
                        last_step_y = active_mask.select(i_mask_y, last_step_y);
                        last_step_z = active_mask.select(i_mask_z, last_step_z);

                        let half_edge = i32x16::splat(VOLUME_EDGE / 2);
                        let edge_mask = i32x16::splat(VOLUME_EDGE - 1);

                        voxel.x = i_mask_x.select(voxel.x + step.x, voxel.x);
                        voxel.x = voxel.x & edge_mask; // Modulo wrapping to [0; VOLUME_EDGE[
                        t_max.x = mask_x.select(t_max.x + t_delta.x, t_max.x);

                        voxel.y = i_mask_y.select(voxel.y + step.y, voxel.y);
                        t_max.y = mask_y.select(t_max.y + t_delta.y, t_max.y);

                        voxel.z = i_mask_z.select(voxel.z + step.z, voxel.z);
                        voxel.z = voxel.z & edge_mask; // Modulo wrapping to [0; VOLUME_EDGE[
                        t_max.z = mask_z.select(t_max.z + t_delta.z, t_max.z);

                        // Core reflection check (when y drops from 0 to -1)
                        let hit_core =
                            voxel.y.simd_lt(i32x16::splat(0)) & active_mask.simd_ne(i32x16::ZERO);

                        if hit_core.any() {
                            // Stay in layer 0, reverse vertical step direction (-1 -> +1)
                            voxel.y = hit_core.select(i32x16::splat(0), voxel.y);
                            step.y = hit_core.select(-step.y, step.y);

                            // Teleport X and Z to the opposite side of the planet
                            voxel.x = hit_core.select((voxel.x + half_edge) & edge_mask, voxel.x);
                            voxel.z = hit_core.select((voxel.z + half_edge) & edge_mask, voxel.z);

                            flipped ^= hit_core;
                        }

                        iterations = active_mask.simd_ne(0).select(iterations + 1, iterations);
                    }

                    // Advance exact floating-point position for active lanes
                    let is_active = active_mask.simd_ne(i32x16::ZERO);
                    pos.x = is_active.select(pos.x + dir.x * t_current, pos.x);
                    pos.y = is_active.select(pos.y + dir.y * t_current, pos.y);
                    pos.z = is_active.select(pos.z + dir.z * t_current, pos.z);
                    total_t += t_current;

                    let edge_f = f32x16::splat(VOLUME_EDGE as f32);
                    pos.x -= (pos.x / edge_f).floor() * edge_f;
                    pos.z -= (pos.z / edge_f).floor() * edge_f;

                    let crossed_core = pos.y.simd_lt(f32x16::ZERO);
                    pos.y = pos.y.abs();
                    dir.y = crossed_core.select(-dir.y, dir.y);

                    // Bend dir.y upward relative to the current hemisphere (+1 normal, -1 flipped)
                    let up_sign = flipped
                        .simd_ne(i32x16::ZERO)
                        .select(f32x16::splat(-1.0), f32x16::splat(1.0));
                    // Curvature scales with horizontal distance traveled (approx t_current)
                    dir.y += t_current * inv_planet_radius * up_sign;

                    dir.normalize();

                    step = dir.signum().fast_round_int();

                    t_delta = Vec3Simd::new(
                        dir.x
                            .simd_ne(0.0)
                            .select((1.0 / dir.x).abs(), f32x16::splat(1e30f32)),
                        dir.y
                            .simd_ne(0.0)
                            .select((1.0 / dir.y).abs(), f32x16::splat(1e30f32)),
                        dir.z
                            .simd_ne(0.0)
                            .select((1.0 / dir.z).abs(), f32x16::splat(1e30f32)),
                    );

                    t_max = Vec3Simd::new(
                        dir.x.is_sign_positive().select(
                            ((voxel.x + 1).round_float() - pos.x) * t_delta.x,
                            (pos.x - voxel.x.round_float()) * t_delta.x,
                        ),
                        dir.y.is_sign_positive().select(
                            ((voxel.y + 1).round_float() - pos.y) * t_delta.y,
                            (pos.y - voxel.y.round_float()) * t_delta.y,
                        ),
                        dir.z.is_sign_positive().select(
                            ((voxel.z + 1).round_float() - pos.z) * t_delta.z,
                            (pos.z - voxel.z.round_float()) * t_delta.z,
                        ),
                    );

                    t_max = t_max.max(f32x16::ZERO);
                }

                if to_dbg {
                    dbg!(flipped);
                }

                let hit_normal = Vec3Simd::new(
                    last_step_x.select(-step.x, i32x16::splat(0)).round_float(),
                    last_step_y.select(-step.y, i32x16::splat(0)).round_float(),
                    last_step_z.select(-step.z, i32x16::splat(0)).round_float(),
                );

                let hit_mask = hit_data.simd_ne(0);

                let hit_color_r: u32x16 = (hit_data & (255 << 16)) >> 16; // 0R00
                let hit_color_g: u32x16 = (hit_data & (255 << 08)) >> 08; // 00G0
                let hit_color_b: u32x16 = (hit_data & (255 << 00)) >> 00; // 000B

                let hit_color = Vec3Simd::new(
                    hit_color_r.cast_signed().round_float() / 255.0f32,
                    hit_color_g.cast_signed().round_float() / 255.0f32,
                    hit_color_b.cast_signed().round_float() / 255.0f32,
                );

                // let ambient = bg_color * f32x16::splat(0.3);
                let ambient = Vec3Simd::from(background_color * 1.0);

                let mut view_normal = hit_normal;
                view_normal.y = flipped.select(-view_normal.y, view_normal.y);
                let diffuse: Vec3Simd = view_normal
                    .dot(Vec3Simd::from(light_dir))
                    .max(f32x16::splat(0.0))
                    * Vec3Simd::from(light_color);

                color = Vec3Simd::select_scalar(
                    bytemuck::cast(hit_mask),
                    (ambient + diffuse) * hit_color,
                    color,
                );

                // dbg!(diffuse, color);

                // if heat_overlay {
                //     let heat_color = Vec3Simd::new(
                //         iterations.round_float() / 100 as f32,
                //         f32x16::ZERO,
                //         f32x16::ZERO,
                //     );

                //     // Alpha blend "heat" (number of iterations per ray) with background
                //     let alpha = 0.3f32;
                //     let blend_color =
                //         f32x16::splat(alpha) * heat_color + (1.0 - f32x16::splat(alpha)) * color;
                //     color = Vec3Simd::select_scalar(bytemuck::cast(hit_mask), blend_color, color);
                // }

                let color_r_int: u32x16 = bytemuck::cast((color.x * 255.0f32).fast_round_int());
                let color_g_int: u32x16 = bytemuck::cast((color.y * 255.0f32).fast_round_int());
                let color_b_int: u32x16 = bytemuck::cast((color.z * 255.0f32).fast_round_int());

                // Encode rgb color to single u32 (0RGB format)
                let color: u32x16 = (color_r_int << 16) | (color_g_int << 8) | color_b_int;

                let color_array: [u32; 16] = color.into();

                for i in 0..4 {
                    let dst_index = (chunk_y * 4 + i) * WIDTH + chunk_x * 4;
                    let src_index = i * 4;
                    buffer[dst_index..(dst_index + 4)]
                        .copy_from_slice(&color_array[src_index..(src_index + 4)]);
                }
            }
        }

        // Exponential Moving Average frame time
        average_frame_time +=
            (frame_start.elapsed().unwrap().as_millis() as f64 - average_frame_time) as f64 * 0.03;

        window.update_with_buffer(&buffer, WIDTH, HEIGHT).unwrap();

        if time_since_last_metrics.elapsed().unwrap().as_millis() >= 1000 {
            println!(
                "fps: {:>3}, frame: {:.3}ms",
                window.get_fps(),
                average_frame_time
            );
            time_since_last_metrics = SystemTime::now();
        }

        // break;
    }
}
