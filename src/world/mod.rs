use glam::{Vec3, vec3};
use wide::{f32x16, i32x16, u32x16};

use crate::vec3simd::{IVec3Simd, Vec3Simd, gather_u32x16};

pub const MAX_ITERATONS: usize = 200;

const VOXEL_SIZE: f32 = 1.0;
const INV_VOXEL_SIZE: f32 = 1.0 / VOXEL_SIZE;

const VOLUME_EDGE: i32 = 32;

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

pub struct World {
    #[allow(unused)]
    volume_center: Vec3,
    volume_min: Vec3,
    volume_max: Vec3,
    volume: [u32; VOLUME_EDGE.pow(3) as usize],
}

impl World {
    pub fn new() -> World {
        let volume_center = vec3(0.0, 0.0, 0.0);
        let volume_min = volume_center - (VOLUME_EDGE / 2) as f32 * VOXEL_SIZE;
        let volume_max = volume_center + (VOLUME_EDGE / 2) as f32 * VOXEL_SIZE;
        let mut volume: [u32; VOLUME_EDGE.pow(3) as usize] = [0; VOLUME_EDGE.pow(3) as usize]; // 4x4x4 volume
        for i in 0..VOLUME_EDGE {
            for j in 0..VOLUME_EDGE {
                for k in 0..VOLUME_EDGE {
                    let local_coord = Vec3::new(i as f32, j as f32, k as f32) + 0.5;
                    let centered_coord = local_coord - (VOLUME_EDGE / 2) as f32;
                    if centered_coord.length() >= VOLUME_EDGE as f32 * 0.65 {
                        let color = vec3(
                            i as f32 / VOLUME_EDGE as f32,
                            j as f32 / VOLUME_EDGE as f32,
                            k as f32 / VOLUME_EDGE as f32,
                        )
                        .clamp(Vec3::splat(0.1), Vec3::splat(1.0));
                        let color_r = ((color.x * 255.0f32) as u32) << 16; // 0R00
                        let color_g = ((color.y * 255.0f32) as u32) << 08; // 00G0
                        let color_b = ((color.z * 255.0f32) as u32) << 00; // 000B
                        let color_u32 = color_r | color_g | color_b; // 0RGB
                        volume[(i * VOLUME_EDGE.pow(2) + j * VOLUME_EDGE + k) as usize] = color_u32;
                    }
                }
            }
        }

        World {
            volume_center,
            volume_min,
            volume_max,
            volume,
        }
    }

    pub fn trace(
        &self,
        ray_origin: Vec3Simd,
        ray_direction: Vec3Simd,
    ) -> (u32x16, u32x16, Vec3Simd, i32x16) {
        let use_avx2: bool = std::is_x86_feature_detected!("avx2");

        let inv_ray_direction = f32x16::splat(1.0) / ray_direction;

        // Volume
        let (tmin, tmax, tnear) = hit_aabb(
            Vec3Simd::from(self.volume_min),
            Vec3Simd::from(self.volume_max),
            ray_origin,
            inv_ray_direction,
        );

        let mut last_step_x =
            bytemuck::cast::<f32x16, i32x16>(tnear.x.simd_ge(tnear.y) & tnear.x.simd_ge(tnear.z));
        let mut last_step_y =
            !last_step_x & bytemuck::cast::<f32x16, i32x16>(tnear.y.simd_ge(tnear.z));
        let mut last_step_z = !last_step_x & !last_step_y;

        let grid_origin = ray_origin * f32x16::splat(INV_VOXEL_SIZE);
        let grid_min = (self.volume_min * INV_VOXEL_SIZE).round();

        let mut voxel = IVec3Simd::from(grid_origin.floor().fast_trunc_int());

        let step = ray_direction.signum().fast_round_int();

        let t_delta = Vec3Simd::new(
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

        let mut active_mask =
            bytemuck::cast::<f32x16, i32x16>(tmin.simd_le(tmax) & tmax.is_sign_positive());
        // let mut active_mask = i32x16::splat(-1);
        let mut hit_data = u32x16::splat(0);

        let mut i = 0;
        let mut iterations = i32x16::splat(0);
        while i < MAX_ITERATONS {
            let local_coord = voxel - IVec3Simd::from(grid_min.as_ivec3());

            let indices = local_coord.x
                + local_coord.y * i32x16::splat(VOLUME_EDGE)
                + local_coord.z * i32x16::splat(VOLUME_EDGE.pow(2));

            let in_volume_bounds = local_coord.x.simd_ge(0)
                & local_coord.x.simd_lt(VOLUME_EDGE)
                & local_coord.y.simd_ge(0)
                & local_coord.y.simd_lt(VOLUME_EDGE)
                & local_coord.z.simd_ge(0)
                & local_coord.z.simd_lt(VOLUME_EDGE);

            let sampled = if use_avx2 {
                gather_u32x16::<true>(
                    &self.volume,
                    bytemuck::cast(indices),
                    bytemuck::cast(in_volume_bounds & active_mask),
                )
            } else {
                gather_u32x16::<false>(
                    &self.volume,
                    bytemuck::cast(indices),
                    bytemuck::cast(in_volume_bounds & active_mask),
                )
            };

            let hit_mask = bytemuck::cast::<u32x16, i32x16>(sampled).simd_ne(0) & active_mask;

            if hit_mask.any() {
                hit_data = bytemuck::cast::<i32x16, u32x16>(hit_mask).select(sampled, hit_data);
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

            last_step_x = active_mask.select(i_mask_x, last_step_x);
            last_step_y = active_mask.select(i_mask_y, last_step_y);
            last_step_z = active_mask.select(i_mask_z, last_step_z);

            voxel.x = i_mask_x.select(voxel.x + step.x, voxel.x);
            t_max.x = mask_x.select(t_max.x + t_delta.x, t_max.x);

            voxel.y = i_mask_y.select(voxel.y + step.y, voxel.y);
            t_max.y = mask_y.select(t_max.y + t_delta.y, t_max.y);

            voxel.z = i_mask_z.select(voxel.z + step.z, voxel.z);
            t_max.z = mask_z.select(t_max.z + t_delta.z, t_max.z);

            i += 1;
            iterations = active_mask.simd_ne(0).select(iterations + 1, iterations);
        }

        let hit_normal = Vec3Simd::new(
            last_step_x.select(-step.x, i32x16::splat(0)).round_float(),
            last_step_y.select(-step.y, i32x16::splat(0)).round_float(),
            last_step_z.select(-step.z, i32x16::splat(0)).round_float(),
        );

        let hit_mask = hit_data.simd_ne(0);

        (hit_mask, hit_data, hit_normal, iterations)
    }
}
