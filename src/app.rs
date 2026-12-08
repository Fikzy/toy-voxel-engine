use std::time::{Instant, SystemTime};

use glam::{Vec3, usizevec2, vec3};
use minifb::{Key, KeyRepeat, Scale, ScaleMode, Window, WindowOptions};
use wide::{f32x16, i32x16, u32x16};

use crate::camera::Camera;
use crate::camera::controller::CameraController;
use crate::vec3simd::Vec3Simd;
use crate::world::{MAX_ITERATONS, World};

const WIDTH: usize = 320;
const HEIGHT: usize = 180;
const SCALE: Scale = Scale::X4;

pub fn main() {
    let mut buffer = vec![0u32; WIDTH * HEIGHT];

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

    let mut last_frame = Instant::now();

    let mut time_since_last_metrics = SystemTime::now();
    let mut average_frame_time = 0.0f64;

    let mut heat_overlay = false;

    let mut camera_controller = CameraController::default();
    let mut camera = Camera::new(Vec3::ZERO, 75.0_f32.to_radians());

    let background_color = vec3(0.5, 0.7, 1.0);

    let light_dir = vec3(-1.0, 1.0, -1.0).normalize();
    let light_color = vec3(1.0, 1.0, 1.0);

    let world = World::new();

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

        camera_controller.process_inputs(&window);

        let now = Instant::now();
        camera_controller.update(&mut camera, now - last_frame);
        last_frame = now;

        let (camera_pixel_delta_u, camera_pixel_delta_v, camera_pixel00_loc) =
            camera.projection(usizevec2(WIDTH, HEIGHT));

        camera_controller.clear_inputs();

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

                let _to_dbg = patches_to_dbg.contains(&(chunk_x, chunk_y));

                let pixel_center = Vec3Simd::from(camera_pixel00_loc)
                    + x_f32 * Vec3Simd::from(camera_pixel_delta_u)
                    + y_f32 * Vec3Simd::from(camera_pixel_delta_v);

                let ray_direction = (pixel_center - Vec3Simd::from(camera.position)).normalize();

                let grad = 0.5 * ray_direction.y + 1.0;

                let bg_color = (1.0 - grad) * 1.0 + grad * Vec3Simd::from(background_color);
                let mut color = bg_color;

                // Trace
                let (hit_mask, hit_data, hit_normal, iterations) =
                    world.trace(Vec3Simd::from(camera.position), ray_direction);

                let hit_color_r: u32x16 = (hit_data & (255 << 16)) >> 16; // 0R00
                let hit_color_g: u32x16 = (hit_data & (255 << 08)) >> 08; // 00G0
                let hit_color_b: u32x16 = (hit_data & (255 << 00)) >> 00; // 000B

                let hit_color = Vec3Simd::new(
                    hit_color_r.cast_signed().round_float() / 255.0f32,
                    hit_color_g.cast_signed().round_float() / 255.0f32,
                    hit_color_b.cast_signed().round_float() / 255.0f32,
                );

                // let ambient = bg_color * f32x16::splat(0.3);
                let ambient = Vec3Simd::from(background_color * 0.3);

                let diffuse = hit_normal
                    .dot(Vec3Simd::from(light_dir))
                    .max(f32x16::splat(0.0))
                    * Vec3Simd::from(light_color);

                color = Vec3Simd::select_scalar(
                    bytemuck::cast(hit_mask),
                    (ambient + diffuse) * hit_color,
                    color,
                );

                if heat_overlay {
                    let heat_color = Vec3Simd::new(
                        iterations.round_float() / MAX_ITERATONS as f32,
                        f32x16::ZERO,
                        f32x16::ZERO,
                    );

                    color = Vec3Simd::select_scalar(bytemuck::cast(hit_mask), heat_color, color);
                }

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
