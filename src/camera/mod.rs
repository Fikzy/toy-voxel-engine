pub mod controller;

use glam::{USizeVec2, Vec3};

const WORLD_UP: Vec3 = Vec3::Y;

pub struct Camera {
    pub position: Vec3,
    fov: f32,
    yaw: f32,
    pitch: f32,
}

impl Camera {
    pub fn new(position: Vec3, fov: f32) -> Camera {
        Self {
            position,
            fov,
            yaw: 0.0,
            pitch: 0.0,
        }
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        )
        .normalize()
    }

    pub fn projection(&self, screen_size: USizeVec2) -> (Vec3, Vec3, Vec3) {
        let forward = self.forward();
        let right = forward.cross(WORLD_UP).normalize();
        let up = right.cross(forward).normalize();

        let aspect_ratio = screen_size.x as f32 / screen_size.y as f32;

        let viewport_height = 2.0 * (self.fov * 0.5).tan();
        let viewport_width = viewport_height * aspect_ratio;
        let focal_length = 1.0;

        let viewport_u = right * viewport_width;
        let viewport_v = up * -viewport_height;

        let pixel_delta_u = viewport_u / screen_size.x as f32;
        let pixel_delta_v = viewport_v / screen_size.y as f32;

        let viewport_upper_left =
            self.position + forward * focal_length - viewport_u * 0.5 - viewport_v * 0.5;

        let pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);

        (pixel_delta_u, pixel_delta_v, pixel00_loc)
    }
}
