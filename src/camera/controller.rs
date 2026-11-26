use std::time::Duration;

use glam::Vec3;
use minifb::{Key, MouseButton, MouseMode, Window};

use crate::camera::Camera;

const MOUSE_SENSITIVITY: f32 = 0.02;
const NORMAL_SPEED: f32 = 8.0;
const FAST_SPEED: f32 = 50.0;
const MAX_PITCH: f32 = 1.5533;

#[derive(Default)]
pub struct CameraController {
    pressed_keys: Vec<Key>,
    mouse_delta: (f32, f32),
    last_mouse_pos: (f32, f32),
}

impl CameraController {
    pub fn process_inputs(&mut self, window: &Window) {
        self.pressed_keys.append(&mut window.get_keys());

        if let Some(pos) = window.get_mouse_pos(MouseMode::Pass) {
            if window.get_mouse_down(MouseButton::Left) {
                self.mouse_delta = (self.last_mouse_pos.0 - pos.0, self.last_mouse_pos.1 - pos.1);
                self.last_mouse_pos = pos;
            } else {
                self.mouse_delta = (0.0, 0.0);
                self.last_mouse_pos = pos;
            }
        }
    }

    pub fn clear_inputs(&mut self) {
        self.pressed_keys.clear();
        self.mouse_delta = (0.0, 0.0);
    }

    pub fn update(&mut self, camera: &mut Camera, dt: Duration) {
        let (mouse_x, mouse_y) = self.mouse_delta;
        camera.yaw -= mouse_x as f32 * MOUSE_SENSITIVITY;
        camera.pitch =
            (camera.pitch + mouse_y as f32 * MOUSE_SENSITIVITY).clamp(-MAX_PITCH, MAX_PITCH);

        // Cancel out up and down direction when moving forward/backward
        let mut forward = camera.forward();
        forward.y = 0.0;
        forward = forward.normalize();

        let right = forward.cross(Vec3::Y).normalize();
        let mut movement = Vec3::ZERO;
        if self.pressed_keys.contains(&Key::W) {
            movement += forward;
        }
        if self.pressed_keys.contains(&Key::S) {
            movement -= forward;
        }
        if self.pressed_keys.contains(&Key::D) {
            movement += right;
        }
        if self.pressed_keys.contains(&Key::A) {
            movement -= right;
        }
        if self.pressed_keys.contains(&Key::Space) {
            movement += Vec3::Y;
        }
        if self.pressed_keys.contains(&Key::LeftCtrl) {
            movement -= Vec3::Y;
        }

        if movement != Vec3::ZERO {
            let speed = if self.pressed_keys.contains(&Key::LeftShift) {
                FAST_SPEED
            } else {
                NORMAL_SPEED
            };
            camera.position += movement.normalize() * speed * dt.as_secs_f32();
        }
    }
}
