//! Geometry the frame builds on the CPU each time it draws: the breaking cracks (`cracks`), the sun,
//! moon and stars (`celestial_geometry`), the first-person hand and arm (`hand_geometry`,
//! `first_person_arm`) and the rain and snow around the camera (`weather_geometry`).
use super::*;
use horizon_client::breaking::CrackSprite;

impl Game<'_> {
    /// The cracks to draw and their stage sprites: our own mining and the other players'
    /// (`renderBlockDestroyAnimation`: within 32 blocks of the camera, the furthest progress on
    /// each block).
    pub(in crate::game) fn cracks(&self, camera: glam::DVec3) -> Vec<([i32; 3], CrackSprite)> {
        if self.mining.is_none() && self.destroying.is_empty() {
            return Vec::new();
        }
        // Only a renderer drawing the transparency path draws a translucent crack with its set.
        let transparent = self
            .renderer
            .as_ref()
            .is_some_and(|r| r.translucent_cracks_transparent());
        let mut stages: Vec<([i32; 3], u32)> = Vec::new();
        let mut add = |pos: [i32; 3], stage: u32| match stages.iter_mut().find(|c| c.0 == pos) {
            Some(c) => c.1 = c.1.max(stage),
            None => stages.push((pos, stage)),
        };
        if let Some(m) = &self.mining
            && let Some(stage) = m.stage()
        {
            add(m.pos, u32::from(stage));
        }
        // Every crack in the map is drawn: `ClientLevel.removeBlockBreakingProgress`'s
        // every-20-ticks sweep is the only expiry, so a crack past 400 ticks
        // stays drawn until the sweep drops it. No age filter here.
        for (pos, stage, _at) in self.destroying.values() {
            add(*pos, u32::from(*stage));
        }
        stages
            .into_iter()
            .filter(|(pos, _)| {
                let d = glam::DVec3::new(f64::from(pos[0]), f64::from(pos[1]), f64::from(pos[2]))
                    + 0.5
                    - camera;
                d.length_squared() <= 1024.0
            })
            .filter(|(pos, _)| {
                let state = self.world.block(pos[0], pos[1], pos[2]);
                self.res.facts().get(state).destroy_overlay
            })
            .filter_map(|(pos, stage)| {
                Some((
                    pos,
                    crack_sprite(&self.gui.atlas.sprites, stage, transparent)?,
                ))
            })
            .collect()
    }
    /// SkyRenderer.renderSunMoonAndStars: bodies on a frame rotated Y -90 then X by angle.
    /// Returns the sun and moon quads, and the stars' frame and brightness
    /// (the renderer keeps their geometry, built once). The bodies fade with
    /// the rain (`rainBrightness = 1 - rainLevel`, their colour's alpha).
    pub(super) fn celestial_geometry(
        &self,
        sky: &horizon_client::environment::Sky,
        rain: f32,
    ) -> (Vec<Vertex>, Option<(glam::Mat4, f32)>) {
        const MOON_PHASES: [&str; 8] = [
            "environment/celestial/moon/full_moon",
            "environment/celestial/moon/waning_gibbous",
            "environment/celestial/moon/third_quarter",
            "environment/celestial/moon/waning_crescent",
            "environment/celestial/moon/new_moon",
            "environment/celestial/moon/waxing_crescent",
            "environment/celestial/moon/first_quarter",
            "environment/celestial/moon/waxing_gibbous",
        ];
        let body_color =
            0x00FF_FFFF | (((1.0 - rain).clamp(0.0, 1.0) * 255.0).round() as u32) << 24;
        let mut out = Vec::with_capacity(8);
        let atlas = &self.gui.atlas;
        let frame = |angle: f32| {
            glam::Mat4::from_rotation_y((-90.0f32).to_radians())
                * glam::Mat4::from_rotation_x(angle.to_radians())
        };
        let mut body = |name: &str, angle: f32, size: f32, moon: bool| {
            let Some(r) = atlas.sprites.get(name).copied() else {
                return;
            };
            // How brightly HDR output lets the body shine (mesher::hdr_tier):
            // the moon at the low tier, not the sun's.
            let tier = if moon {
                horizon_client::mesher::LOW
            } else {
                horizon_client::mesher::VERY_BRIGHT
            };
            let m = frame(angle);
            let corners = [(-size, -size), (size, -size), (size, size), (-size, size)];
            // buildCelestialQuad (sun) vs buildMoonPhases: the moon's UVs run
            // the other way round.
            let uv = if moon {
                [[r.u1, r.v1], [r.u0, r.v1], [r.u0, r.v0], [r.u1, r.v0]]
            } else {
                [[r.u0, r.v0], [r.u1, r.v0], [r.u1, r.v1], [r.u0, r.v1]]
            };
            for ((x, z), uv) in corners.iter().zip(uv) {
                let p = m.transform_point3(glam::Vec3::new(*x, 100.0, *z));
                out.push(Vertex {
                    normal: [0; 4],
                    pos: p.to_array(),
                    uv,
                    layer: 2 | u32::from(tier) << 16,
                    color: body_color,
                    light: 0,

                    glint_uv: [0.0, 0.0],
                });
            }
        };
        body("environment/celestial/sun", sky.sun_angle, 30.0, false);
        body(
            MOON_PHASES[sky.moon_phase as usize],
            sky.moon_angle,
            20.0,
            true,
        );
        // SkyRenderer.renderStars: the static star buffer on the same frame.
        let stars =
            (sky.star_brightness > 0.0).then(|| (frame(sky.star_angle), sky.star_brightness));
        (out, stars)
    }
    /// The atlas entry and model width that the first-person arms use, including
    /// the fallback when the player's skin has not reached the atlas.
    fn first_person_arm_skin(&self) -> Option<(&str, &horizon_client::hud::Rect, bool)> {
        let model = self.player_model.as_ref();
        let slim = model.is_some_and(|m| m.slim);
        let sprites = &self.gui.atlas.sprites;
        let (sprite, rect) = model
            .and_then(|m| m.skin.as_deref())
            .and_then(|skin| sprites.get_key_value(skin))
            .or_else(|| {
                if slim {
                    sprites.get_key_value("entity/player/slim/alex")
                } else {
                    sprites.get_key_value("entity/player/wide/steve")
                }
            })
            .or_else(|| sprites.get_key_value("entity/player/wide/steve"))?;
        Some((sprite.as_str(), rect, slim))
    }

    pub(in crate::game) fn local_player_arm_skin(&self) -> Option<(&str, bool)> {
        if !self.native_window() || self.player.is_none() {
            return None;
        }
        self.first_person_arm_skin()
            .map(|(sprite, _, slim)| (sprite, slim))
    }

    /// `renderPlayerHand` (`AvatarRenderer.renderHand`): the player's own
    /// `left` or right arm with its skin at pose `m`, in its rest pose
    /// turned 0.1 radians outwards. Mods are asked first (`RenderArmEvent`)
    /// and may draw at `m` or leave the arm out.
    pub(super) fn first_person_arm(
        &self,
        left: bool,
        m: glam::Mat4,
        light: u32,
        partial: f32,
        out: &mut Vec<Vertex>,
    ) {
        let z_rot = if left { -0.1 } else { 0.1 };
        self.first_person_arm_with_z_rot(left, m, z_rot, false, light, partial, out);
    }
    /// Renders the player's own `left` or right Minecraft skin arm (including its 2nd-layer sleeve)
    /// with an explicit internal `z_rot` in radians.
    ///
    /// When `center_local` is `true` (used by `StudioFirstPersonMode::AdaptMinecraftHands`), the
    /// arm's torso offset (`±5/16, +2/16, 0`) is removed and the arm mesh is centered around its own
    /// geometric midpoint `(0, 0, 0)` before applying `z_rot` and `m`, so both wide and slim arms
    /// span `X ∈ [-0.125, +0.125]` (slim `±0.09375`), `Y ∈ [-0.375, +0.375]` (shoulder at `-0.375`,
    /// fist/wrist at `+0.375`), `Z ∈ [-0.125, +0.125]` (palm/front at `-0.125`, back at `+0.125`).
    pub(super) fn first_person_arm_with_z_rot(
        &self,
        left: bool,
        m: glam::Mat4,
        z_rot: f32,
        center_local: bool,
        light: u32,
        partial: f32,
        out: &mut Vec<Vertex>,
    ) {
        if !center_local && mod_api::__private::listened(mod_api::HookId::RenderArm) {
            let eye = self.eye_position().unwrap_or_default();
            let mut draw = BlockEntityDraw::posed(
                partial,
                self.world.game_time,
                light,
                eye.map(|c| c.floor() as i32),
                m,
                horizon_client::block_entity_render::diffuse_lights(self.dim == Dim::Nether),
                std::mem::take(out),
            )
            .animated(self.animation_time());
            let mut canceled = false;
            self.native_render_arm(
                self.own_uuid(),
                self.own_entity_id(),
                left,
                &mut draw,
                &mut canceled,
            );
            *out = draw.into_vertices();
            if canceled {
                return;
            }
        }
        let Some((_, r, slim)) = self.first_person_arm_skin() else {
            return;
        };
        let Some(arm) = self.res.player_arm(slim, left).as_ref() else {
            return;
        };
        if center_local {
            // Wide arms span x in [-3..1] (right) or [-1..3] (left), slim in [-2..1] / [-1..2];
            // all arms span y in [-2..10] (center +4) and z in [-2..2] (center 0).
            let x_center = match (left, slim) {
                (false, false) => 1.0,
                (false, true) => 0.5,
                (true, false) => -1.0,
                (true, true) => -0.5,
            };
            let centered_m = m
                * glam::Mat4::from_rotation_z(z_rot)
                * glam::Mat4::from_translation(glam::Vec3::new(x_center, -4.0, 0.0) / 16.0);
            let pose = |p: &horizon_client::mobs::Part| {
                let mut pose = p.pose;
                if p.name == arm.name {
                    pose[0] = 0.0;
                    pose[1] = 0.0;
                    pose[2] = 0.0;
                }
                pose[3] = 0.0;
                pose[4] = 0.0;
                pose[5] = 0.0;
                pose
            };
            horizon_client::mobs::render_model(
                arm,
                centered_m,
                &pose,
                [r.u0, r.v0, r.u1, r.v1],
                light,
                0,
                out,
            );
        } else {
            let pose = |p: &horizon_client::mobs::Part| {
                let mut pose = p.pose;
                pose[3] = 0.0;
                pose[4] = 0.0;
                pose[5] = if p.name == arm.name { z_rot } else { 0.0 };
                pose
            };
            horizon_client::mobs::render_model(
                arm,
                m,
                &pose,
                [r.u0, r.v0, r.u1, r.v1],
                light,
                0,
                out,
            );
        }
    }
    /// FirstPersonHandsAndItemsRenderer: the right arm or the held items of
    /// both hands in view space, converted to camera-relative world space,
    /// and where the arm and each item start, with the `currentRenderedItemId`
    /// a shader pack reads for them.
    pub(super) fn hand_geometry(&mut self, alpha: f64) -> (Vec<Vertex>, Vec<(u32, i32)>) {
        let mut out = Vec::new();
        let mut runs = Vec::new();
        if self
            .studio_inject
            .camera_override
            .as_ref()
            .is_some_and(|ov| ov.hide_hand)
        {
            return (out, runs);
        }
        // F1 hides both; a native HUD mode may keep the hands visible. The
        // replay player's hands remain visible in first person; freecam has
        // no player-view hand.
        if !fov::studio_draws_hand(
            self.studio.flying(),
            self.ui.hands_drawn(
                self.spectator(),
                self.sleeping.is_some(),
                self.camera_type.is_first_person(),
                self.player
                    .as_ref()
                    .is_some_and(|p| !p.health.dead_or_dying()),
                self.screen == Screen::Dead,
            ),
        ) {
            return (out, runs);
        }
        let a = alpha as f32;
        match &self.studio_inject.first_person_mode {
            crate::studio_host::StudioFirstPersonMode::HideVanilla => {
                return (out, runs);
            }
            crate::studio_host::StudioFirstPersonMode::AdaptMinecraftHands {
                left_arm,
                right_arm,
                extra_hand_verts,
                extra_hand_additive_verts,
                bob_scale,
            } => {
                let sway_scale = if bob_scale.is_finite() {
                    bob_scale.clamp(0.0, 1.5)
                } else {
                    1.0
                };
                let (cam_yaw, cam_pitch) = self
                    .studio_inject
                    .camera_override
                    .as_ref()
                    .map_or((self.view.y_rot, self.view.x_rot), |ov| (ov.yaw, ov.pitch));
                let [sway_x, sway_y] = self.sway.rotation(a, cam_pitch, cam_yaw);
                let to_world = horizon_client::camera::view_matrix(cam_yaw, cam_pitch).inverse()
                    * glam::Mat4::from_rotation_x((sway_x * sway_scale).to_radians())
                    * glam::Mat4::from_rotation_y((sway_y * sway_scale).to_radians());
                let eye = self.eye_position().unwrap_or_default();
                let light = self.world.light(
                    eye[0].floor() as i32,
                    eye[1].floor() as i32,
                    eye[2].floor() as i32,
                );
                let sky_level = u32::from(light >> 4);
                let mut block_level = u32::from(light & 15);
                if self.studio_inject.spotlight.is_some() {
                    // Gently illuminate the player's own hands & held viewmodel when the
                    // flashlight spotlight is active so they remain readable in dark rooms.
                    block_level = block_level.max(10);
                }
                let adapted_packed = (sky_level * 16) | ((block_level * 16) << 8);
                let arm_matrix =
                    |pose: &crate::studio_host::StudioFirstPersonArmPose| -> glam::Mat4 {
                        let [tx, ty, tz] = pose.translation;
                        let [rx, ry, rz] = pose.rotation_deg;
                        let [sx, sy, sz] = pose.scale;
                        let t = glam::Vec3::new(
                            if tx.is_finite() { tx } else { 0.0 },
                            if ty.is_finite() { ty } else { 0.0 },
                            if tz.is_finite() { tz } else { 0.0 },
                        );
                        let rot = glam::Mat4::from_euler(
                            glam::EulerRot::YXZ,
                            if ry.is_finite() { ry.to_radians() } else { 0.0 },
                            if rx.is_finite() { rx.to_radians() } else { 0.0 },
                            if rz.is_finite() { rz.to_radians() } else { 0.0 },
                        );
                        let s = glam::Vec3::new(
                            if sx.is_finite() && sx.abs() > 1e-4 {
                                sx
                            } else {
                                1.0
                            },
                            if sy.is_finite() && sy.abs() > 1e-4 {
                                sy
                            } else {
                                1.0
                            },
                            if sz.is_finite() && sz.abs() > 1e-4 {
                                sz
                            } else {
                                1.0
                            },
                        );
                        to_world * glam::Mat4::from_translation(t) * rot * glam::Mat4::from_scale(s)
                    };
                if !self.own_invisible() {
                    for (left, arm_pose) in [(true, left_arm.as_ref()), (false, right_arm.as_ref())]
                    {
                        if let Some(pose) = arm_pose
                            && pose.visible
                        {
                            runs.push((out.len() as u32, 0));
                            let m = arm_matrix(pose);
                            let z_rot = if pose.z_rot_rad.is_finite() {
                                pose.z_rot_rad
                            } else if left {
                                -0.1
                            } else {
                                0.1
                            };
                            self.first_person_arm_with_z_rot(
                                left,
                                m,
                                z_rot,
                                true,
                                adapted_packed,
                                a,
                                &mut out,
                            );
                        }
                    }
                }
                if !extra_hand_verts.is_empty() {
                    runs.push((out.len() as u32, 0));
                    out.reserve(extra_hand_verts.len());
                    for v in extra_hand_verts {
                        let mut tv = *v;
                        tv.pos = to_world
                            .transform_point3(glam::Vec3::from_array(v.pos))
                            .to_array();
                        if v.normal[0] != 0 || v.normal[1] != 0 || v.normal[2] != 0 {
                            let n = glam::Vec3::new(
                                f32::from(v.normal[0]) / 127.0,
                                f32::from(v.normal[1]) / 127.0,
                                f32::from(v.normal[2]) / 127.0,
                            );
                            let tn = to_world.transform_vector3(n).normalize_or_zero();
                            tv.normal = [
                                (tn.x.clamp(-1.0, 1.0) * 127.0) as i8,
                                (tn.y.clamp(-1.0, 1.0) * 127.0) as i8,
                                (tn.z.clamp(-1.0, 1.0) * 127.0) as i8,
                                v.normal[3],
                            ];
                        }
                        if tv.light == 0 {
                            tv.light = adapted_packed;
                        }
                        out.push(tv);
                    }
                }
                if !extra_hand_additive_verts.is_empty() {
                    // Render emissive viewmodel lenses directly inside the depth-cleared `hand`
                    // pass with unlit full-bright overlay (`2`) so they share the exact
                    // `hand_fov_degrees` projection and never detach or clip into nearby walls.
                    runs.push((out.len() as u32, 0));
                    out.reserve(extra_hand_additive_verts.len());
                    for v in extra_hand_additive_verts {
                        let mut tv = *v;
                        tv.pos = to_world
                            .transform_point3(glam::Vec3::from_array(v.pos))
                            .to_array();
                        tv.normal = [0; 4];
                        tv.light = (15 << 4) | ((15 << 4) << 8);
                        tv.layer = (v.layer & !0xFFFF) | 2;
                        out.push(tv);
                    }
                }
                for vertex in &mut out {
                    vertex.layer &= !horizon_client::gfx::OIT_ENTITY;
                }
                return (out, runs);
            }
            crate::studio_host::StudioFirstPersonMode::Vanilla => {}
        }
        let interpolated_pitch = self.player_model.as_ref().map_or(self.pitch, |model| {
            model.previous_head_pitch + a * (self.pitch - model.previous_head_pitch)
        });
        // FirstPersonHandsAndItemsRenderer: the swing goes to the hand that
        // swings; each hand has its inverse arm height (the swap scale is 1
        // for every item but spears).
        let swing = self.swing.animation(a);
        let attacks = Hand::BOTH.map(|h| {
            if self.swing.attack_hand() == h {
                swing
            } else {
                0.0
            }
        });
        let heights = self.heights.interpolated(a);
        // The hand sway: both hands turn by a tenth of the bobs' lag.
        let to_world = self.sway.to_world(a, &self.view);
        let eye = self.eye_position().unwrap_or_default();
        let light = self.world.light(
            eye[0].floor() as i32,
            eye[1].floor() as i32,
            eye[2].floor() as i32,
        );
        let packed = (u32::from(light >> 4) * 16) | ((u32::from(light & 15) * 16) << 8);
        let shown = self.hands_shown();
        let used_hand = self.used_hand();
        let spinning = self
            .player
            .as_ref()
            .is_some_and(|p| p.auto_spin_attack_ticks > 0);
        let items = self.visible_hand_items();
        let off_hand_empty = items[1].is_none();
        // Combat feel Legacy: a sword is held up while use is held, as 1.8.9's block looked.
        // Only the picture changes: the clicks and what they send stay 26.3's.
        let legacy_block = self.pvp_legacy_look()
            && self.right
            && self.screen == Screen::Playing
            && items[0]
                .as_ref()
                .is_some_and(|s| s.item.ends_with("_sword"))
            && match used_hand {
                None => true,
                Some(Hand::Off) => items[1]
                    .as_ref()
                    .is_some_and(|s| &*s.item == "minecraft:shield"),
                Some(Hand::Main) => false,
            };
        for (i, (hand, item)) in Hand::BOTH.into_iter().zip(items).enumerate() {
            if !shown[i] {
                continue;
            }
            let scale = item.as_ref().map_or(1.0, |stack| {
                self.pack
                    .item_renderer
                    .models
                    .swap_animation_scale(&horizon_client::item_render::stack_view_shared(stack))
            });
            let attack = attacks[i];
            let inverse_height =
                horizon_client::first_person::equip_displacement(heights[i], scale);
            let snapshot = if mod_api::__private::listened(mod_api::HookId::RenderHand) {
                item.as_ref()
                    .filter(|stack| stack.count > 0)
                    .try_into_api()
                    .ok()
            } else {
                None
            };
            let mut render = mod_api::HandRender {
                player: self.own_uuid(),
                player_entity_id: self.own_entity_id(),
                hand,
                stack: snapshot.as_ref().and_then(Option::as_ref),
                partial: a,
                interpolated_pitch,
                swing: attack,
                equip: inverse_height,
                // LightCoordsUtil.pack(block, sky), as RenderHandEvent
                // gives it, not the vertex's encoding.
                packed_light: u32::from(light & 15) << 4 | u32::from(light >> 4) << 20,
                translation: [0.0; 3],
                rotation: [0.0; 3],
                scale: 1.0,
            };
            // RenderHandEvent: the mods pose the hand, draw in it or leave vanilla's out.
            if snapshot.is_some()
                && self.render_hand_cancelled(&mut render, to_world, packed, &mut out, &mut runs)
            {
                continue;
            }
            // No mod moved the hand (always so without one): no matrices to build.
            let [x, y, z] = render.translation;
            let [pitch, yaw, roll] = render.rotation;
            let pose = [x, y, z, pitch, yaw, roll, render.scale];
            let to_world = if pose == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] {
                to_world
            } else {
                to_world * native_hooks::hand_pose_matrix(pose)
            };
            // The main hand on its arm, the off hand on the other one.
            let left = self.settings.main_hand_left != (hand == Hand::Off);
            // A Legacy sword held up hides the off hand's shield.
            if hand == Hand::Off && legacy_block {
                continue;
            }
            let Some(stack) = item else {
                // renderArmWithItem: only the main hand's empty arm shows,
                // on the main arm (the left one with the main hand set to
                // left), and not while the player is invisible.
                if hand == Hand::Off || self.own_invisible() {
                    continue;
                }
                // renderPlayerArm
                let m = to_world
                    * horizon_client::first_person::player_arm_pose(left, inverse_height, attack);
                runs.push((out.len() as u32, 0));
                self.first_person_arm(left, m, packed, a, &mut out);
                continue;
            };
            let item_id = self.rendered_item_id(&stack.item);
            if let Some(id) = maps::map_id(&stack) {
                use horizon_client::first_person::{MapHold, map_arm_poses, one_handed_map_pose};
                let hold = MapHold::of(hand, off_hand_empty);
                // renderOneHandedMap and renderTwoHandedMap: the arms under
                // the map, unless the player is invisible.
                if !self.own_invisible() {
                    runs.push((out.len() as u32, 0));
                    for (arm, pose) in map_arm_poses(hold, left, self.pitch, inverse_height, attack)
                    {
                        self.first_person_arm(arm, to_world * pose, packed, a, &mut out);
                    }
                }
                runs.push((out.len() as u32, item_id));
                match hold {
                    MapHold::TwoHanded => self.two_handed_map_geometry(
                        to_world,
                        attack,
                        inverse_height,
                        id,
                        packed,
                        &mut out,
                    ),
                    MapHold::OneHanded => self.held_map(
                        to_world * one_handed_map_pose(left, inverse_height, attack),
                        id,
                        packed,
                        &mut out,
                    ),
                }
                continue;
            }
            let mut owner = self.player_owner(Some(&stack));
            // The other hand may hold an equal stack: only the used
            // hand's item is in use, only the main hand's selected.
            owner.using_this_item &= used_hand == Some(hand);
            if hand == Hand::Off {
                owner.is_selected = false;
                owner.is_carried = false;
            }
            // The hand renderer's copy of the main hand stack.
            owner.fishing_cast_with_this_item =
                self.main_hand_rod() && self.cast_rod() == Some(&stack);
            let using = owner.using_this_item && owner.use_item_remaining_ticks > 0;
            let ticks_used =
                owner.use_duration as f32 - (owner.use_item_remaining_ticks as f32 - a + 1.0);
            use horizon_client::first_person::ItemPose;
            use item_use::ItemUseState;
            let state = using.then(|| self.item_use_state(&stack));
            use horizon_core::use_animation::UseAnimation;
            let pose = match state {
                Some(ItemUseState::Spear(timing)) => ItemPose::Spear {
                    timing,
                    time_held: ticks_used,
                    ticks_since_hit: self.kinetic_hit_ticks(a),
                },
                Some(ItemUseState::Other(UseAnimation::Bow)) => ItemPose::Bow { ticks_used },
                Some(ItemUseState::Other(UseAnimation::Crossbow)) | None
                    if &*stack.item == "minecraft:crossbow"
                        || state.map(ItemUseState::animation) == Some(UseAnimation::Crossbow) =>
                {
                    let charged = stack.data().is_some_and(|d| !d.charged.is_empty());
                    ItemPose::Crossbow {
                        ticks_used: (using && !charged).then_some(ticks_used),
                        charge_duration: owner.crossbow_charge_duration as f32,
                        // Only the main hand turns a charged crossbow aside.
                        charged: charged && hand == Hand::Main,
                    }
                }
                Some(ItemUseState::Other(UseAnimation::Trident)) => {
                    ItemPose::Trident { ticks_used }
                }
                // ItemUseAnimation.BRUSH: applyBrushTransform.
                Some(ItemUseState::Other(UseAnimation::Brush)) => ItemPose::Brush {
                    remaining: owner.use_item_remaining_ticks as f32,
                    partial: a,
                },
                Some(ItemUseState::Other(animation)) => item_use::held_use_pose(
                    animation,
                    &*stack.item == "minecraft:shield",
                    owner.use_item_remaining_ticks as f32,
                    owner.use_duration as f32,
                    a,
                ),
                _ if spinning => ItemPose::SpinAttack,
                // ItemInHandRenderer: a STAB swing of this hand jabs.
                _ if self
                    .swing
                    .current
                    .is_some_and(|c| c.hand == hand && c.animation.kind == 2) =>
                {
                    ItemPose::Stab
                }
                _ => ItemPose::Swing,
            };
            let mut m = to_world
                * horizon_client::first_person::item_pose(left, inverse_height, attack, pose);
            // PvP & HUD's shield size (100% is vanilla's), toward the hand holding it.
            let shield_size = self.pvp_shield_size();
            if shield_size != 100 && &*stack.item == "minecraft:shield" {
                m *= glam::Mat4::from_scale(glam::Vec3::splat(f32::from(shield_size) / 100.0));
            }
            // Seeded by the player id plus the context ordinal.
            let (context, seed) = if left {
                (
                    horizon_assets::item_model::DisplayContext::FirstPersonLeftHand,
                    3,
                )
            } else {
                (
                    horizon_assets::item_model::DisplayContext::FirstPersonRightHand,
                    4,
                )
            };
            let cit_hand = if hand == Hand::Off {
                horizon_client::cit::Hand::Off
            } else {
                horizon_client::cit::Hand::Main
            };
            let state = self.resolve_item_in_hand(&stack, context, Some(&owner), seed, cit_hand);
            // Combat feel Legacy: 1.8.9's pose for a flat item drawn with vanilla's display.
            if self.pvp_legacy_look()
                && !state.layers.is_empty()
                && state
                    .layers
                    .iter()
                    .all(|l| horizon_client::first_person::is_modern_flat_display(&l.matrix, left))
                && let Some(legacy) = horizon_client::first_person::legacy_item_pose(
                    left,
                    inverse_height,
                    attack,
                    pose,
                    hand == Hand::Main && legacy_block,
                )
            {
                m = to_world * legacy;
            }
            runs.push((out.len() as u32, item_id));
            let light = self.world.light(
                eye[0].floor() as i32,
                eye[1].floor() as i32,
                eye[2].floor() as i32,
            );
            self.submit_item_world(
                &state,
                m,
                block_entity_render::vertex_light(light),
                &mut out,
            );
        }
        // The hand has its own submit storage, which never uses improved
        // transparency (`LevelRenderer` alone calls `setUseImprovedTransparency`):
        // a held player head stays classic.
        for vertex in &mut out {
            vertex.layer &= !horizon_client::gfx::OIT_ENTITY;
        }
        (out, runs)
    }
    /// WeatherEffectRenderer: rain and snow columns within the weather radius.
    pub(super) fn weather_geometry(
        &mut self,
        camera: glam::DVec3,
        alpha: f64,
    ) -> Vec<horizon_client::weather::Vertex> {
        use horizon_client::weather;
        let (intensity, _) = self.view_weather(alpha as f32);
        if intensity <= 0.0 {
            return Vec::new();
        }
        let atlas = &self.gui.atlas;
        let (Some(rain_tex), Some(snow_tex)) = (
            atlas.sprites.get("environment/rain").copied(),
            atlas.sprites.get("environment/snow").copied(),
        ) else {
            return Vec::new();
        };
        let (cx, cy, cz) = (
            camera.x.floor() as i32,
            camera.y.floor() as i32,
            camera.z.floor() as i32,
        );
        // The 32x32 direction table supports at most a 15-block radius.
        let radius = self.settings.weather_radius.clamp(0, 15);
        let eye = camera.to_array();
        let view = self
            .view_frustum
            .as_ref()
            .filter(|_| self.pack_ids.is_none() && self.native_shaders.picked.is_empty());
        let mut rain = Vec::new();
        let mut snow_vertices = Vec::new();
        // Saturation keeps extreme camera coordinates from overflowing the loop.
        for z in cz.saturating_sub(radius)..=cz.saturating_add(radius) {
            for x in cx.saturating_sub(radius)..=cx.saturating_add(radius) {
                let top = self.rain_height(x, z);
                let y0 = cy.saturating_sub(radius).max(top);
                let y1 = cy.saturating_add(radius).max(top);
                if y1 == y0 {
                    continue;
                }
                if let Some(view) = view {
                    let (lo, hi) = weather::column_bounds(x, y0, y1, z, eye);
                    if !view.intersects(glam::Vec3::from_array(lo), glam::Vec3::from_array(hi)) {
                        continue;
                    }
                }
                let Some(snow) = self.precipitation(x, cy, z) else {
                    continue;
                };
                let parameters = self.weather_parameters.get(x, z);
                let light = self.world.light(x, top.max(cy), z);
                let coords = i32::from(light & 15) << 4 | i32::from(light >> 4) << 20;
                // Only light brightening is needed here; UV phases stay zero.
                let lc = if snow {
                    let (block, sky) = (coords >> 4 & 15, coords >> 20 & 15);
                    ((block * 3 + 15) / 4) << 4 | ((sky * 3 + 15) / 4) << 20
                } else {
                    coords
                };
                let column = weather::Column {
                    x,
                    z,
                    bottom_y: y0,
                    top_y: y1,
                    u_offset: 0.0,
                    v_offset: 0.0,
                    light_coords: lc,
                };
                let r = if snow { snow_tex } else { rain_tex };
                let vertices = weather::vertices(
                    &column,
                    parameters,
                    snow,
                    eye,
                    radius,
                    intensity,
                    [r.u0, r.v0, r.u1 - r.u0, r.v1 - r.v0],
                );
                if snow {
                    snow_vertices.extend(vertices);
                } else {
                    rain.extend(vertices);
                }
            }
        }
        // Vanilla draws every rain column before the snow ones.
        rain.extend(snow_vertices);
        rain
    }

    /// Burning/blazing mob flame overlays: submitted regardless of render pre-hook cancellation
    /// (`EntityRenderDispatcher` submits flames outside `RenderLivingEvent.Pre`).
    pub(in crate::game) fn mob_flame_geometry(
        &self,
        camera: glam::DVec3,
        alpha: f64,
        fire_yaw: f32,
        fire_view: Option<&horizon_client::gfx::JoinedFrusta>,
        out: &mut Vec<Vertex>,
    ) {
        for m in &self.mobs {
            // Blaze.isOnFire: a charged blaze burns.
            let blazing = m.species() == horizon_client::mobs::Species::Blaze && m.extra.flag;
            if (m.is_on_fire() || blazing) && !m.removed {
                let at = m.previous.lerp(m.position, alpha);
                if !fire_view.is_none_or(|view| {
                    horizon_client::fire_render::in_view(
                        view,
                        camera,
                        [at.x, at.y, at.z],
                        m.width(),
                        m.height(),
                    )
                }) {
                    continue;
                }
                self.mark_entity(out.len(), &m.kind.id);
                horizon_client::fire_render::flames(
                    [at.x, at.y, at.z],
                    m.width(),
                    m.height(),
                    camera,
                    fire_yaw,
                    &self.gui.atlas.sprites,
                    self.world.light(
                        at.x.floor() as i32,
                        at.y.floor() as i32,
                        at.z.floor() as i32,
                    ),
                    out,
                );
            }
        }
    }

    /// Local player's third-person flame overlay: submitted regardless of render pre-hook
    /// cancellation, while still excluding spectators.
    pub(in crate::game) fn own_player_flame_geometry(
        &self,
        camera: glam::DVec3,
        fire_yaw: f32,
        fire_view: Option<&horizon_client::gfx::JoinedFrusta>,
        out: &mut Vec<Vertex>,
    ) {
        if self.own_body_in_view()
            && let Some(p) = &self.player
            && p.fire_ticks > 0
            && !p.spectator
        {
            let feet = self
                .previous_position
                .lerp(p.position, self.clock.camera_fraction());
            if fire_view.is_none_or(|view| {
                horizon_client::fire_render::in_view(
                    view,
                    camera,
                    [feet.x, feet.y, feet.z],
                    p.dimensions.width,
                    p.dimensions.height,
                )
            }) {
                horizon_client::fire_render::flames(
                    [feet.x, feet.y, feet.z],
                    p.dimensions.width,
                    p.dimensions.height,
                    camera,
                    fire_yaw,
                    &self.gui.atlas.sprites,
                    self.world.light(
                        feet.x.floor() as i32,
                        feet.y.floor() as i32,
                        feet.z.floor() as i32,
                    ),
                    out,
                );
            }
        }
    }
}

// `destroy_stage_0` .. `destroy_stage_9`: the sprite name by stage, so the
// lookup does not format a string per crack.
const DESTROY_STAGES: [&str; 10] = [
    "block/destroy_stage_0",
    "block/destroy_stage_1",
    "block/destroy_stage_2",
    "block/destroy_stage_3",
    "block/destroy_stage_4",
    "block/destroy_stage_5",
    "block/destroy_stage_6",
    "block/destroy_stage_7",
    "block/destroy_stage_8",
    "block/destroy_stage_9",
];
// `ModelBakery.DESTROY_STAGES_OIT`: with improved transparency a translucent block's crack is an
// ordinary translucent quad (`OIT_CRUMBLING`) and uses its own sprites.
const DESTROY_STAGES_OIT: [&str; 10] = [
    "block/destroy_oit_stage_0",
    "block/destroy_oit_stage_1",
    "block/destroy_oit_stage_2",
    "block/destroy_oit_stage_3",
    "block/destroy_oit_stage_4",
    "block/destroy_oit_stage_5",
    "block/destroy_oit_stage_6",
    "block/destroy_oit_stage_7",
    "block/destroy_oit_stage_8",
    "block/destroy_oit_stage_9",
];

type Sprites = std::collections::HashMap<String, horizon_client::hud::Rect>;

/// A stage sprite as `[u0, v0, width, height]`: each crack carries its own size, as a resource
/// pack may replace one set and not the other (a 32x pack's `destroy_stage_*` beside vanilla's 16x
/// `destroy_oit_stage_*`, #11164).
fn stage_sprite(sprites: &Sprites, name: &str) -> Option<[f32; 4]> {
    let r = sprites.get(name)?;
    Some([r.u0, r.v0, r.u1 - r.u0, r.v1 - r.v0])
}

/// Stage `stage`'s sprites. A solid block's crack is always classic; a translucent block's takes
/// the transparency set only when the renderer draws it `transparent` (`OIT_CRUMBLING`), as the
/// classic multiply would darken that set's black lines and double its white ones.
fn crack_sprite(sprites: &Sprites, stage: u32, transparent: bool) -> Option<CrackSprite> {
    let solid = stage_sprite(sprites, DESTROY_STAGES.get(stage as usize)?)?;
    let translucent = DESTROY_STAGES_OIT
        .get(stage as usize)
        .filter(|_| transparent)
        .and_then(|name| stage_sprite(sprites, name));
    Some(CrackSprite {
        solid,
        translucent: translucent.unwrap_or(solid),
    })
}

/// Stage 0's classic sprite, for a shader pack's cracks (`project_cracks`), which are all classic.
pub(super) fn crumbling_sprite(sprites: &Sprites) -> [f32; 4] {
    stage_sprite(sprites, DESTROY_STAGES[0]).unwrap_or([0.0; 4])
}

#[cfg(test)]
mod crack_sprite_tests {
    use super::*;

    #[test]
    fn only_a_translucent_crack_drawn_transparent_takes_the_transparency_set() {
        let rect = |u0: f32, size: f32| horizon_client::hud::Rect {
            u0,
            v0: 0.0,
            u1: u0 + size,
            v1: size,
            w: 16,
            h: 16,
        };
        // A pack's 32x destroy stages beside vanilla's 16x transparency stages, in a 1024-wide atlas.
        let mut sprites = Sprites::from([
            ("block/destroy_stage_3".to_owned(), rect(0.0, 32.0 / 1024.0)),
            (
                "block/destroy_oit_stage_3".to_owned(),
                rect(0.5, 16.0 / 1024.0),
            ),
        ]);
        let classic = [0.0, 0.0, 32.0 / 1024.0, 32.0 / 1024.0];
        let transparency = [0.5, 0.0, 16.0 / 1024.0, 16.0 / 1024.0];
        assert_eq!(
            crack_sprite(&sprites, 3, true),
            Some(CrackSprite {
                solid: classic,
                translucent: transparency
            })
        );
        assert_eq!(
            crack_sprite(&sprites, 3, false),
            Some(CrackSprite {
                solid: classic,
                translucent: classic
            })
        );
        // Without a transparency sprite the crack still draws, classic.
        let classic_only = Sprites::from([sprites.remove_entry("block/destroy_stage_3").unwrap()]);
        assert_eq!(
            crack_sprite(&classic_only, 3, true),
            Some(CrackSprite {
                solid: classic,
                translucent: classic
            })
        );
    }

    #[test]
    fn weather_column_bounds_strictly_enclose_column_quad() {
        let camera = [0.0, 70.0, 0.0];
        let (lo, hi) = horizon_client::weather::column_bounds(5, 60, 80, -10, camera);
        assert_eq!(lo, [4.5, -10.0, -10.5]);
        assert_eq!(hi, [6.5, 10.0, -8.5]);
    }
}
