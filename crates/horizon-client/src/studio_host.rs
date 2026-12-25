//! Surgical in-process embedding boundary for MC Rust Studio V4.
//!
//! Allows an external Studio host binary (e.g. `studio-engine` running `egui_dock` + WGSL PostFX)
//! to embed the real `horizon-client` Minecraft 26.3 engine on a single `winit` event loop and
//! shared `wgpu::Device` / `wgpu::Queue` with zero CPU texture copies.

use crate::entry::{CodeRuntime, Startup};
use crate::game::Game;
use horizon_mod_package::selection::LaunchArguments;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct StudioCameraOverride {
    pub position: glam::DVec3,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub fov_degrees: f32,
    pub hide_hud: bool,
    pub hide_hand: bool,
    pub show_player_body: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct StudioFirstPersonArmPose {
    pub visible: bool,
    /// Camera-view-space translation `[x, y, z]` (+X right, +Y up, -Z forward, centered on the arm's midpoint).
    pub translation: [f32; 3],
    /// Euler rotation in degrees `[pitch_x, yaw_y, roll_z]` applied in YXZ order after translation.
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    /// Arm model internal z-roll in radians (vanilla uses `0.1` for right, `-0.1` for left).
    pub z_rot_rad: f32,
}

impl Default for StudioFirstPersonArmPose {
    fn default() -> Self {
        Self {
            visible: true,
            translation: [0.0; 3],
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
            z_rot_rad: 0.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub enum StudioFirstPersonMode {
    #[default]
    Vanilla,
    /// Completely suppresses vanilla Minecraft first-person arms/items.
    HideVanilla,
    /// Adapts native Minecraft first-person arms in Horizon's exact sub-tick `hand_geometry` pass!
    /// Renders the player's real Minecraft skin left and/or right arm using `first_person_arm`,
    /// plus optional camera-view-space custom geometry (`extra_hand_verts` / `extra_hand_additive_verts`)
    /// transformed by Horizon's exact sub-tick `to_world` + native walk bob (ZERO 20 Hz tick lag!).
    AdaptMinecraftHands {
        left_arm: Option<StudioFirstPersonArmPose>,
        right_arm: Option<StudioFirstPersonArmPose>,
        /// Camera-view-space vertices (+X right, +Y up, -Z forward, centered at origin) rendered inside
        /// Horizon's dedicated depth-cleared `hand` viewmodel pass (never clips into walls, zero walk lag!).
        /// Vertices with `light == 0` inherit the live world light at the player's eye (gently lifted when
        /// `spotlight` is active); non-zero `light` values are preserved verbatim.
        extra_hand_verts: Vec<horizon_client_render::mesher::Vertex>,
        /// Camera-view-space emissive vertices (e.g. flashlight LED lens) transformed by the exact same
        /// sub-tick `to_world` and rendered inside Horizon's depth-cleared `hand` pass with unlit full-bright
        /// shading (`overlay = 2`, `light = 0x0000_F0F0`), guaranteeing exact alignment with `hand_fov_degrees`
        /// and zero wall-clipping.
        extra_hand_additive_verts: Vec<horizon_client_render::mesher::Vertex>,
        /// Multiplier on Horizon's native hand sway (`0.0..=1.5`, default `1.0`).
        bob_scale: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct StudioSpotlight {
    /// World-space origin (ignored when `follow_camera` is true; subtracted from exact sub-tick `camera` when false).
    pub position: glam::DVec3,
    /// Normalized world-space forward direction (overridden by exact sub-tick camera look vector when `follow_camera` is true!).
    pub direction: glam::Vec3,
    /// If true, attaches spotlight cleanly to Horizon's exact sub-tick rendered `camera` + `view_yaw`/`view_pitch`
    /// (with optional small right/up/forward offset in camera space `[right, up, forward]`) so the flashlight beam has ZERO lag!
    pub follow_camera: bool,
    pub camera_offset: [f32; 3],
    /// Maximum reach in blocks (e.g. `24.0`).
    pub range: f32,
    /// Cosine of inner bright hotspot half-angle (e.g. `14.0_f32.to_radians().cos()`).
    pub inner_cos: f32,
    /// Cosine of outer soft penumbra half-angle (e.g. `32.0_f32.to_radians().cos()`).
    pub outer_cos: f32,
    /// Linear RGB color `[r, g, b]` in `0.0..=1.5`.
    pub color: [f32; 3],
    /// Overall brightness intensity (`0.0..=2.0`, e.g. `1.35`).
    pub intensity: f32,
}

#[derive(Clone, Debug, Default)]
pub struct StudioFrameInject {
    pub camera_override: Option<StudioCameraOverride>,
    /// World-space camera origin that `extra_entity_verts`, `additive_verts`, `debug_lines`,
    /// `debug_lines_on_top`, and `colored_lights` were built relative to.
    ///
    /// When `Some(origin)`, Horizon rebases all injected vertices and lights from `origin` to
    /// the exact sub-tick interpolated frame `camera` inside `render()`, completely eliminating
    /// entity/gizmo/light jitter during player locomotion, jumping, bobbing, and 3rd-person view.
    pub geometry_origin: Option<glam::DVec3>,
    pub colored_lights: Vec<horizon_client_render::dynamic_light::Colored>,
    pub debug_lines: Vec<[f32; 8]>,
    pub debug_lines_on_top: Vec<[f32; 8]>,
    pub additive_verts: Vec<horizon_client_render::mesher::Vertex>,
    pub extra_entity_verts: Vec<horizon_client_render::mesher::Vertex>,
    pub extra_views: Vec<horizon_client_render::render_views::WorldView>,
    pub suppress_vanilla_hud: bool,
    /// Optional per-layer vanilla HUD cancellation (layer ids from `gui_layers.rs`,
    /// e.g. `"minecraft:hotbar"`, `"minecraft:player_health"`).
    pub hidden_hud_layers: Vec<String>,
    /// Controls Minecraft's native first-person hand/viewmodel pass (`Vanilla`, `HideVanilla`,
    /// or `AdaptMinecraftHands`).
    pub first_person_mode: StudioFirstPersonMode,
    /// Optional real-time GPU directional spotlight (illuminates terrain & entities per frame).
    pub spotlight: Option<StudioSpotlight>,
}

#[derive(Clone, Debug)]
pub enum StudioWorldTemplate {
    VanillaOverworld {
        seed: i64,
        structures: bool,
    },
    Superflat {
        seed: i64,
        layers: Vec<(String, u32)>,
        biome: String,
        structures: bool,
    },
    EmptyVoid {
        seed: i64,
        starter_platform: bool,
    },
    FloatingIslands {
        seed: i64,
        single_island_in_void: bool,
    },
    ImportMca {
        source_path: PathBuf,
    },
}

#[derive(Clone, Debug)]
pub struct StudioWorldProjectRequest {
    pub folder_name: String,
    pub display_name: String,
    pub template: StudioWorldTemplate,
    pub creative: bool,
    pub allow_commands: bool,
    pub freeze_time_and_weather: bool,
}

#[derive(Clone, Debug)]
pub struct StudioWorldProjectInfo {
    pub folder_name: String,
    pub display_name: String,
    pub path: PathBuf,
    pub has_studio_dir: bool,
}

#[derive(Clone, Debug)]
pub struct StudioEntityInfo {
    pub id: u32,
    pub kind: String,
    pub custom_name: Option<String>,
    pub position: glam::DVec3,
    pub yaw: f32,
    pub pitch: f32,
    pub is_mob: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StudioMobPose {
    pub body_yaw: f32,
    pub head_yaw: f32,
    pub head_pitch: f32,
    /// Walk cycle phase in radians (drives leg/arm swing in Horizon's mob models).
    pub limb_position: f32,
    /// Walk cycle amplitude `0.0..=1.0`.
    pub limb_speed: f32,
    /// Melee attack swing progress `0.0..=1.0`.
    pub attack_progress: f32,
    /// Elapsed animation age in ticks (drives idle breathing, wings, Warden tendrils, Blaze rods, etc.).
    pub age_ticks: f32,
    pub crouching: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StudioEquipmentSlot {
    MainHand,
    OffHand,
    Feet,
    Legs,
    Chest,
    Head,
    Body,
    Saddle,
}

impl StudioEquipmentSlot {
    /// Protocol / `horizon_items::equipment` slot ordinal (`0..=7`).
    pub const fn ordinal(self) -> usize {
        match self {
            Self::MainHand => 0,
            Self::OffHand => 1,
            Self::Feet => 2,
            Self::Legs => 3,
            Self::Chest => 4,
            Self::Head => 5,
            Self::Body => 6,
            Self::Saddle => 7,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StudioItemInfo {
    pub id: String,
    pub display_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StudioPaintingVariant {
    pub id: String,
    pub width: i32,
    pub height: i32,
}

/// Metadata for a registered Minecraft sound event resolved at runtime from the user's
/// local prepared resources / active resource packs (never redistributed by Studio).
#[derive(Clone, Debug)]
pub struct StudioSoundEventInfo {
    pub id: String,
    pub category: String,
    pub subtitle: Option<String>,
    pub variants: Vec<String>,
    pub stream: bool,
    pub attenuation_distance: i32,
}

#[derive(Clone, Debug)]
pub struct StudioRaycastHit {
    pub cell: glam::IVec3,
    pub normal: glam::IVec3,
    pub block_state: String,
    pub distance: f64,
}

/// Per-entity frame-to-frame pose and animation state for smooth 120 FPS non-blocking steering.
#[derive(Clone, Debug)]
pub(crate) struct StudioEntityPose {
    pub(crate) last_pos: glam::DVec3,
    pub(crate) last_at: std::time::Instant,
    pub(crate) last_server_pos: glam::DVec3,
    pub(crate) last_server_yaw: f32,
    pub(crate) last_server_pitch: f32,
    pub(crate) last_server_at: std::time::Instant,
    pub(crate) limb_speed: f32,
    pub(crate) limb_position: f32,
}

/// Frame-to-frame pose tracking for smooth 120 FPS custom-controller player and entity steering.
#[derive(Default)]
pub(crate) struct StudioPoseState {
    pub(crate) last_pos: Option<glam::DVec3>,
    pub(crate) last_at: Option<std::time::Instant>,
    pub(crate) entities: HashMap<u32, StudioEntityPose>,
}

impl StudioPoseState {
    pub(crate) fn reset(&mut self) {
        self.last_pos = None;
        self.last_at = None;
        self.entities.clear();
    }
}

/// Safe bridge exposing live `horizon-client` engine controls to a [`StudioHost`].
pub struct StudioGameBridge<'g, 'a> {
    game: &'g mut Game<'a>,
    event_loop: Option<&'g winit::event_loop::ActiveEventLoop>,
    pose_state: &'g mut StudioPoseState,
    exit_requested: bool,
}

impl<'g, 'a> StudioGameBridge<'g, 'a> {
    pub(crate) fn new(
        game: &'g mut Game<'a>,
        event_loop: Option<&'g winit::event_loop::ActiveEventLoop>,
        pose_state: &'g mut StudioPoseState,
    ) -> Self {
        Self {
            game,
            event_loop,
            pose_state,
            exit_requested: false,
        }
    }

    pub(crate) fn exit_requested(&self) -> bool {
        self.exit_requested
    }

    pub fn window(&self) -> Option<&Arc<winit::window::Window>> {
        self.game.studio_window()
    }

    pub fn renderer(&self) -> Option<&horizon_client_render::gfx::Renderer> {
        self.game.studio_renderer()
    }

    pub fn renderer_mut(&mut self) -> Option<&mut horizon_client_render::gfx::Renderer> {
        self.game.studio_renderer_mut()
    }

    pub fn is_in_world(&self) -> bool {
        self.game.studio_is_in_world()
    }

    pub fn is_loading_overlay_active(&self) -> bool {
        self.game.studio_is_loading_overlay_active()
    }

    pub fn is_shader_pack_loading(&self) -> bool {
        self.game.studio_is_shader_pack_loading()
    }

    pub fn active_world_dir(&self) -> Option<PathBuf> {
        self.game.studio_active_world_dir()
    }

    pub fn active_world_name(&self) -> Option<String> {
        self.game.studio_active_world_name()
    }

    pub fn game_dir(&self) -> &Path {
        self.game.studio_game_dir()
    }

    pub fn resources_dir(&self) -> &Path {
        self.game.studio_resources_dir()
    }

    pub fn block_registry(&self) -> &'static horizon_world::registry::BlockRegistry {
        self.game.studio_block_registry()
    }

    pub fn assets_and_tables(
        &self,
    ) -> (
        &horizon_client_render::assets::Assets,
        &horizon_client_render::assets::RenderAssets,
        &horizon_client_render::mesher::MeshTables,
    ) {
        self.game.studio_assets_and_tables()
    }

    pub fn player_pose(&self) -> Option<(glam::DVec3, f32, f32)> {
        self.game.studio_player_pose()
    }

    /// Sub-tick interpolated player eye render camera `(position, yaw, pitch)` using the live
    /// camera partial tick and eye height (eliminates 20 Hz tick-position stepping).
    pub fn player_render_camera(&self) -> Option<(glam::DVec3, f32, f32)> {
        self.game.studio_player_render_camera()
    }

    /// Directly steers the live player pose at render cadence (e.g. 120 FPS) without
    /// blocking on command parsing or server round-trips.
    ///
    /// Updates client `player` and `player_model` immediately (preserving smooth 3rd-person
    /// running leg animation and body yaw easing) and asynchronously posts the authoritative
    /// player position to the integrated server so chunks continue streaming around the player.
    /// `velocity`, when supplied, is in blocks/tick (matching `PlayerMotion::velocity`).
    pub fn set_player_pose(
        &mut self,
        pos: glam::DVec3,
        yaw: f32,
        pitch: f32,
        velocity: Option<glam::DVec3>,
    ) {
        self.game
            .studio_set_player_pose(self.pose_state, pos, yaw, pitch, velocity);
    }

    /// Instant O(1) client-side block state lookup (returns `"minecraft:air"` if unloaded/air).
    pub fn get_block_state(&self, cell: glam::IVec3) -> String {
        self.game.studio_get_block_state(cell)
    }

    /// Instant O(1) client-side collision solidity check (`false` for unloaded, air, fluids,
    /// replaceable plants, and non-colliding blocks such as rails/torches/flowers).
    pub fn is_block_solid(&self, cell: glam::IVec3) -> bool {
        self.game.studio_is_block_solid(cell)
    }

    /// Instant O(1) client-side chunk residency check (`true` when chunk `(cx, cz)` is
    /// currently loaded in the live world).
    pub fn is_chunk_loaded(&self, cx: i32, cz: i32) -> bool {
        self.game.studio_is_chunk_loaded(cx, cz)
    }

    pub fn time_of_day(&self) -> i64 {
        self.game.studio_time_of_day()
    }

    /// Normalized `[u0, v0, u1, v1]` of a solid-white texel in Horizon's live entity/GUI atlas
    /// (use for untextured volumetric cones, particles, and fallback actor cubes).
    pub fn atlas_white_uv(&self) -> [f32; 4] {
        self.game.studio_atlas_white_uv()
    }

    /// Normalized `[u0, v0, u1, v1]` of any named sprite in Horizon's live entity/GUI atlas
    /// (e.g. `"entity/player/wide/kai"`, `"entity/player/wide/steve"`).
    pub fn atlas_sprite_uv(&self, sprite_key: &str) -> Option<[f32; 4]> {
        self.game.studio_atlas_sprite_uv(sprite_key)
    }

    /// Registers or updates an RGBA8 sprite directly in Horizon's live entity/GUI dynamic atlas
    /// page under `<namespace>:<path>` (e.g. `"mcbox"`, `"sims_fireplace"`) so injected 3D
    /// `.bbmodel` quads sample per-pixel textures directly on the GPU with zero resource reload!
    pub fn register_dynamic_sprite(
        &mut self,
        namespace: &str,
        path: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Option<[f32; 4]> {
        self.game
            .studio_register_dynamic_sprite(namespace, path, width, height, rgba)
    }

    /// Builds the real Minecraft 26.3 entity mesh vertices and tight `[min, max]` AABB for `kind`
    /// without spawning anything into the live world.
    pub fn entity_preview_mesh(
        &self,
        kind: &str,
    ) -> Option<(Vec<horizon_client::mesher::Vertex>, [f32; 3], [f32; 3])> {
        self.game.studio_entity_preview_mesh(kind)
    }

    /// Builds the real Minecraft 26.3 entity mesh vertices and tight `[min, max]` AABB for `kind`
    /// evaluated at `pose` (body/head orientation, walk cycle, melee swing, age ticks, crouching)
    /// without spawning anything into the live world.
    pub fn entity_posed_mesh(
        &self,
        kind: &str,
        pose: StudioMobPose,
    ) -> Option<(Vec<horizon_client::mesher::Vertex>, [f32; 3], [f32; 3])> {
        self.game.studio_entity_posed_mesh(kind, pose)
    }

    /// Enumerates all registered Minecraft 26.3 items from Horizon's live registry and active
    /// item models, sorted alphabetically by namespaced item ID.
    pub fn list_items(&self) -> Vec<StudioItemInfo> {
        self.game.studio_list_items()
    }

    /// Enumerates all registered painting variants (with block width & height) from Horizon's
    /// live painting registry, sorted alphabetically by namespaced variant ID.
    pub fn list_painting_variants(&self) -> Vec<StudioPaintingVariant> {
        self.game.studio_list_painting_variants()
    }

    /// Builds a 3D preview mesh for any Minecraft 26.3 `item_id` (tools, swords, armor, blocks,
    /// shields, bows, tridents, torches, apples, banners, skulls, etc.), centered at origin with
    /// tight `[min, max]` AABB.
    ///
    /// All emitted vertices sample Horizon's shared entity/GUI atlas (`renderer.entity_atlas_texture()`),
    /// with unshaded vertex tint color and packed outward quad normals (`normal[3] = -126 / -127`),
    /// so both `EntityPreviewPass` and `StudioFrameInject::extra_entity_verts` render them directly.
    pub fn item_preview_mesh(
        &self,
        item_id: &str,
    ) -> Option<(Vec<horizon_client::mesher::Vertex>, [f32; 3], [f32; 3])> {
        self.game.studio_item_preview_mesh(item_id)
    }

    pub fn set_editor_paused(&mut self, paused: bool) {
        self.game.studio_set_editor_paused(paused);
    }

    pub fn set_viewport_rect(&mut self, x: f64, y: f64, w: u32, h: u32) {
        self.game.studio_set_viewport_rect(x, y, w, h);
    }

    pub fn set_cursor_captured(&mut self, captured: bool) {
        self.game.studio_set_cursor_captured(captured);
    }

    /// Releases all held movement/action keys, sprint/sneak toggles, and mouse buttons in
    /// Horizon immediately so opening a Studio UI modal while moving never leaves the player
    /// running endlessly in the background.
    pub fn clear_held_inputs(&mut self) {
        self.game.studio_clear_held_inputs();
    }

    pub fn list_world_projects(&self) -> Vec<StudioWorldProjectInfo> {
        self.game.studio_list_world_projects()
    }

    pub fn create_and_open_world_project(
        &mut self,
        req: StudioWorldProjectRequest,
    ) -> Result<PathBuf, String> {
        self.game.studio_create_and_open_world_project(req)
    }

    pub fn open_world_project(&mut self, folder_name: &str) -> Result<PathBuf, String> {
        self.game.studio_open_world_project(folder_name)
    }

    pub fn close_world(&mut self) {
        self.pose_state.reset();
        self.game.studio_close_world_sync();
    }

    pub fn bulk_edit_blocks(
        &mut self,
        edits: &[(glam::IVec3, String)],
    ) -> Result<Vec<(glam::IVec3, String, String)>, String> {
        self.game.studio_bulk_edit_blocks(edits)
    }

    /// Fast non-blocking procedural bulk block edit for streaming track segments and live edits.
    ///
    /// Parses block states, updates loaded client chunks immediately, and posts `World::edit_runs`
    /// asynchronously to the integrated server via `server.post` without formatting undo deltas.
    pub fn bulk_edit_blocks_fast(
        &mut self,
        edits: &[(glam::IVec3, String)],
    ) -> Result<usize, String> {
        self.game.studio_bulk_edit_blocks_fast(edits)
    }

    pub fn raycast_world(
        &self,
        origin: glam::DVec3,
        dir: glam::DVec3,
        max_dist: f64,
    ) -> Option<StudioRaycastHit> {
        self.game.studio_raycast_world(origin, dir, max_dist)
    }

    pub fn list_entities(&self) -> Vec<StudioEntityInfo> {
        self.game.studio_list_entities()
    }

    pub fn summon_entity(
        &mut self,
        kind: &str,
        pos: glam::DVec3,
        custom_name: Option<&str>,
    ) -> Result<u32, String> {
        self.game.studio_summon_entity(kind, pos, custom_name)
    }

    /// Generalized entity summoning accepting an explicit NBT compound.
    pub fn summon_entity_nbt(
        &mut self,
        kind: &str,
        pos: glam::DVec3,
        nbt: horizon_core::nbt::Compound,
    ) -> Result<u32, String> {
        self.game.studio_summon_entity_nbt(kind, pos, nbt)
    }

    /// Places a painting cleanly on the exposed face of `support_cell` facing horizontal normal
    /// `facing` (`±X` or `±Z`), immediately visible on the next frame and persisted on the server.
    pub fn summon_painting(
        &mut self,
        support_cell: glam::IVec3,
        facing: glam::IVec3,
        variant: &str,
    ) -> Result<u32, String> {
        self.game
            .studio_summon_painting(support_cell, facing, variant)
    }

    /// Places an item frame or glow item frame cleanly on ANY face (`±X`, `±Y`, `±Z`) of
    /// `support_cell`, optionally pre-populated with `item_id`, immediately visible on the next frame.
    pub fn summon_item_frame(
        &mut self,
        support_cell: glam::IVec3,
        facing: glam::IVec3,
        glowing: bool,
        item_id: Option<&str>,
    ) -> Result<u32, String> {
        self.game
            .studio_summon_item_frame(support_cell, facing, glowing, item_id)
    }

    /// Updates equipment on mob, armor stand, or player `id` on both the integrated server and
    /// local client immediately (renders instantaneously in Editor Mode even while paused and
    /// persists in the saved world). Pass `None` (or `"minecraft:air"`) to clear the slot.
    pub fn set_entity_equipment(
        &mut self,
        id: u32,
        slot: StudioEquipmentSlot,
        item_id: Option<&str>,
    ) -> Result<(), String> {
        self.game.studio_set_entity_equipment(id, slot, item_id)
    }

    /// Updates the displayed item and 45-degree rotation step (`0..8`) of Item Frame or Glow Item
    /// Frame `id` on both the integrated server and local client immediately.
    pub fn set_item_frame_item(
        &mut self,
        id: u32,
        item_id: Option<&str>,
        rotation: u8,
    ) -> Result<(), String> {
        self.game.studio_set_item_frame_item(id, item_id, rotation)
    }

    /// Non-blocking 120 FPS entity steering.
    ///
    /// Immediately updates the client-side entity pose (with smooth walk-cycle limb animation
    /// for mobs) and syncs the authoritative pose asynchronously to the integrated server via
    /// `server.post` without stalling the render thread.
    pub fn move_entity(
        &mut self,
        id: u32,
        pos: glam::DVec3,
        yaw: f32,
        pitch: f32,
    ) -> Result<(), String> {
        self.game
            .studio_move_entity(self.pose_state, id, pos, yaw, pitch)
    }

    /// Cleanly despawns (discards without death/loot) entity `id` on the integrated server
    /// and local client. Succeeds without error if the entity is already gone.
    pub fn despawn_entity(&mut self, id: u32) -> Result<(), String> {
        self.pose_state.entities.remove(&id);
        self.game.studio_despawn_entity(id)
    }

    /// Enables or disables vanilla AI pathfinding/brain ticking (`NoAI`) on mob `id`
    /// so Studio can steer summoned mobs (e.g. `minecraft:warden`) cleanly with `move_entity`.
    pub fn set_entity_no_ai(&mut self, id: u32, no_ai: bool) -> Result<(), String> {
        self.game.studio_set_entity_no_ai(id, no_ai)
    }

    /// Applies an authoritative combat hit (damage, 3D knockback impulse in blocks/tick, and
    /// hurt-flash/hitstun ticks) to live mob `entity_id` on both the integrated server and
    /// local client immediately.
    ///
    /// Returns `Ok(true)` if `entity_id` matched a live mob, or `Ok(false)` if no matching
    /// live mob exists.
    pub fn apply_combat_hit(
        &mut self,
        entity_id: u32,
        damage: f32,
        knockback: glam::Vec3,
        hurt_ticks: u8,
    ) -> Result<bool, String> {
        self.game
            .studio_apply_combat_hit(entity_id, damage, knockback, hurt_ticks)
    }

    /// Zero-stall client-side hurt-flash & red death-topple batch trigger (`(entity_id, hurt_ticks, lethal)`).
    pub fn flash_mobs_hurt_client(&mut self, hits: &[(u32, u8, bool)]) {
        self.game.studio_flash_mobs_hurt_client(hits);
    }

    /// O(N) batched 120 FPS client-side mob steering with optional throttled single-closure server sync.
    pub fn move_mobs_fast_batch(
        &mut self,
        moves: &[(u32, glam::DVec3, f32, f32)],
        sync_server: bool,
    ) {
        self.game
            .studio_move_mobs_fast_batch(self.pose_state, moves, sync_server);
    }

    /// Spawns a batch of `NoAI + persistent` mobs in one single integrated-server call.
    pub fn summon_no_ai_mobs_batch(
        &mut self,
        requests: &[(String, glam::DVec3, f32)],
    ) -> Result<Vec<Option<u32>>, String> {
        self.game.studio_summon_no_ai_mobs_batch(requests)
    }

    /// Cleanly despawns a batch of entities in one single non-blocking server post.
    pub fn despawn_entities_batch(&mut self, ids: &[u32]) -> Result<(), String> {
        for id in ids {
            self.pose_state.entities.remove(id);
        }
        self.game.studio_despawn_entities_batch(ids)
    }

    pub fn run_command(&mut self, cmd: &str) -> Result<String, String> {
        self.game.studio_run_command(cmd)
    }

    /// Non-blocking command dispatch to the integrated server via `server.post`.
    ///
    /// Posts gameplay commands (e.g. `playsound`, `title`, `effect`, `particle`) without
    /// waiting for a response or stalling the 120 FPS render thread on the 20 Hz server tick.
    pub fn run_command_async(&mut self, command: &str) -> Result<(), String> {
        self.game.studio_run_command_async(command)
    }

    pub fn set_time_of_day(&mut self, ticks: i64) {
        self.game.studio_set_time_of_day(ticks);
    }

    pub fn set_gamemode_creative(&mut self, creative: bool) {
        self.game.studio_set_gamemode_creative(creative);
    }

    /// Non-blocking gamemode switch (`"adventure"`, `"survival"`, `"creative"`, `"spectator"`)
    /// posted asynchronously to the integrated server so Play/Editor transitions never stall.
    pub fn set_gamemode(&mut self, mode: &str) {
        self.game.studio_set_gamemode(mode);
    }

    pub fn load_shader_pack(&mut self, path: Option<&Path>) -> Result<(), String> {
        self.game.studio_load_shader_pack(path)
    }

    pub fn start_mcpr_recording(&mut self) -> Result<(), String> {
        self.game.studio_start_mcpr_recording()
    }

    pub fn stop_mcpr_recording(&mut self) -> Result<Option<PathBuf>, String> {
        self.game.studio_stop_mcpr_recording()
    }

    pub fn is_mcpr_recording(&self) -> bool {
        self.game.studio_is_mcpr_recording()
    }

    /// Returns `true` when Horizon's active local resource packs include a populated
    /// `sounds.json` registry (prepared from the user's own legal Minecraft installation).
    pub fn has_prepared_sounds(&self) -> bool {
        self.game.studio_has_prepared_sounds()
    }

    /// Enumerates all Minecraft / pack sound events currently registered in Horizon's live
    /// `SoundRegistry`, sorted by event ID.
    pub fn list_sound_events(&self) -> Vec<StudioSoundEventInfo> {
        self.game.studio_list_sound_events()
    }

    /// Deterministically resolves a registered sound event (e.g. `"minecraft:block.deepslate.break"`)
    /// with `seed` and returns its raw `.ogg` bytes and relative asset path directly from the
    /// local prepared resources / active resource packs.
    pub fn resolve_mc_sound_ogg_bytes(
        &self,
        event_id: &str,
        seed: u64,
    ) -> Option<(Vec<u8>, String)> {
        self.game.studio_resolve_mc_sound_ogg_bytes(event_id, seed)
    }

    /// Plays a Minecraft sound event directly on Horizon's native Rust audio engine (works in
    /// Editor Mode and Play Mode without round-tripping through `/playsound`).
    pub fn play_mc_sound(
        &mut self,
        event_id: &str,
        pos: Option<[f64; 3]>,
        volume: f32,
        pitch: f32,
    ) {
        self.game.studio_play_mc_sound(event_id, pos, volume, pitch);
    }

    /// Reloads Horizon's `SoundRegistry` and audio cache from the active local resource root
    /// (e.g. immediately after importing legal Minecraft sounds into `.local/prepared-26.3`).
    pub fn reload_audio(&mut self) {
        self.game.studio_reload_audio();
    }

    /// Updates Horizon's live Minecraft sound & music volumes immediately across all active
    /// channels (Master, Music & Discs, Blocks & Mods, Ambient & Weather, Entities & Player).
    pub fn set_game_audio_volumes(
        &mut self,
        master: f32,
        music: f32,
        blocks: f32,
        ambient: f32,
        entities: f32,
    ) {
        self.game
            .studio_set_game_audio_volumes(master, music, blocks, ambient, entities);
    }

    /// Reads Horizon's current `(master, music, blocks, ambient, entities)` live volume levels.
    pub fn game_audio_volumes(&self) -> (f32, f32, f32, f32, f32) {
        self.game.studio_game_audio_volumes()
    }

    pub fn request_exit(&mut self) {
        self.exit_requested = true;
        if let Err(err) = self.game.studio_request_exit() {
            log::warn!("Studio: clean exit save failed: {err}");
            if let Some(el) = self.event_loop {
                el.exit();
            }
        }
    }
}

/// Host callbacks implemented by the outer MC Rust Studio application.
pub trait StudioHost: 'static {
    fn on_ready(&mut self, bridge: &mut StudioGameBridge<'_, '_>);
    /// Return `true` to consume the event (e.g. egui UI or Studio Editor Mode handled it);
    /// return `false` to forward straight to real `horizon-client` Minecraft gameplay.
    fn on_window_event(
        &mut self,
        bridge: &mut StudioGameBridge<'_, '_>,
        event: &winit::event::WindowEvent,
    ) -> bool;
    fn on_device_event(
        &mut self,
        bridge: &mut StudioGameBridge<'_, '_>,
        event: &winit::event::DeviceEvent,
    ) -> bool;
    /// Called right before `horizon-client` renders each frame.
    fn on_pre_frame(
        &mut self,
        bridge: &mut StudioGameBridge<'_, '_>,
        dt: f32,
    ) -> StudioFrameInject;
    /// Called right after `horizon-client` finishes `renderer.render(&frame)` into its offscreen
    /// target (and after `renderer.wait_submissions()`). The host composites `PostFxPass`,
    /// `egui_dock` (sampling main `renderer.offscreen_frame()` + auxiliary
    /// `renderer.world_view_color(id)`), presents its swapchain, and then `wait_in_flight()` runs.
    fn on_post_render(&mut self, bridge: &mut StudioGameBridge<'_, '_>);
}

static STUDIO_DYNAMIC_TEXTURES_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) fn is_studio_dynamic_textures_enabled() -> bool {
    STUDIO_DYNAMIC_TEXTURES_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Convenience entry point forwarding to [`crate::entry::start_with_studio_host`].
pub fn run_with_studio_host<G>(
    native: horizon_mod_package::runtime::Runtime,
    load: impl FnOnce(
        &horizon_mod_package::runtime::Runtime,
        &LaunchArguments,
    ) -> (horizon_mod_package::selection::StartupPackages, G),
    code: CodeRuntime,
    startup: Startup,
    host: Box<dyn StudioHost>,
) {
    STUDIO_DYNAMIC_TEXTURES_ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
    crate::entry::start_with_studio_host(native, load, code, startup, host);
}
