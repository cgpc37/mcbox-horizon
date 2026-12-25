//! Engine-side implementation backing [`crate::studio_host::StudioGameBridge`] and the
//! single-window `winit` event loop for [`crate::studio_host::StudioHost`].

use super::*;
use crate::studio_host::{
    StudioEntityInfo, StudioEntityPose, StudioEquipmentSlot, StudioFrameInject, StudioGameBridge,
    StudioHost, StudioItemInfo, StudioMobPose, StudioPaintingVariant, StudioPoseState,
    StudioRaycastHit, StudioSoundEventInfo, StudioWorldProjectInfo, StudioWorldProjectRequest,
    StudioWorldTemplate,
};
use std::borrow::Cow;
use std::collections::BTreeSet;
use horizon_client::block_edit::Run;
use horizon_client::containers::BlockEntity;
use horizon_client::entities::{ItemFrame, Painting};
use horizon_client::items::ItemStack;
use horizon_client::title::{FlatLayer, FlatSettings, WorldOptions};
use horizon_core::nbt::{Compound, Tag};
use horizon_world::registry::{BlockRegistry, BlockStateId};
use std::path::{Component, Path, PathBuf};

/// Post-open world initialization applied once the newly created integrated server has joined
/// and loaded the origin chunk `(0, 0)`.
#[derive(Clone, Debug)]
pub(super) enum PostOpenStamp {
    StarterBlock,
    StarterPlatform,
    FloatingSkyIsland,
}

#[derive(Clone, Debug)]
pub(super) struct PendingPostOpen {
    pub stamp: Option<PostOpenStamp>,
    pub freeze_time_and_weather: bool,
    pub ticks_waited: u32,
}

const MAX_STUDIO_KNOCKBACK: f64 = 3.9;

fn sanitize_mob_pose(pose: StudioMobPose) -> (StudioMobPose, u32, f32) {
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let age_ticks = finite(pose.age_ticks).clamp(0.0, 1.0e9);
    let whole_ticks = age_ticks.floor();
    let partial = (age_ticks - whole_ticks).clamp(0.0, 1.0);
    let clean = StudioMobPose {
        body_yaw: finite(pose.body_yaw),
        head_yaw: finite(pose.head_yaw),
        head_pitch: finite(pose.head_pitch).clamp(-90.0, 90.0),
        limb_position: finite(pose.limb_position),
        limb_speed: finite(pose.limb_speed).clamp(0.0, 1.0),
        attack_progress: finite(pose.attack_progress).clamp(0.0, 1.0),
        age_ticks,
        crouching: pose.crouching,
    };
    (clean, whole_ticks as u32, partial)
}

fn sanitize_combat_hit(
    damage: f32,
    knockback: glam::Vec3,
    hurt_ticks: u8,
) -> (f32, [f64; 3], i32) {
    let dmg = if damage.is_finite() && damage > 0.0 {
        damage
    } else {
        0.0
    };
    let clamp_kb = |v: f32| {
        if v.is_finite() {
            f64::from(v).clamp(-MAX_STUDIO_KNOCKBACK, MAX_STUDIO_KNOCKBACK)
        } else {
            0.0
        }
    };
    let kb = [
        clamp_kb(knockback.x),
        clamp_kb(knockback.y),
        clamp_kb(knockback.z),
    ];
    let ticks = i32::from(hurt_ticks.max(1));
    (dmg, kb, ticks)
}

fn apply_combat_knockback(current: Vec3, impulse: [f64; 3]) -> Vec3 {
    let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
    let cx = finite(current.x);
    let cy = finite(current.y);
    let cz = finite(current.z);
    let vx = (cx + impulse[0]).clamp(-MAX_STUDIO_KNOCKBACK, MAX_STUDIO_KNOCKBACK);
    let vy = if impulse[1] > 0.0 {
        // Cancel downward fall momentum so aerial launcher/juggle combos pop upward reliably.
        (cy.max(0.0) + impulse[1]).clamp(-MAX_STUDIO_KNOCKBACK, MAX_STUDIO_KNOCKBACK)
    } else if impulse[1] < 0.0 {
        // Cancel upward rise so downward slam/spike hits drive downward reliably.
        (cy.min(0.0) + impulse[1]).clamp(-MAX_STUDIO_KNOCKBACK, MAX_STUDIO_KNOCKBACK)
    } else {
        cy
    };
    let vz = (cz + impulse[2]).clamp(-MAX_STUDIO_KNOCKBACK, MAX_STUDIO_KNOCKBACK);
    Vec3::new(vx, vy, vz)
}

fn validate_folder_name(folder: &str) -> std::result::Result<(), String> {
    let trimmed = folder.trim();
    if trimmed.is_empty() {
        return Err("world folder name cannot be empty".into());
    }
    let mut comps = Path::new(trimmed).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(format!("invalid world folder name `{folder}`")),
    }
}

fn normalize_namespaced_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains(':') {
        Some(trimmed.to_owned())
    } else {
        Some(format!("minecraft:{trimmed}"))
    }
}

fn normalize_non_air_item_id(raw: Option<&str>) -> Option<String> {
    let id = normalize_namespaced_id(raw?)?;
    (id != "minecraft:air").then_some(id)
}

fn humanize_item_id(id: &str) -> String {
    let path = id.split_once(':').map_or(id, |(_, p)| p);
    path.split('_')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => {
                    let mut word = String::with_capacity(part.len());
                    for c in first.to_uppercase() {
                        word.push(c);
                    }
                    word.push_str(chars.as_str());
                    word
                }
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Converts a horizontal outward face normal (`±X`, `±Z`) to Minecraft's 2D painting facing byte
/// (`Direction.get2DDataValue`: South=0, West=1, North=2, East=3).
fn painting_facing_from_normal(normal: glam::IVec3) -> Option<u8> {
    match normal.to_array() {
        [0, 0, 1] => Some(0),
        [-1, 0, 0] => Some(1),
        [0, 0, -1] => Some(2),
        [1, 0, 0] => Some(3),
        _ => None,
    }
}

/// Converts any cardinal outward face normal (`±X`, `±Y`, `±Z`) to Minecraft's 3D `Direction` byte
/// (`Direction.get3DDataValue`: Down=0, Up=1, North=2, South=3, West=4, East=5).
fn item_frame_facing_from_normal(normal: glam::IVec3) -> Option<u8> {
    match normal.to_array() {
        [0, -1, 0] => Some(0),
        [0, 1, 0] => Some(1),
        [0, 0, -1] => Some(2),
        [0, 0, 1] => Some(3),
        [-1, 0, 0] => Some(4),
        [1, 0, 0] => Some(5),
        _ => None,
    }
}

fn item_frame_yaw_pitch(facing: u8) -> (f32, f32) {
    let pitch = match facing {
        0 => 90.0,
        1 => -90.0,
        _ => 0.0,
    };
    let yaw = match facing {
        2 => 180.0,
        4 => 90.0,
        5 => 270.0,
        _ => 0.0,
    };
    (yaw, pitch)
}

fn item_frame_facing_from_yaw_pitch(yaw: f32, pitch: f32) -> u8 {
    if pitch >= 45.0 {
        0
    } else if pitch <= -45.0 {
        1
    } else {
        match ((yaw.rem_euclid(360.0) / 90.0).round() as u8) & 3 {
            0 => 3, // South
            1 => 4, // West
            2 => 2, // North
            _ => 5, // East
        }
    }
}

fn painting_facing_from_yaw(yaw: f32) -> u8 {
    ((yaw.rem_euclid(360.0) / 90.0).round() as u8) & 3
}

fn painting_step_left(facing_2d: u8) -> ([f64; 3], [f64; 3]) {
    let idx = usize::from(facing_2d & 3);
    let step = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]][idx];
    let left = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]][idx];
    (step, left)
}

fn painting_block_pos_from_center(
    center: glam::DVec3,
    facing_2d: u8,
    width: i32,
    height: i32,
) -> [i32; 3] {
    let (s, l) = painting_step_left(facing_2d);
    let h = if width % 2 == 0 { 0.5 } else { 0.0 };
    let v = if height % 2 == 0 { 0.5 } else { 0.0 };
    [
        (center.x + s[0] * 0.46875 - l[0] * h - 0.5).round() as i32,
        (center.y - v - 0.5).round() as i32,
        (center.z + s[2] * 0.46875 - l[2] * h - 0.5).round() as i32,
    ]
}

fn item_frame_block_pos_from_center(center: glam::DVec3, facing_3d: u8) -> [i32; 3] {
    let step = [
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ][usize::from(facing_3d.min(5))];
    [
        (center.x + step[0] * 0.46875 - 0.5).round() as i32,
        (center.y + step[1] * 0.46875 - 0.5).round() as i32,
        (center.z + step[2] * 0.46875 - 0.5).round() as i32,
    ]
}

fn build_painting_nbt(
    support_cell: glam::IVec3,
    facing: glam::IVec3,
    variant: &str,
) -> std::result::Result<([f64; 3], [i32; 3], u8, Compound), String> {
    let facing_2d = painting_facing_from_normal(facing).ok_or_else(|| {
        format!(
            "painting facing must be a horizontal cardinal unit vector (±X or ±Z), got {facing}"
        )
    })?;
    let hang_cell = support_cell + facing;
    let hang_arr = hang_cell.to_array();
    let summon_pos = [
        f64::from(hang_cell.x) + 0.5,
        f64::from(hang_cell.y) + 0.5,
        f64::from(hang_cell.z) + 0.5,
    ];
    let mut nbt = Compound::new();
    nbt.insert("facing".into(), Tag::Byte(facing_2d as i8));
    nbt.insert("block_pos".into(), Tag::IntArray(hang_arr.to_vec()));
    if let Some(variant_id) = normalize_namespaced_id(variant) {
        nbt.insert("variant".into(), Tag::String(variant_id.as_str().into()));
    }
    Ok((summon_pos, hang_arr, facing_2d, nbt))
}

fn build_item_frame_nbt(
    support_cell: glam::IVec3,
    facing: glam::IVec3,
    item_id: Option<&str>,
) -> std::result::Result<([f64; 3], [i32; 3], u8, Option<ItemStack>, Compound), String> {
    let facing_3d = item_frame_facing_from_normal(facing).ok_or_else(|| {
        format!("item frame facing must be a cardinal unit vector (±X, ±Y, ±Z), got {facing}")
    })?;
    let hang_cell = support_cell + facing;
    let hang_arr = hang_cell.to_array();
    let summon_pos = [
        f64::from(hang_cell.x) + 0.5,
        f64::from(hang_cell.y) + 0.5,
        f64::from(hang_cell.z) + 0.5,
    ];
    let stack = normalize_non_air_item_id(item_id).map(|id| ItemStack::new(&id, 1));
    let mut nbt = Compound::new();
    nbt.insert("Facing".into(), Tag::Byte(facing_3d as i8));
    nbt.insert("block_pos".into(), Tag::IntArray(hang_arr.to_vec()));
    nbt.insert("ItemRotation".into(), Tag::Byte(0));
    nbt.insert("ItemDropChance".into(), Tag::Float(1.0_f32.to_bits()));
    nbt.insert("Fixed".into(), Tag::Byte(0));
    if let Some(item) = &stack {
        nbt.insert("Item".into(), horizon_items::item_nbt::item_to_nbt(item));
    }
    Ok((summon_pos, hang_arr, facing_3d, stack, nbt))
}

fn apply_player_equipment_slot(
    game: &mut Game<'_>,
    slot: StudioEquipmentSlot,
    stack: Option<ItemStack>,
) {
    match slot {
        StudioEquipmentSlot::MainHand => {
            if let Some(cell) = game.inventory.get_mut(game.selected) {
                *cell = stack;
            }
        }
        StudioEquipmentSlot::OffHand => {
            game.offhand = stack;
        }
        StudioEquipmentSlot::Head => {
            game.armor[0] = stack;
        }
        StudioEquipmentSlot::Chest => {
            game.armor[1] = stack;
        }
        StudioEquipmentSlot::Legs => {
            game.armor[2] = stack;
        }
        StudioEquipmentSlot::Feet => {
            game.armor[3] = stack;
        }
        StudioEquipmentSlot::Body => {
            let _ = game.equipment.set(horizon_items::equipment::BODY, stack);
        }
        StudioEquipmentSlot::Saddle => {
            let _ = game.equipment.set(horizon_items::equipment::SADDLE, stack);
        }
    }
}

/// Emits item quads onto Horizon's shared entity/GUI atlas (`self.gui.atlas.sprites`) with pure
/// unshaded vertex tint color and packed outward quad normals (`normal[3] = -126 / -127`), so
/// both `EntityPreviewPass` (custom studio lighting) and `StudioFrameInject::extra_entity_verts`
/// (`entity.wgsl` cardinal lighting & back-face culling) render every item cleanly.
struct PreviewItemSink<'a> {
    out: &'a mut Vec<horizon_client::mesher::Vertex>,
}

impl horizon_client::item_render::ItemSink for PreviewItemSink<'_> {
    fn quad(&mut self, q: horizon_client::item_render::ItemQuad) {
        let [a, r, g, b] = q.color.to_be_bytes();
        let alpha = if q.translucent { u32::from(a) } else { 0xFF };
        let color = (alpha << 24) | (u32::from(b) << 16) | (u32::from(g) << 8) | u32::from(r);
        let n = q.normal.normalize_or(glam::Vec3::Y);
        let normal = [
            (n.x.clamp(-1.0, 1.0) * 127.0).round() as i8,
            (n.y.clamp(-1.0, 1.0) * 127.0).round() as i8,
            (n.z.clamp(-1.0, 1.0) * 127.0).round() as i8,
            if q.cull_back { -126 } else { -127 },
        ];
        let layer = if q.translucent {
            horizon_client::gfx::TRANSLUCENT_ITEM_OVERLAY
        } else {
            0
        };
        let light = 240 | (240 << 8);
        for (p, uv) in q.pos.iter().zip(q.uv) {
            self.out.push(horizon_client::mesher::Vertex {
                normal,
                pos: p.to_array(),
                uv,
                layer,
                color,
                light,
                glint_uv: [0.0, 0.0],
            });
        }
    }
}

fn format_block_state(registry: &BlockRegistry, id: BlockStateId) -> String {
    let Some(state) = registry.state(id) else {
        return "minecraft:air".to_owned();
    };
    if state.properties.is_empty() {
        return state.name.clone();
    }
    let mut out = String::with_capacity(state.name.len() + 32);
    out.push_str(&state.name);
    out.push('[');
    for (i, (k, v)) in state.properties.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(k);
        out.push('=');
        out.push_str(v);
    }
    out.push(']');
    out
}

fn parse_block_state(
    registry: &BlockRegistry,
    spec: &str,
) -> std::result::Result<BlockStateId, String> {
    let spec = spec.trim();
    let (raw_name, raw_props) = match spec.split_once('[') {
        Some((name, rest)) => {
            let props = rest
                .strip_suffix(']')
                .ok_or_else(|| format!("malformed block state properties in `{spec}`"))?;
            (name.trim(), Some(props))
        }
        None => (spec, None),
    };
    let name: Cow<'_, str> = if raw_name.contains(':') {
        Cow::Borrowed(raw_name)
    } else {
        Cow::Owned(format!("minecraft:{raw_name}"))
    };
    let Some(default_id) = registry.default_state(&name) else {
        return Err(format!("unknown block `{name}`"));
    };
    let Some(raw_props) = raw_props.filter(|p| !p.trim().is_empty()) else {
        return Ok(default_id);
    };
    let mut state = registry
        .state(default_id)
        .ok_or_else(|| format!("missing default state for `{name}`"))?
        .clone();
    for pair in raw_props.split(',') {
        let pair = pair.trim();
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair
            .split_once('=')
            .ok_or_else(|| format!("malformed property `{pair}` in `{spec}`"))?;
        state
            .properties
            .insert(k.trim().to_owned(), v.trim().to_owned());
    }
    registry
        .id(&state)
        .or_else(|| registry.resolve(&state).ok())
        .ok_or_else(|| format!("invalid block state `{spec}`"))
}

fn floating_islands_dimensions_tag() -> Tag {
    let s = |v: &str| Tag::String(v.into());
    let dimension = |kind: &str, settings: &str, source: Tag| {
        Tag::compound([
            ("type", s(kind)),
            (
                "generator",
                Tag::compound([
                    ("type", s("minecraft:noise")),
                    ("settings", s(settings)),
                    ("biome_source", source),
                ]),
            ),
        ])
    };
    let preset = |p: &str| {
        Tag::compound([
            ("type", s("minecraft:multi_noise")),
            ("preset", s(p)),
        ])
    };
    Tag::compound([
        (
            "minecraft:overworld",
            dimension(
                "minecraft:overworld",
                "minecraft:floating_islands",
                preset("minecraft:overworld"),
            ),
        ),
        (
            "minecraft:the_nether",
            dimension("minecraft:the_nether", "minecraft:nether", preset("minecraft:nether")),
        ),
        (
            "minecraft:the_end",
            dimension(
                "minecraft:the_end",
                "minecraft:end",
                Tag::compound([("type", s("minecraft:the_end"))]),
            ),
        ),
    ])
}

fn copy_dir_excluding_lock(src: &Path, dst: &Path) -> std::result::Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| format!("create {}: {e}", dst.display()))?;
    for entry in std::fs::read_dir(src).map_err(|e| format!("read {}: {e}", src.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        if name == "session.lock" {
            continue;
        }
        let from = entry.path();
        let to = dst.join(&name);
        let ft = entry.file_type().map_err(|e| e.to_string())?;
        if ft.is_dir() {
            copy_dir_excluding_lock(&from, &to)?;
        } else if ft.is_file() {
            std::fs::copy(&from, &to)
                .map_err(|e| format!("copy {} -> {}: {e}", from.display(), to.display()))?;
        }
    }
    Ok(())
}

fn build_stamp_edits(stamp: &PostOpenStamp) -> Vec<(glam::IVec3, String)> {
    let mut edits = Vec::new();
    match stamp {
        PostOpenStamp::StarterBlock => {
            edits.push((glam::IVec3::new(0, 64, 0), "minecraft:stone".into()));
        }
        PostOpenStamp::StarterPlatform => {
            for z in -2..=2 {
                for x in -2..=2 {
                    edits.push((glam::IVec3::new(x, 63, z), "minecraft:stone".into()));
                    edits.push((glam::IVec3::new(x, 64, z), "minecraft:grass_block".into()));
                }
            }
        }
        PostOpenStamp::FloatingSkyIsland => {
            // Cozy tapered floating sky island centered at (0, 64, 0) with grass top and oak tree.
            for y in 58..=64 {
                let radius: i32 = match y {
                    64 => 5,
                    63 => 5,
                    62 => 4,
                    61 => 3,
                    60 => 2,
                    59 => 1,
                    _ => 0,
                };
                let r2 = radius * radius + 2;
                for z in -radius..=radius {
                    for x in -radius..=radius {
                        if x * x + z * z <= r2 {
                            let block = if y == 64 {
                                "minecraft:grass_block"
                            } else if y == 63 {
                                "minecraft:dirt"
                            } else if (x + z + y).rem_euclid(3) == 0 {
                                "minecraft:cobblestone"
                            } else {
                                "minecraft:stone"
                            };
                            edits.push((glam::IVec3::new(x, y, z), block.into()));
                        }
                    }
                }
            }
            // Oak tree on the northeast side of the island at (2, 65..70, -1).
            let (tx, tz) = (2, -1);
            for y in 65..=69 {
                edits.push((glam::IVec3::new(tx, y, tz), "minecraft:oak_log".into()));
            }
            for dy in 0i32..=1 {
                for dz in -2i32..=2 {
                    for dx in -2i32..=2 {
                        if dx == 0 && dz == 0 && dy == 0 {
                            continue;
                        }
                        if dx.abs() == 2 && dz.abs() == 2 && (dy == 1 || (dx + dz) == 0) {
                            continue;
                        }
                        edits.push((
                            glam::IVec3::new(tx + dx, 68 + dy, tz + dz),
                            "minecraft:oak_leaves[persistent=true]".into(),
                        ));
                    }
                }
            }
            for dz in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx.abs() == 1 && dz.abs() == 1 {
                        continue;
                    }
                    edits.push((
                        glam::IVec3::new(tx + dx, 70, tz + dz),
                        "minecraft:oak_leaves[persistent=true]".into(),
                    ));
                }
            }
            edits.push((
                glam::IVec3::new(tx, 71, tz),
                "minecraft:oak_leaves[persistent=true]".into(),
            ));
        }
    }
    edits
}

impl Game<'_> {
    pub(crate) fn studio_window(&self) -> Option<&Arc<Window>> {
        self.window.as_ref()
    }

    pub(crate) fn studio_renderer(&self) -> Option<&Renderer> {
        self.renderer.as_ref()
    }

    pub(crate) fn studio_renderer_mut(&mut self) -> Option<&mut Renderer> {
        self.renderer.as_mut()
    }

    pub(crate) fn studio_is_in_world(&self) -> bool {
        self.title.is_none()
            && !self.shows_panorama()
            && self.player.is_some()
            && self.integrated_starting.is_none()
            && self.pending_entry.is_none()
    }

    pub(crate) fn studio_is_loading_overlay_active(&self) -> bool {
        self.pack_reload.is_some()
            || self.pending_pack_reload
            || self.rest_loader.is_some()
            || self.integrated_starting.is_some()
            || self.pending_entry.is_some()
    }

    pub(crate) fn studio_is_shader_pack_loading(&self) -> bool {
        self.renderer
            .as_ref()
            .is_some_and(|r| r.shader_pack_loading())
    }

    pub(crate) fn studio_active_world_dir(&self) -> Option<PathBuf> {
        if let Some(server) = &self.integrated {
            return Some(self.studio_game_dir.join("saves").join(&server.save_folder));
        }
        if self.studio_is_in_world() && !self.world_root.as_os_str().is_empty() {
            return Some(self.world_root.clone());
        }
        None
    }

    pub(crate) fn studio_active_world_name(&self) -> Option<String> {
        if let Some(server) = &self.integrated {
            return Some(server.world_name.clone());
        }
        self.studio_is_in_world().then(|| self.level.name.clone())
    }

    pub(crate) fn studio_game_dir(&self) -> &Path {
        self.studio_game_dir.as_path()
    }

    pub(crate) fn studio_resources_dir(&self) -> &Path {
        if self.ui.vanilla_root.as_os_str().is_empty() {
            self.options.resources.as_path()
        } else {
            self.ui.vanilla_root.as_path()
        }
    }

    pub(crate) fn studio_block_registry(&self) -> &'static BlockRegistry {
        self.pack.assets.registry
    }

    pub(crate) fn studio_assets_and_tables(
        &self,
    ) -> (
        &horizon_client_render::assets::Assets,
        &horizon_client_render::assets::RenderAssets,
        &horizon_client_render::mesher::MeshTables,
    ) {
        (
            &self.pack.assets,
            &self.pack.render,
            &self.pack.context.tables,
        )
    }

    pub(crate) fn studio_player_pose(&self) -> Option<(glam::DVec3, f32, f32)> {
        let p = self.player.as_ref()?;
        Some((
            glam::DVec3::new(p.position.x, p.position.y, p.position.z),
            self.yaw,
            self.pitch,
        ))
    }

    pub(crate) fn studio_set_player_pose(
        &mut self,
        pose_state: &mut StudioPoseState,
        pos: glam::DVec3,
        yaw: f32,
        pitch: f32,
        velocity: Option<glam::DVec3>,
    ) {
        if !pos.is_finite() || !yaw.is_finite() || !pitch.is_finite() {
            return;
        }
        let clamped_pitch = pitch.clamp(-90.0, 90.0);
        let velocity = velocity.filter(|v| v.is_finite());
        let now = Instant::now();
        let dt_secs = pose_state
            .last_at
            .map_or(1.0 / 60.0, |t| now.duration_since(t).as_secs_f64())
            .clamp(1.0 / 500.0, 0.25);
        let prev_pos = pose_state.last_pos.or_else(|| {
            self.player
                .as_ref()
                .map(|p| glam::DVec3::new(p.position.x, p.position.y, p.position.z))
        });
        let delta = prev_pos.map_or(glam::DVec3::ZERO, |prev| pos - prev);
        let horiz_dist = (delta.x * delta.x + delta.z * delta.z).sqrt();
        let teleport_snap =
            prev_pos.is_none() || delta.length_squared() > 16.0 || dt_secs >= 0.2;
        pose_state.last_pos = Some(pos);
        pose_state.last_at = Some(now);

        let dt_ticks = (dt_secs * 20.0).clamp(0.02, 2.0);
        let derived_vel_per_tick = if teleport_snap {
            glam::DVec3::ZERO
        } else {
            delta / dt_ticks
        };
        let new_pos = Vec3::new(pos.x, pos.y, pos.z);

        if let Some(p) = self.player.as_mut() {
            p.position = new_pos;
            p.yaw = yaw;
            p.head_yaw = yaw;
            p.pitch = clamped_pitch;
            p.fall_distance = 0.0;
            if let Some(vel) = velocity {
                p.velocity = Vec3::new(vel.x, vel.y, vel.z);
            } else if teleport_snap {
                p.velocity = Vec3::ZERO;
            } else {
                // Supply kinematic horizontal velocity in blocks/tick so any 20 Hz client tick
                // (`tick_player_model`) observes real horizontal walk distance and swings legs.
                p.velocity = Vec3::new(
                    derived_vel_per_tick.x.clamp(-2.0, 2.0),
                    0.0,
                    derived_vel_per_tick.z.clamp(-2.0, 2.0),
                );
            }
            let horiz_speed_tick = (derived_vel_per_tick.x * derived_vel_per_tick.x
                + derived_vel_per_tick.z * derived_vel_per_tick.z)
                .sqrt()
                .max(velocity.map_or(0.0, |v| (v.x * v.x + v.z * v.z).sqrt()));
            p.sprinting = !teleport_snap && horiz_speed_tick > 0.2;
        }
        self.yaw = yaw;
        self.pitch = clamped_pitch;
        self.previous_position = new_pos;

        // Keep the 3rd-person player model synchronized at full render framerate (e.g. 120 FPS)
        // while preserving C0-continuous walk-cycle leg swing across 20 Hz tick boundaries.
        if self.player.is_some() {
            if self.player_model.is_none()
                && let Some(kind) = self.res.player_type().clone()
            {
                let mut m = horizon_client::mobs::Mob::new(0, kind, new_pos, yaw);
                m.head_pitch = clamped_pitch;
                self.player_model = Some(m);
            }
            let alpha = self.own_player_alpha() as f32;
            let paused = self.pause || !self.clock.runs_normally();
            if let Some(m) = self.player_model.as_mut() {
                let crouch_drop = if m.extra.crouching { 0.125 } else { 0.0 };
                let model_pos = Vec3::new(new_pos.x, new_pos.y - crouch_drop, new_pos.z);
                m.previous = model_pos;
                m.position = model_pos;
                m.yaw = yaw;
                m.previous_yaw = yaw;
                m.head_yaw = yaw;
                m.previous_head_yaw = yaw;
                m.head_pitch = clamped_pitch;
                m.previous_head_pitch = clamped_pitch;
                if teleport_snap {
                    m.body_yaw = yaw;
                    m.previous_body_yaw = yaw;
                    m.limb_speed = 0.0;
                    m.previous_limb_speed = 0.0;
                    m.limb_position = 0.0;
                } else {
                    let wrap_deg = |a: f32| {
                        let mut d = a % 360.0;
                        if d >= 180.0 {
                            d -= 360.0;
                        }
                        if d < -180.0 {
                            d += 360.0;
                        }
                        d
                    };
                    let mut target_body = yaw;
                    if horiz_dist > 1e-4 {
                        let walk_yaw = (delta.z.atan2(delta.x) as f32).to_degrees() - 90.0;
                        let facing = wrap_deg(yaw - walk_yaw).abs();
                        target_body = if 95.0 < facing && facing < 265.0 {
                            walk_yaw - 180.0
                        } else {
                            walk_yaw
                        };
                    }
                    let turn_factor = (1.0 - 0.7_f32.powf(dt_ticks as f32)).clamp(0.0, 1.0);
                    m.body_yaw += wrap_deg(target_body - m.body_yaw) * turn_factor;
                    let diff = wrap_deg(yaw - m.body_yaw);
                    if diff.abs() > 50.0 {
                        m.body_yaw += diff - diff.signum() * 50.0;
                    }
                    m.previous_body_yaw = m.body_yaw;

                    let blocks_per_tick = if horiz_dist > 1e-5 {
                        (horiz_dist / dt_ticks) as f32
                    } else {
                        velocity
                            .map_or(0.0, |v| (v.x * v.x + v.z * v.z).sqrt() as f32)
                    };
                    let target_limb_speed = (blocks_per_tick * 4.0).min(1.0);
                    let limb_ease = (1.0 - 0.6_f32.powf(dt_ticks as f32)).clamp(0.0, 1.0);
                    let old_walk_pos = m.limb_position - m.limb_speed * (1.0 - alpha);
                    m.limb_speed += (target_limb_speed - m.limb_speed) * limb_ease;
                    m.previous_limb_speed = m.limb_speed;
                    m.limb_position = old_walk_pos + m.limb_speed * (1.0 - alpha);
                    if paused {
                        m.limb_position += m.limb_speed * (dt_ticks as f32);
                    }
                }
            }
        }

        // Non-blocking sync to the integrated server's authoritative owner guest record so
        // chunk streaming, tickets, and server-side collision validation track the player
        // cleanly without stalling the 120 FPS render loop or rubber-banding the client.
        if let Some(server) = &self.integrated {
            let pos_arr = [pos.x, pos.y, pos.z];
            let vel_arr = velocity.map(|v| [v.x, v.y, v.z]);
            let _ = server.post(move |g| {
                let v = Vec3::new(pos_arr[0], pos_arr[1], pos_arr[2]);
                let owner = g.serving.as_ref().map(|s| s.owner);
                if let Some(host) = g.lan.as_mut()
                    && let Some(i) = host
                        .hub
                        .guests
                        .iter()
                        .position(|guest| Some(guest.uuid) == owner)
                {
                    host.hub.guests.update(i, |guest| {
                        guest.accept_move(pos_arr);
                        guest.first_good = pos_arr;
                        guest.last_reported = (pos_arr, [yaw, clamped_pitch]);
                        guest.yaw = yaw;
                        guest.pitch = clamped_pitch;
                        guest.head_yaw = yaw;
                        guest.moved = true;
                        if let Some((id, _)) = guest.awaiting_teleport {
                            guest.awaiting_teleport = Some((id, pos_arr));
                        }
                        guest.above_ground_ticks = 0;
                        guest.client_is_floating = false;
                        if let Some(m) = guest.motion.as_mut() {
                            m.position = v;
                            m.yaw = yaw;
                            m.head_yaw = yaw;
                            m.pitch = clamped_pitch;
                            m.fall_distance = 0.0;
                            if let Some([vx, vy, vz]) = vel_arr {
                                m.velocity = Vec3::new(vx, vy, vz);
                            }
                        }
                    });
                } else if let Some(p) = g.player.as_mut() {
                    p.position = v;
                    p.yaw = yaw;
                    p.head_yaw = yaw;
                    p.pitch = clamped_pitch;
                    p.fall_distance = 0.0;
                    if let Some([vx, vy, vz]) = vel_arr {
                        p.velocity = Vec3::new(vx, vy, vz);
                    }
                    g.previous_position = v;
                    g.yaw = yaw;
                    g.pitch = clamped_pitch;
                }
            });
        }
    }

    pub(crate) fn studio_get_block_state(&self, cell: glam::IVec3) -> String {
        let state_id = self.world.block(cell.x, cell.y, cell.z);
        format_block_state(self.pack.assets.registry, state_id)
    }

    pub(crate) fn studio_is_block_solid(&self, cell: glam::IVec3) -> bool {
        let state_id = self.world.block(cell.x, cell.y, cell.z);
        if state_id == self.world.air {
            return false;
        }
        let facts = self.res.facts().get(state_id);
        if facts.replaceable
            || (facts.fluid != horizon_client::blocks::Fluid::None && !facts.waterlogged)
        {
            return false;
        }
        facts.full_collision || self.collision.may_collide(state_id)
    }

    pub(crate) fn studio_is_chunk_loaded(&self, cx: i32, cz: i32) -> bool {
        self.world.chunks.contains_key(&(cx, cz))
    }

    pub(crate) fn studio_time_of_day(&self) -> i64 {
        self.world.day_time
    }

    pub(crate) fn studio_atlas_white_uv(&self) -> [f32; 4] {
        let r = self
            .gui
            .atlas
            .sprites
            .get("horizon/white")
            .copied()
            .unwrap_or_else(|| self.gui.atlas.font.white());
        let cu = (r.u0 + r.u1) * 0.5;
        let cv = (r.v0 + r.v1) * 0.5;
        [cu, cv, cu, cv]
    }

    pub(crate) fn studio_atlas_sprite_uv(&self, sprite_key: &str) -> Option<[f32; 4]> {
        let r = self.gui.atlas.sprites.get(sprite_key).copied()?;
        Some([r.u0, r.v0, r.u1, r.v1])
    }

    pub(crate) fn studio_register_dynamic_sprite(
        &mut self,
        namespace: &str,
        path: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Option<[f32; 4]> {
        let full = format!("{namespace}:{path}");
        let id = mod_api::Identifier::parse(&full).ok()?;
        let res = match self.dynamic_textures.create(
            &mut self.gui.atlas,
            Some(namespace),
            &id,
            [width, height],
            rgba,
        ) {
            Ok(()) => Ok(()),
            Err(mod_api::DynamicTextureError::NameTaken) => self.dynamic_textures.update(
                &mut self.gui.atlas,
                Some(namespace),
                &id,
                [width, height],
                rgba,
            ),
            Err(err) => Err(err),
        };
        if let Err(err) = res {
            log::warn!("Studio: failed to register dynamic sprite `{full}` ({width}x{height}): {err:?}");
            return None;
        }
        let r = self.gui.atlas.sprites.get(&full).copied()?;
        Some([r.u0, r.v0, r.u1, r.v1])
    }

    pub(crate) fn studio_entity_preview_mesh(
        &self,
        kind: &str,
    ) -> Option<(Vec<horizon_client::mesher::Vertex>, [f32; 3], [f32; 3])> {
        self.studio_entity_posed_mesh(kind, StudioMobPose::default())
    }

    pub(crate) fn studio_entity_posed_mesh(
        &self,
        kind: &str,
        pose: StudioMobPose,
    ) -> Option<(Vec<horizon_client::mesher::Vertex>, [f32; 3], [f32; 3])> {
        let normalized = normalize_namespaced_id(kind)?;
        let mut mob = self
            .prepare_gui_entity(&mod_api::GuiEntity::Kind {
                kind: normalized,
                data: Compound::new(),
            })
            .ok()?;
        let (pose, whole_ticks, partial) = sanitize_mob_pose(pose);
        mob.previous = mob.position;
        mob.yaw = pose.body_yaw;
        mob.previous_yaw = pose.body_yaw;
        mob.body_yaw = pose.body_yaw;
        mob.previous_body_yaw = pose.body_yaw;
        mob.head_yaw = pose.head_yaw;
        mob.previous_head_yaw = pose.head_yaw;
        mob.head_pitch = pose.head_pitch;
        mob.previous_head_pitch = pose.head_pitch;
        mob.limb_speed = pose.limb_speed;
        mob.previous_limb_speed = pose.limb_speed;
        // Compensate for `anim::walk_position`'s `limb_position - limb_speed * (1.0 - partial)`
        // so `pose.limb_position` is preserved verbatim at any fractional `age_ticks`.
        mob.limb_position = pose.limb_position + pose.limb_speed * (1.0 - partial);
        mob.anim.attack_anim = pose.attack_progress;
        mob.anim.attack_anim_o = pose.attack_progress;
        if mob.species() == horizon_client::mobs::Species::IronGolem
            && pose.attack_progress > 0.0
            && pose.attack_progress < 1.0
        {
            mob.extra.anim_ticks =
                ((1.0 - pose.attack_progress) * 10.0).ceil().clamp(1.0, 10.0) as i32;
        }
        mob.age = whole_ticks;
        mob.extra.crouching = pose.crouching;
        if pose.crouching {
            mob.extra.avatar_pose = horizon_client::pose::Pose::Crouching;
        }
        mob.extra.model_scale = 0.0;
        let mut verts = Vec::new();
        let p = mob.position;
        self.gui_entity_geometry_at(&mob, partial, glam::DVec3::new(p.x, p.y, p.z), &mut verts);
        if verts.is_empty() {
            return None;
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for v in &verts {
            for axis in 0..3 {
                if v.pos[axis].is_finite() {
                    min[axis] = min[axis].min(v.pos[axis]);
                    max[axis] = max[axis].max(v.pos[axis]);
                }
            }
        }
        if !min.iter().chain(max.iter()).all(|x| x.is_finite()) {
            return None;
        }
        Some((verts, min, max))
    }

    pub(crate) fn studio_list_items(&self) -> Vec<StudioItemInfo> {
        let mut ids = BTreeSet::new();
        let items = self.res.items();
        for id in items
            .items
            .keys()
            .chain(items.registry_order.iter())
            .chain(items.order.iter())
        {
            if let Some(norm) = normalize_non_air_item_id(Some(id)) {
                ids.insert(norm);
            }
        }
        let models = &self.pack.item_renderer.models;
        for id in models.definitions.keys().chain(models.prototypes.keys()) {
            if let Some(norm) = normalize_non_air_item_id(Some(id)) {
                ids.insert(norm);
            }
        }
        ids.into_iter()
            .map(|id| {
                let display_name = self.studio_format_item_display_name(&id);
                StudioItemInfo { id, display_name }
            })
            .collect()
    }

    fn studio_format_item_display_name(&self, id: &str) -> String {
        let key = self.item_description_key(id);
        if let Some(name) = self.pack.names.get(&key).filter(|n| !n.trim().is_empty()) {
            return name.to_owned();
        }
        if horizon_client::lang::has(&key) {
            let translated = horizon_client::lang::get(&key);
            if !translated.trim().is_empty() && translated != key {
                return translated;
            }
        }
        humanize_item_id(id)
    }

    pub(crate) fn studio_list_painting_variants(&self) -> Vec<StudioPaintingVariant> {
        let mut out: Vec<StudioPaintingVariant> = self
            .painting_variants
            .all
            .iter()
            .filter_map(|v| {
                let id = normalize_namespaced_id(&v.id)?;
                Some(StudioPaintingVariant {
                    id,
                    width: v.width,
                    height: v.height,
                })
            })
            .collect();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out.dedup_by(|a, b| a.id == b.id);
        out
    }

    pub(crate) fn studio_item_preview_mesh(
        &self,
        item_id: &str,
    ) -> Option<(Vec<horizon_client::mesher::Vertex>, [f32; 3], [f32; 3])> {
        use horizon_assets::item_model::DisplayContext;
        let normalized = normalize_non_air_item_id(Some(item_id))?;
        let stack = ItemStack::new(&normalized, 1);
        let mut resolved = None;
        for ctx in [
            DisplayContext::Fixed,
            DisplayContext::Ground,
            DisplayContext::None,
        ] {
            let state = self.resolve_item(&stack, ctx, None, 0);
            if !state.is_empty() {
                resolved = Some(state);
                break;
            }
        }
        let state = resolved?;
        let mut verts = Vec::new();
        let mut sink = PreviewItemSink { out: &mut verts };
        state.submit(
            &self.pack.item_renderer,
            &self.gui.atlas.sprites,
            &self.item_host(),
            glam::Mat4::IDENTITY,
            &mut sink,
        );
        if verts.is_empty() {
            return None;
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for v in &verts {
            for axis in 0..3 {
                if v.pos[axis].is_finite() {
                    min[axis] = min[axis].min(v.pos[axis]);
                    max[axis] = max[axis].max(v.pos[axis]);
                }
            }
        }
        if !min.iter().chain(max.iter()).all(|x| x.is_finite()) {
            return None;
        }
        let center = [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ];
        for v in &mut verts {
            for axis in 0..3 {
                v.pos[axis] -= center[axis];
            }
        }
        for axis in 0..3 {
            min[axis] -= center[axis];
            max[axis] -= center[axis];
        }
        Some((verts, min, max))
    }

    pub(crate) fn studio_set_editor_paused(&mut self, paused: bool) {
        self.studio_editor_paused = paused;
        let effective = self.pauses_game();
        self.pause = effective;
        if let Some(server) = &self.integrated {
            server.set_paused(effective);
        }
    }

    pub(crate) fn studio_set_viewport_rect(&mut self, x: f64, y: f64, w: u32, h: u32) {
        self.view_at = [x.max(0.0).round() as u32, y.max(0.0).round() as u32];
        let w = w.max(1);
        let h = h.max(1);
        if let Some(renderer) = &mut self.renderer
            && (renderer.config.width != w || renderer.config.height != h)
        {
            renderer.resize(w, h);
        }
    }

    pub(crate) fn studio_clear_held_inputs(&mut self) {
        self.keys.clear();
        self.physical_keys.clear();
        self.rejected_keys.clear();
        self.native_input.mappings.set_all_up();
        self.modifiers = winit::keyboard::ModifiersState::empty();
        let options = [self.settings.toggle_crouch, self.settings.toggle_sprint];
        for slot in [0usize, 1usize] {
            self.toggles.0[slot].set_down(false, false);
            self.toggles.key(
                slot,
                horizon_client::keymapping::KeyAction::Release,
                false,
                options[slot],
            );
            self.sync_toggle(slot);
        }
        self.left = false;
        self.right = false;
        self.stop_mining();
        self.reset_inventory_clicks();
        self.studio.rmb_down = false;
        if let Some(p) = self.player.as_mut() {
            p.velocity.x = 0.0;
            p.velocity.z = 0.0;
        }
    }

    pub(crate) fn studio_set_cursor_captured(&mut self, captured: bool) {
        self.studio_allow_cursor_capture = captured;
        if !captured {
            self.studio_clear_held_inputs();
        } else if self.window.as_ref().is_some_and(|w| w.has_focus()) {
            self.focused = true;
        }
        self.capture(captured);
    }

    pub(crate) fn studio_list_world_projects(&self) -> Vec<StudioWorldProjectInfo> {
        let saves = self.studio_game_dir.join("saves");
        let Ok(entries) = std::fs::read_dir(&saves) else {
            return Vec::new();
        };
        let mut projects = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let Some(folder_name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let has_level = path.join("level.dat").is_file();
            let has_studio_dir = path.join("studio").is_dir();
            if !has_level && !has_studio_dir {
                continue;
            }
            let display_name = horizon_client::save::Level::read(&path)
                .map(|l| l.name)
                .filter(|n| !n.trim().is_empty())
                .unwrap_or_else(|| folder_name.clone());
            projects.push(StudioWorldProjectInfo {
                folder_name,
                display_name,
                path,
                has_studio_dir,
            });
        }
        projects.sort_by(|a, b| a.folder_name.cmp(&b.folder_name));
        projects
    }

    pub(crate) fn studio_close_world_sync(&mut self) {
        self.studio_pending_post_open = None;
        self.studio_editor_paused = false;
        self.studio_allow_cursor_capture = false;
        self.capture(false);
        self.pending_entry = None;
        if let Some(starting) = self.integrated_starting.take() {
            let _ = starting.handle.stop();
        }
        if self.integrated.is_some() || self.remote.is_some() || self.pending_save.is_some() {
            if self.pending_save.is_none() {
                let _ = self.close_world();
            }
            let deadline = Instant::now() + Duration::from_secs(30);
            while self.pending_save.is_some() && Instant::now() < deadline {
                match self.poll_closing_save() {
                    Ok(true) => break,
                    Ok(false) => std::thread::sleep(Duration::from_millis(2)),
                    Err(e) => {
                        log::warn!("Studio: error while closing world: {e}");
                        self.pending_save = None;
                        break;
                    }
                }
            }
        }
        self.capture(false);
    }

    pub(crate) fn studio_create_and_open_world_project(
        &mut self,
        req: StudioWorldProjectRequest,
    ) -> std::result::Result<PathBuf, String> {
        validate_folder_name(&req.folder_name)?;
        self.studio_close_world_sync();

        let saves_dir = self.studio_game_dir.join("saves");
        std::fs::create_dir_all(&saves_dir).map_err(|e| e.to_string())?;
        let world_dir = saves_dir.join(&req.folder_name);

        let mut opts = WorldOptions::default();
        opts.commands = Some(req.allow_commands);
        if req.freeze_time_and_weather {
            use horizon_client::gamerules::Value;
            opts.rules.set("advance_time", Value::Bool(false));
            opts.rules.set("advance_weather", Value::Bool(false));
        }

        let mut pending_stamp: Option<PostOpenStamp> = None;

        match req.template {
            StudioWorldTemplate::VanillaOverworld { seed, structures } => {
                opts.world_type = horizon_client::save::WorldPreset::Normal;
                opts.structures = structures;
                std::fs::create_dir_all(world_dir.join("studio")).map_err(|e| e.to_string())?;
                self.open_world(
                    &req.folder_name,
                    Some(&req.display_name),
                    Some(seed),
                    req.creative,
                    Some(&opts),
                )
                .map_err(|e| e.to_string())?;
            }
            StudioWorldTemplate::Superflat {
                seed,
                layers,
                biome,
                structures,
            } => {
                opts.world_type = horizon_client::save::WorldPreset::Flat;
                opts.structures = structures;
                opts.flat_settings = Some(FlatSettings {
                    biome: if biome.trim().is_empty() {
                        "minecraft:plains".into()
                    } else {
                        biome
                    },
                    features: false,
                    lakes: false,
                    layers: layers
                        .into_iter()
                        .map(|(block, height)| FlatLayer {
                            block,
                            height: height.min(4064) as i32,
                        })
                        .collect(),
                    structure_overrides: if structures {
                        Some(vec![
                            "minecraft:strongholds".into(),
                            "minecraft:villages".into(),
                        ])
                    } else {
                        Some(Vec::new())
                    },
                });
                std::fs::create_dir_all(world_dir.join("studio")).map_err(|e| e.to_string())?;
                self.open_world(
                    &req.folder_name,
                    Some(&req.display_name),
                    Some(seed),
                    req.creative,
                    Some(&opts),
                )
                .map_err(|e| e.to_string())?;
            }
            StudioWorldTemplate::EmptyVoid {
                seed,
                starter_platform,
            } => {
                opts.world_type = horizon_client::save::WorldPreset::Flat;
                opts.structures = false;
                opts.flat_settings = Some(FlatSettings {
                    biome: "minecraft:the_void".into(),
                    features: false,
                    lakes: false,
                    layers: Vec::new(),
                    structure_overrides: Some(Vec::new()),
                });
                pending_stamp = Some(if starter_platform {
                    PostOpenStamp::StarterPlatform
                } else {
                    PostOpenStamp::StarterBlock
                });
                std::fs::create_dir_all(world_dir.join("studio")).map_err(|e| e.to_string())?;
                self.open_world(
                    &req.folder_name,
                    Some(&req.display_name),
                    Some(seed),
                    req.creative,
                    Some(&opts),
                )
                .map_err(|e| e.to_string())?;
            }
            StudioWorldTemplate::FloatingIslands {
                seed,
                single_island_in_void,
            } => {
                if single_island_in_void {
                    opts.world_type = horizon_client::save::WorldPreset::Flat;
                    opts.structures = false;
                    opts.flat_settings = Some(FlatSettings {
                        biome: "minecraft:plains".into(),
                        features: false,
                        lakes: false,
                        layers: Vec::new(),
                        structure_overrides: Some(Vec::new()),
                    });
                    pending_stamp = Some(PostOpenStamp::FloatingSkyIsland);
                } else {
                    opts.world_type = horizon_client::save::WorldPreset::Normal;
                    opts.structures = true;
                    opts.preset_dimensions = Some(floating_islands_dimensions_tag());
                }
                std::fs::create_dir_all(world_dir.join("studio")).map_err(|e| e.to_string())?;
                self.open_world(
                    &req.folder_name,
                    Some(&req.display_name),
                    Some(seed),
                    req.creative,
                    Some(&opts),
                )
                .map_err(|e| e.to_string())?;
            }
            StudioWorldTemplate::ImportMca { source_path } => {
                if !source_path.exists() {
                    return Err(format!(
                        "import source does not exist: {}",
                        source_path.display()
                    ));
                }
                std::fs::create_dir_all(&world_dir).map_err(|e| e.to_string())?;
                if source_path.is_file() {
                    let region_dir = world_dir
                        .join("dimensions")
                        .join("minecraft")
                        .join("overworld")
                        .join("region");
                    std::fs::create_dir_all(&region_dir).map_err(|e| e.to_string())?;
                    let file_name = source_path
                        .file_name()
                        .ok_or_else(|| "import file has no filename".to_owned())?;
                    std::fs::copy(&source_path, region_dir.join(file_name))
                        .map_err(|e| e.to_string())?;
                    opts.world_type = horizon_client::save::WorldPreset::Flat;
                    opts.structures = false;
                    opts.flat_settings = Some(FlatSettings {
                        biome: "minecraft:plains".into(),
                        features: false,
                        lakes: false,
                        layers: Vec::new(),
                        structure_overrides: Some(Vec::new()),
                    });
                    opts.write_world_gen(&world_dir, 0)
                        .map_err(|e| e.to_string())?;
                } else {
                    let is_world_dir = source_path.join("level.dat").is_file()
                        || source_path.join("dimensions").is_dir()
                        || source_path.join("region").is_dir();
                    if is_world_dir {
                        copy_dir_excluding_lock(&source_path, &world_dir)?;
                    } else {
                        let region_dir = world_dir
                            .join("dimensions")
                            .join("minecraft")
                            .join("overworld")
                            .join("region");
                        std::fs::create_dir_all(&region_dir).map_err(|e| e.to_string())?;
                        for entry in std::fs::read_dir(&source_path).map_err(|e| e.to_string())? {
                            let entry = entry.map_err(|e| e.to_string())?;
                            let p = entry.path();
                            if p.extension().is_some_and(|ext| ext == "mca") {
                                std::fs::copy(&p, region_dir.join(entry.file_name()))
                                    .map_err(|e| e.to_string())?;
                            }
                        }
                        opts.write_world_gen(&world_dir, 0)
                            .map_err(|e| e.to_string())?;
                    }
                }
                std::fs::create_dir_all(world_dir.join("studio")).map_err(|e| e.to_string())?;
                self.open_world(
                    &req.folder_name,
                    Some(&req.display_name),
                    None,
                    req.creative,
                    None,
                )
                .map_err(|e| e.to_string())?;
            }
        }

        if pending_stamp.is_some() || req.freeze_time_and_weather {
            self.studio_pending_post_open = Some(PendingPostOpen {
                stamp: pending_stamp,
                freeze_time_and_weather: req.freeze_time_and_weather,
                ticks_waited: 0,
            });
        }
        Ok(world_dir)
    }

    pub(crate) fn studio_open_world_project(
        &mut self,
        folder_name: &str,
    ) -> std::result::Result<PathBuf, String> {
        validate_folder_name(folder_name)?;
        let world_dir = self.studio_game_dir.join("saves").join(folder_name);
        if !world_dir.is_dir() {
            return Err(format!("world project `{folder_name}` does not exist"));
        }
        self.studio_close_world_sync();
        std::fs::create_dir_all(world_dir.join("studio")).map_err(|e| e.to_string())?;
        self.open_world(folder_name, None, None, false, None)
            .map_err(|e| e.to_string())?;
        Ok(world_dir)
    }

    pub(super) fn studio_tick_pending_post_open(&mut self) {
        let Some(mut pending) = self.studio_pending_post_open.take() else {
            return;
        };
        if !self.studio_is_in_world() || self.integrated.is_none() {
            self.studio_pending_post_open = Some(pending);
            return;
        }
        // Wait until the origin chunk (0, 0) is loaded on the server before stamping.
        let origin_loaded = self
            .integrated
            .as_ref()
            .and_then(|s| s.call(|g| g.in_owner_level(|g| g.world.chunks.contains_key(&(0, 0)))))
            .unwrap_or(false);
        if !origin_loaded && pending.ticks_waited < 120 {
            pending.ticks_waited += 1;
            self.studio_pending_post_open = Some(pending);
            return;
        }
        if let Some(stamp) = &pending.stamp {
            let edits = build_stamp_edits(stamp);
            if let Err(err) = self.studio_bulk_edit_blocks(&edits) {
                log::warn!("Studio: failed to stamp world template: {err}");
            }
            let _ = self.studio_run_command("tp @s 0.5 65.5 0.5");
            let _ = self.studio_run_command("setworldspawn 0 65 0");
        }
        if pending.freeze_time_and_weather {
            let _ = self.studio_run_command("gamerule advance_time false");
            let _ = self.studio_run_command("gamerule advance_weather false");
            let _ = self.studio_run_command("weather clear");
            let _ = self.studio_run_command("time set 6000");
        }
    }

    pub(crate) fn studio_bulk_edit_blocks(
        &mut self,
        edits: &[(glam::IVec3, String)],
    ) -> std::result::Result<Vec<(glam::IVec3, String, String)>, String> {
        if edits.is_empty() {
            return Ok(Vec::new());
        }
        let registry = self.pack.assets.registry;
        let mut runs = Vec::with_capacity(edits.len());
        for (pos, state_str) in edits {
            let state_id = parse_block_state(registry, state_str)?;
            runs.push(Run {
                x: pos.x,
                z: pos.z,
                y0: pos.y,
                y1: pos.y,
                state: state_id.0,
                only: None,
            });
        }
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for block editing".to_owned())?;
        let tracked = server
            .call(move |g| {
                g.in_owner_level(|g| {
                    let out = g.world.edit_runs(&runs, |_, _| true, |_| true);
                    for &((x, y, z), old, new) in &out.tracked {
                        let old_name = g.res.facts().get(BlockStateId(old)).name.clone();
                        let new_name = g.res.facts().get(BlockStateId(new)).name.clone();
                        if old_name != new_name {
                            let removed = g.world.block_entities.remove(&(x, y, z));
                            if removed.is_some() && &*old_name == "minecraft:jukebox" {
                                g.jukebox_removed([x, y, z]);
                            }
                            let nf = g.res.facts().get(BlockStateId(new));
                            if (nf.block_entity || BlockEntity::for_block(&nf.name).is_some())
                                && let Some(be) = g.new_block_entity_for_state(BlockStateId(new))
                            {
                                g.world.block_entities.insert((x, y, z), be);
                            }
                        }
                    }
                    out.tracked
                })
            })
            .ok_or_else(|| "integrated server did not respond to bulk_edit_blocks".to_owned())?;

        let deltas = tracked
            .into_iter()
            .map(|((x, y, z), old, new)| {
                (
                    glam::IVec3::new(x, y, z),
                    format_block_state(registry, BlockStateId(old)),
                    format_block_state(registry, BlockStateId(new)),
                )
            })
            .collect();
        Ok(deltas)
    }

    pub(crate) fn studio_bulk_edit_blocks_fast(
        &mut self,
        edits: &[(glam::IVec3, String)],
    ) -> std::result::Result<usize, String> {
        if edits.is_empty() {
            return Ok(0);
        }
        if self.integrated.is_none() {
            return Err("no active integrated server for block editing".to_owned());
        }
        let registry = self.pack.assets.registry;
        let mut runs = Vec::with_capacity(edits.len());
        for (pos, state_str) in edits {
            let state_id = parse_block_state(registry, state_str)?;
            runs.push(Run {
                x: pos.x,
                z: pos.z,
                y0: pos.y,
                y1: pos.y,
                state: state_id.0,
                only: None,
            });
        }
        let count = runs.len();
        // Optimistically update resident client chunks immediately so O(1) collision queries
        // and chunk remeshing reflect the edit on the same frame. When the integrated server
        // broadcasts the authoritative `bulk_log` chunk packet, `take_resent_column` detects
        // unchanged sections and avoids redundant remeshing.
        let _ = self.world.edit_runs(&runs, |_, _| true, |_| false);
        let posted = self.integrated.as_ref().is_some_and(|server| {
            server.post(move |g| {
                g.in_owner_level(|g| {
                    let facts = g.res.facts();
                    let out = g.world.edit_runs(
                        &runs,
                        |_, _| true,
                        |s| {
                            let f = facts.get(BlockStateId(s));
                            f.block_entity || BlockEntity::for_block(&f.name).is_some()
                        },
                    );
                    for &((x, y, z), old, new) in &out.tracked {
                        let old_name = g.res.facts().get(BlockStateId(old)).name.clone();
                        let new_name = g.res.facts().get(BlockStateId(new)).name.clone();
                        if old_name != new_name {
                            let removed = g.world.block_entities.remove(&(x, y, z));
                            if removed.is_some() && &*old_name == "minecraft:jukebox" {
                                g.jukebox_removed([x, y, z]);
                            }
                            let nf = g.res.facts().get(BlockStateId(new));
                            if (nf.block_entity || BlockEntity::for_block(&nf.name).is_some())
                                && let Some(be) =
                                    g.new_block_entity_for_state(BlockStateId(new))
                            {
                                g.world.block_entities.insert((x, y, z), be);
                            }
                        }
                    }
                });
            })
        });
        if !posted {
            return Err("integrated server is no longer accepting block edits".to_owned());
        }
        Ok(count)
    }

    pub(crate) fn studio_raycast_world(
        &self,
        origin: glam::DVec3,
        dir: glam::DVec3,
        max_dist: f64,
    ) -> Option<StudioRaycastHit> {
        if !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist <= 0.0 {
            return None;
        }
        let len = dir.length();
        if len <= 1e-9 {
            return None;
        }
        let unit = dir / len;
        let hit = self.clip_ray(origin.to_array(), unit.to_array(), max_dist)?;
        let state_id = self.world.block(hit.pos[0], hit.pos[1], hit.pos[2]);
        let block_state = format_block_state(self.pack.assets.registry, state_id);
        let distance = glam::DVec3::from_array(hit.point).distance(origin);
        Some(StudioRaycastHit {
            cell: glam::IVec3::from_array(hit.pos),
            normal: glam::IVec3::from_array(hit.face),
            block_state,
            distance,
        })
    }

    pub(crate) fn studio_list_entities(&self) -> Vec<StudioEntityInfo> {
        let mut out = Vec::with_capacity(
            self.mobs.len()
                + self.others.len()
                + self.armor_stands.len()
                + self.item_frames.len()
                + self.paintings.len(),
        );
        for m in &self.mobs {
            out.push(StudioEntityInfo {
                id: m.id,
                kind: m.kind.id.clone(),
                custom_name: m.custom_name.clone(),
                position: glam::DVec3::new(m.position.x, m.position.y, m.position.z),
                yaw: m.yaw,
                pitch: m.head_pitch,
                is_mob: true,
            });
        }
        for s in &self.armor_stands {
            out.push(StudioEntityInfo {
                id: s.id,
                kind: "minecraft:armor_stand".into(),
                custom_name: s.custom_name.as_ref().map(|t| t.plain()),
                position: glam::DVec3::new(s.position.x, s.position.y, s.position.z),
                yaw: s.yaw,
                pitch: s.pitch,
                is_mob: false,
            });
        }
        for f in &self.item_frames {
            let (lo, hi) = f.bounds();
            let (yaw, pitch) = item_frame_yaw_pitch(f.facing);
            out.push(StudioEntityInfo {
                id: f.id,
                kind: f.kind().to_owned(),
                custom_name: f
                    .custom_name
                    .as_ref()
                    .map(|t| horizon_client::entity_nbt::name_text(t).plain()),
                position: glam::DVec3::new(
                    (lo[0] + hi[0]) * 0.5,
                    (lo[1] + hi[1]) * 0.5,
                    (lo[2] + hi[2]) * 0.5,
                ),
                yaw,
                pitch,
                is_mob: false,
            });
        }
        for p in &self.paintings {
            let (lo, hi) = p.bounds();
            out.push(StudioEntityInfo {
                id: p.id,
                kind: "minecraft:painting".into(),
                custom_name: None,
                position: glam::DVec3::new(
                    (lo[0] + hi[0]) * 0.5,
                    (lo[1] + hi[1]) * 0.5,
                    (lo[2] + hi[2]) * 0.5,
                ),
                yaw: f32::from(p.facing & 3) * 90.0,
                pitch: 0.0,
                is_mob: false,
            });
        }
        for o in &self.others {
            out.push(StudioEntityInfo {
                id: o.id,
                kind: o.kind.clone(),
                custom_name: None,
                position: glam::DVec3::new(o.position.x, o.position.y, o.position.z),
                yaw: o.yaw,
                pitch: o.pitch,
                is_mob: false,
            });
        }
        out
    }

    pub(crate) fn studio_summon_entity(
        &mut self,
        kind: &str,
        pos: glam::DVec3,
        custom_name: Option<&str>,
    ) -> std::result::Result<u32, String> {
        let mut nbt = Compound::new();
        if let Some(name) = custom_name {
            nbt.insert("CustomName".into(), Tag::String(name.into()));
            nbt.insert("CustomNameVisible".into(), Tag::Byte(1));
        }
        self.studio_summon_entity_nbt(kind, pos, nbt)
    }

    pub(crate) fn studio_summon_entity_nbt(
        &mut self,
        kind: &str,
        pos: glam::DVec3,
        nbt: Compound,
    ) -> std::result::Result<u32, String> {
        if !pos.is_finite() {
            return Err(format!("summon_entity_nbt position must be finite: {pos}"));
        }
        let kind_id = normalize_namespaced_id(kind)
            .ok_or_else(|| "summon_entity_nbt kind cannot be empty".to_owned())?;
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for summon_entity_nbt".to_owned())?;
        let pos_arr = pos.to_array();
        server
            .call(move |g| {
                g.in_owner_level(|g| {
                    let dim_id = g.dim.id();
                    g.summon(dim_id, &kind_id, pos_arr, nbt)
                })
            })
            .flatten()
            .ok_or_else(|| format!("failed to summon entity `{kind}` at {pos}"))
    }

    pub(crate) fn studio_summon_painting(
        &mut self,
        support_cell: glam::IVec3,
        facing: glam::IVec3,
        variant: &str,
    ) -> std::result::Result<u32, String> {
        let (summon_pos, hang_arr, facing_2d, nbt) =
            build_painting_nbt(support_cell, facing, variant)?;
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for summon_painting".to_owned())?;
        let (id, resolved_variant, width, height) = server
            .call(move |g| {
                g.in_owner_level(|g| {
                    let dim_id = g.dim.id();
                    let id = g.summon(dim_id, "minecraft:painting", summon_pos, nbt)?;
                    g.world.mark_dirty((hang_arr[0] >> 4, hang_arr[2] >> 4));
                    let p = g.paintings.iter().find(|p| p.id == id)?;
                    Some((id, p.variant.to_string(), p.width, p.height))
                })
            })
            .flatten()
            .ok_or_else(|| {
                format!("failed to summon painting `{variant}` on {support_cell} facing {facing}")
            })?;
        // Mirror immediately on the local client so the painting renders on the next frame
        // even while Editor Mode is paused; `spawn_remote_object` deduplicates by id once synced.
        self.paintings.retain(|p| p.id != id);
        self.paintings.push(Painting {
            attachment_lifetime: Default::default(),
            join: Default::default(),
            id,
            pos: hang_arr,
            facing: facing_2d,
            variant: Arc::from(resolved_variant),
            width,
            height,
            check_interval: 0,
        });
        Ok(id)
    }

    pub(crate) fn studio_summon_item_frame(
        &mut self,
        support_cell: glam::IVec3,
        facing: glam::IVec3,
        glowing: bool,
        item_id: Option<&str>,
    ) -> std::result::Result<u32, String> {
        let (summon_pos, hang_arr, facing_3d, _, nbt) =
            build_item_frame_nbt(support_cell, facing, item_id)?;
        let kind = if glowing {
            "minecraft:glow_item_frame"
        } else {
            "minecraft:item_frame"
        };
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for summon_item_frame".to_owned())?;
        let (id, spawned_item) = server
            .call(move |g| {
                g.in_owner_level(|g| {
                    let dim_id = g.dim.id();
                    let id = g.summon(dim_id, kind, summon_pos, nbt)?;
                    g.world.mark_dirty((hang_arr[0] >> 4, hang_arr[2] >> 4));
                    let f = g.item_frames.iter().find(|f| f.id == id)?;
                    Some((id, f.item.clone()))
                })
            })
            .flatten()
            .ok_or_else(|| {
                format!("failed to summon `{kind}` on {support_cell} facing {facing}")
            })?;
        // Mirror immediately on the local client so the frame & item render on the next frame
        // even while Editor Mode is paused; `spawn_remote_object` deduplicates by id once synced.
        self.item_frames.retain(|f| f.id != id);
        self.item_frames.push(ItemFrame {
            attachment_lifetime: Default::default(),
            join: Default::default(),
            id,
            pos: hang_arr,
            facing: facing_3d,
            glow: glowing,
            item: spawned_item,
            rotation: 0,
            drop_chance: 1.0,
            fixed: false,
            invisible: false,
            check_interval: 0,
            custom_name: None,
            random: horizon_core::random::EntityRandom::own(
                horizon_client::random_source::entity(),
            ),
        });
        Ok(id)
    }

    pub(crate) fn studio_set_entity_equipment(
        &mut self,
        id: u32,
        slot: StudioEquipmentSlot,
        item_id: Option<&str>,
    ) -> std::result::Result<(), String> {
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for set_entity_equipment".to_owned())?;
        let stack = normalize_non_air_item_id(item_id).map(|id| ItemStack::new(&id, 1));
        let slot_ord = slot.ordinal();
        let is_local_player = id as i32 == self.own_entity_id()
            || (id == 0
                && self.player.is_some()
                && !self.mobs.iter().any(|m| m.id == 0)
                && !self.armor_stands.iter().any(|a| a.id == 0));
        let server_stack = stack.clone();
        let updated = server
            .call(move |g| {
                g.in_owner_level(|g| {
                    if is_local_player {
                        let owner = g.serving.as_ref().map(|s| s.owner);
                        if let Some(conn) = g.lan.as_ref().and_then(|host| {
                            host.hub
                                .guests
                                .iter()
                                .find(|guest| Some(guest.uuid) == owner)
                                .map(|guest| guest.conn)
                        }) {
                            let _ = g.for_player(commands::Target::Guest(conn), |g| {
                                apply_player_equipment_slot(g, slot, server_stack.clone());
                                g.apply_equipment();
                            });
                            if let Some(host) = g.lan.as_mut()
                                && let Some(gi) =
                                    host.hub.guests.iter().position(|guest| guest.conn == conn)
                            {
                                host.hub.send_inventory(gi);
                            }
                            return true;
                        }
                        apply_player_equipment_slot(g, slot, server_stack);
                        g.apply_equipment();
                        return true;
                    }
                    if let Some(m) = g.mobs.iter_mut().find(|m| m.id == id && !m.removed) {
                        if !m.set_equipment_stack(slot_ord, server_stack) {
                            return false;
                        }
                        let cx = (m.position.x.floor() as i32) >> 4;
                        let cz = (m.position.z.floor() as i32) >> 4;
                        m.needs_sync = true;
                        g.collect_mob_equipment_attributes(id);
                        g.world.mark_dirty((cx, cz));
                        return true;
                    }
                    if let Some(a) = g.armor_stands.iter_mut().find(|a| a.id == id) {
                        if !a.equipment.set(slot_ord, server_stack) {
                            return false;
                        }
                        let cx = (a.position.x.floor() as i32) >> 4;
                        let cz = (a.position.z.floor() as i32) >> 4;
                        a.sync_dirty = true;
                        g.world.mark_dirty((cx, cz));
                        return true;
                    }
                    if let Some(conn) = g.lan.as_ref().and_then(|host| {
                        host.hub
                            .guests
                            .iter()
                            .find(|guest| guest.entity_id == id as i32)
                            .map(|guest| guest.conn)
                    }) {
                        let _ = g.for_player(commands::Target::Guest(conn), |g| {
                            apply_player_equipment_slot(g, slot, server_stack.clone());
                            g.apply_equipment();
                        });
                        if let Some(host) = g.lan.as_mut()
                            && let Some(gi) =
                                host.hub.guests.iter().position(|guest| guest.conn == conn)
                        {
                            host.hub.send_inventory(gi);
                        }
                        return true;
                    }
                    false
                })
            })
            .unwrap_or(false);
        if !updated {
            return Err(format!("entity {id} not found for set_entity_equipment"));
        }
        // Mirror immediately on the local client so armor & held items render instantaneously
        // in Editor Mode even while paused.
        if is_local_player {
            apply_player_equipment_slot(self, slot, stack.clone());
            if let Some(m) = self.player_model.as_mut() {
                match slot {
                    StudioEquipmentSlot::MainHand => m.extra.set_main_hand_stack(stack),
                    StudioEquipmentSlot::OffHand => {
                        m.extra
                            .set_slot_stack(horizon_items::equipment::OFFHAND, stack);
                    }
                    other => {
                        m.extra.set_slot_stack(other.ordinal(), stack);
                    }
                }
            }
        } else if let Some(m) = self.mobs.iter_mut().find(|m| m.id == id) {
            let _ = m.set_equipment_stack(slot_ord, stack);
        } else if let Some(a) = self.armor_stands.iter_mut().find(|a| a.id == id) {
            let _ = a.equipment.set(slot_ord, stack);
        }
        Ok(())
    }

    pub(crate) fn studio_set_item_frame_item(
        &mut self,
        id: u32,
        item_id: Option<&str>,
        rotation: u8,
    ) -> std::result::Result<(), String> {
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for set_item_frame_item".to_owned())?;
        let stack = normalize_non_air_item_id(item_id).map(|id| ItemStack::new(&id, 1));
        let rot = (rotation % 8) as i8;
        let server_stack = stack.clone();
        let updated = server
            .call(move |g| {
                g.in_owner_level(|g| {
                    let Some(f) = g.item_frames.iter_mut().find(|f| f.id == id) else {
                        return false;
                    };
                    f.set_item(server_stack);
                    f.rotation = rot;
                    let pos = f.pos;
                    g.world.mark_dirty((pos[0] >> 4, pos[2] >> 4));
                    g.frame_output_changed(pos);
                    true
                })
            })
            .unwrap_or(false);
        if !updated {
            return Err(format!("item frame {id} not found in active level"));
        }
        if let Some(f) = self.item_frames.iter_mut().find(|f| f.id == id) {
            f.set_item(stack);
            f.rotation = rot;
        }
        Ok(())
    }

    pub(crate) fn studio_move_entity(
        &mut self,
        pose_state: &mut StudioPoseState,
        id: u32,
        pos: glam::DVec3,
        yaw: f32,
        pitch: f32,
    ) -> std::result::Result<(), String> {
        if !pos.is_finite() || !yaw.is_finite() || !pitch.is_finite() {
            return Err("move_entity pose must be finite".to_owned());
        }
        let clamped_pitch = pitch.clamp(-90.0, 90.0);
        let new_pos = Vec3::new(pos.x, pos.y, pos.z);
        let pos_arr = [pos.x, pos.y, pos.z];
        let now = Instant::now();

        // Keep per-entity pose cache bounded across long play sessions with repeated
        // spawns and despawns.
        if pose_state.entities.len() > 256 {
            pose_state
                .entities
                .retain(|_, st| now.duration_since(st.last_at) < Duration::from_secs(30));
        }

        let prev_entry = pose_state.entities.get(&id).cloned();
        let dt_secs = prev_entry
            .as_ref()
            .map_or(1.0 / 60.0, |st| now.duration_since(st.last_at).as_secs_f64())
            .clamp(1.0 / 500.0, 0.25);
        let dt_ticks = (dt_secs * 20.0).clamp(0.02, 2.0);
        let alpha = self.clock.fraction() as f32;

        let mut found_on_client = false;
        let mut client_old_pos_arr: Option<[f64; 3]> = None;
        let mut next_limb_speed = prev_entry.as_ref().map_or(0.0, |st| st.limb_speed);
        let mut next_limb_position = prev_entry.as_ref().map_or(0.0, |st| st.limb_position);

        if let Some(m) = self.mobs.iter_mut().find(|m| m.id == id) {
            found_on_client = true;
            let mob_old_pos = glam::DVec3::new(m.position.x, m.position.y, m.position.z);
            client_old_pos_arr = Some([m.position.x, m.position.y, m.position.z]);
            let ref_pos = prev_entry.as_ref().map_or(mob_old_pos, |st| st.last_pos);
            let delta = pos - ref_pos;
            let large_jump = delta.length_squared() > 64.0;
            let horiz = (pos.x - ref_pos.x).hypot(pos.z - ref_pos.z);

            // Render at the exact 120 FPS steered pose (matching `studio_set_player_pose`
            // so the 20 Hz tick fraction `alpha` never introduces sawtooth micro-stutter).
            m.previous = new_pos;
            m.position = new_pos;
            m.yaw = yaw;
            m.previous_yaw = yaw;
            m.body_yaw = yaw;
            m.previous_body_yaw = yaw;
            m.head_yaw = yaw;
            m.previous_head_yaw = yaw;
            m.head_pitch = clamped_pitch;
            m.previous_head_pitch = clamped_pitch;
            m.velocity = Vec3::ZERO;

            if large_jump {
                next_limb_speed = 0.0;
                next_limb_position = 0.0;
                m.limb_speed = 0.0;
                m.previous_limb_speed = 0.0;
                m.limb_position = 0.0;
            } else {
                let blocks_per_tick = (horiz / dt_ticks) as f32;
                let target_limb_speed = (blocks_per_tick * 4.0).min(1.0);
                let limb_ease = (1.0 - 0.6_f32.powf(dt_ticks as f32)).clamp(0.0, 1.0);
                if prev_entry.is_none() {
                    next_limb_speed = m.limb_speed;
                    next_limb_position = m.limb_position - m.limb_speed * (1.0 - alpha);
                }
                next_limb_speed += (target_limb_speed - next_limb_speed) * limb_ease;
                if next_limb_speed < 1e-4 && target_limb_speed == 0.0 {
                    next_limb_speed = 0.0;
                }
                next_limb_position += next_limb_speed * (dt_ticks as f32);
                m.limb_speed = next_limb_speed;
                m.previous_limb_speed = next_limb_speed;
                m.limb_position = next_limb_position + next_limb_speed * (1.0 - alpha);
            }
        } else if let Some(a) = self.armor_stands.iter_mut().find(|a| a.id == id) {
            found_on_client = true;
            client_old_pos_arr = Some([a.position.x, a.position.y, a.position.z]);
            a.snap(new_pos, yaw);
            a.pitch = clamped_pitch;
            a.velocity = Vec3::ZERO;
        } else if let Some(f) = self.item_frames.iter_mut().find(|f| f.id == id) {
            found_on_client = true;
            let (lo, hi) = f.bounds();
            client_old_pos_arr = Some([
                (lo[0] + hi[0]) * 0.5,
                (lo[1] + hi[1]) * 0.5,
                (lo[2] + hi[2]) * 0.5,
            ]);
            let new_facing = item_frame_facing_from_yaw_pitch(yaw, clamped_pitch);
            f.facing = new_facing;
            f.pos = item_frame_block_pos_from_center(pos, new_facing);
        } else if let Some(p) = self.paintings.iter_mut().find(|p| p.id == id) {
            found_on_client = true;
            let (lo, hi) = p.bounds();
            client_old_pos_arr = Some([
                (lo[0] + hi[0]) * 0.5,
                (lo[1] + hi[1]) * 0.5,
                (lo[2] + hi[2]) * 0.5,
            ]);
            let new_facing = painting_facing_from_yaw(yaw);
            p.facing = new_facing;
            p.pos = painting_block_pos_from_center(pos, new_facing, p.width, p.height);
        } else if let Some(i) = self.others.iter().position(|o| o.id == id) {
            found_on_client = true;
            let old = self.others[i].position;
            client_old_pos_arr = Some([old.x, old.y, old.z]);
            self.others.update(i, |o| {
                o.position = new_pos;
                o.yaw = yaw;
                o.pitch = clamped_pitch;
            });
        } else if let Some(i) = self.boats.iter().position(|b| b.id == id) {
            found_on_client = true;
            let old = self.boats[i].position;
            client_old_pos_arr = Some([old.x, old.y, old.z]);
            self.boats.update(i, |b| {
                b.previous = new_pos;
                b.position = new_pos;
                b.velocity = Vec3::ZERO;
                b.yaw = yaw;
                b.previous_yaw = yaw;
                b.pitch = clamped_pitch;
            });
        } else if let Some(i) = self.carts.iter().position(|c| c.id == id) {
            found_on_client = true;
            let old = self.carts[i].position;
            client_old_pos_arr = Some([old.x, old.y, old.z]);
            self.carts.update(i, |c| {
                c.previous = new_pos;
                c.position = new_pos;
                c.velocity = Vec3::ZERO;
                c.yaw = yaw;
                c.previous_yaw = yaw;
                c.pitch = clamped_pitch;
                c.previous_pitch = clamped_pitch;
            });
        }

        if found_on_client {
            let net_id = id as i32;
            if let Some(r) = self.remote.as_mut() {
                // Cancel any pending 20 Hz server interpolation so stale server move/head
                // packets never fight or rubber-band the 120 FPS client pose.
                r.stepped.remove(&net_id);
                r.lerps.remove(&net_id);
                r.head_lerps.remove(&net_id);
                r.cart_lerps.remove(&net_id);
            }
            if let Some(from) = client_old_pos_arr {
                self.entity_section_moved(id, Some(from), pos_arr);
            }
        }

        // Throttle non-blocking server syncs when sub-0.15-block deltas arrive at 120 FPS,
        // while always syncing initial spawns, large moves, turns, and resting settles so
        // server chunk tracking and authoritative state stay accurate with zero render stalls.
        let should_sync_server = match &prev_entry {
            None => true,
            Some(st) => {
                let moved_sq = pos.distance_squared(st.last_server_pos);
                let yaw_diff = (yaw - st.last_server_yaw).abs();
                let pitch_diff = (clamped_pitch - st.last_server_pitch).abs();
                let stale = now.duration_since(st.last_server_at) >= Duration::from_millis(100);
                let has_delta = moved_sq > 1e-6 || yaw_diff > 0.25 || pitch_diff > 0.25;
                moved_sq > 0.15 * 0.15
                    || yaw_diff > 2.0
                    || pitch_diff > 2.0
                    || (stale && has_delta)
            }
        };

        let mut server_posted = false;
        let mut server_error: Option<String> = None;
        if should_sync_server {
            if let Some(server) = &self.integrated {
                let posted = server.post(move |g| {
                    g.in_owner_level(|g| {
                        let v = Vec3::new(pos_arr[0], pos_arr[1], pos_arr[2]);
                        let mut dismount_mob = false;
                        let from = if let Some(m) =
                            g.mobs.iter_mut().find(|m| m.id == id && !m.removed)
                        {
                            dismount_mob = m.extra.mount.is_some();
                            let from = [m.position.x, m.position.y, m.position.z];
                            m.ai.nav.stop();
                            m.velocity = Vec3::ZERO;
                            if !m.extra.fall_flying {
                                m.on_ground = true;
                            }
                            m.position = v;
                            m.previous = v;
                            m.yaw = yaw;
                            m.previous_yaw = yaw;
                            m.body_yaw = yaw;
                            m.previous_body_yaw = yaw;
                            m.head_yaw = yaw;
                            m.previous_head_yaw = yaw;
                            m.head_pitch = clamped_pitch;
                            m.previous_head_pitch = clamped_pitch;
                            m.fall_distance = 0.0;
                            // Avoid forcing per-tick stepped sync packets (`needs_sync` /
                            // `sync_position`) that would fight 120 FPS client steering.
                            m.sync_position = false;
                            Some(from)
                        } else if let Some(a) = g.armor_stands.iter_mut().find(|a| a.id == id) {
                            let from = [a.position.x, a.position.y, a.position.z];
                            a.snap(v, yaw);
                            a.pitch = clamped_pitch;
                            a.velocity = Vec3::ZERO;
                            a.vehicle = None;
                            Some(from)
                        } else if let Some(f) = g.item_frames.iter_mut().find(|f| f.id == id) {
                            let (lo, hi) = f.bounds();
                            let from = [
                                (lo[0] + hi[0]) * 0.5,
                                (lo[1] + hi[1]) * 0.5,
                                (lo[2] + hi[2]) * 0.5,
                            ];
                            let old_pos = f.pos;
                            let new_facing = item_frame_facing_from_yaw_pitch(yaw, clamped_pitch);
                            f.facing = new_facing;
                            f.pos = item_frame_block_pos_from_center(
                                glam::DVec3::from_array(pos_arr),
                                new_facing,
                            );
                            let new_block = f.pos;
                            g.world.mark_dirty((old_pos[0] >> 4, old_pos[2] >> 4));
                            g.world.mark_dirty((new_block[0] >> 4, new_block[2] >> 4));
                            if old_pos != new_block {
                                g.frame_output_changed(old_pos);
                                g.frame_output_changed(new_block);
                            }
                            Some(from)
                        } else if let Some(p) = g.paintings.iter_mut().find(|p| p.id == id) {
                            let (lo, hi) = p.bounds();
                            let from = [
                                (lo[0] + hi[0]) * 0.5,
                                (lo[1] + hi[1]) * 0.5,
                                (lo[2] + hi[2]) * 0.5,
                            ];
                            let old_pos = p.pos;
                            let new_facing = painting_facing_from_yaw(yaw);
                            p.facing = new_facing;
                            p.pos = painting_block_pos_from_center(
                                glam::DVec3::from_array(pos_arr),
                                new_facing,
                                p.width,
                                p.height,
                            );
                            let new_block = p.pos;
                            g.world.mark_dirty((old_pos[0] >> 4, old_pos[2] >> 4));
                            g.world.mark_dirty((new_block[0] >> 4, new_block[2] >> 4));
                            Some(from)
                        } else if let Some(i) = g.others.iter().position(|o| o.id == id) {
                            let old = g.others[i].position;
                            g.others.update(i, |o| {
                                o.position = v;
                                o.yaw = yaw;
                                o.pitch = clamped_pitch;
                            });
                            Some([old.x, old.y, old.z])
                        } else if let Some(i) = g.boats.iter().position(|b| b.id == id) {
                            let old = g.boats[i].position;
                            g.boats.update(i, |b| {
                                b.position = v;
                                b.previous = v;
                                b.velocity = Vec3::ZERO;
                                b.yaw = yaw;
                                b.previous_yaw = yaw;
                                b.pitch = clamped_pitch;
                            });
                            Some([old.x, old.y, old.z])
                        } else if let Some(i) = g.carts.iter().position(|c| c.id == id) {
                            let old = g.carts[i].position;
                            g.carts.update(i, |c| {
                                c.position = v;
                                c.previous = v;
                                c.velocity = Vec3::ZERO;
                                c.yaw = yaw;
                                c.previous_yaw = yaw;
                                c.pitch = clamped_pitch;
                                c.previous_pitch = clamped_pitch;
                            });
                            Some([old.x, old.y, old.z])
                        } else {
                            None
                        };
                        if dismount_mob {
                            g.dismount_mob(id);
                        }
                        if let Some(from) = from {
                            g.entity_section_moved(id, Some(from), pos_arr);
                        }
                    });
                });
                if posted {
                    server_posted = true;
                } else {
                    server_error =
                        Some("integrated server is no longer accepting move_entity".to_owned());
                }
            } else {
                server_error = Some("no active integrated server for move_entity".to_owned());
            }
        }

        let (last_server_pos, last_server_yaw, last_server_pitch, last_server_at) =
            if server_posted {
                (pos, yaw, clamped_pitch, now)
            } else if let Some(st) = prev_entry {
                (
                    st.last_server_pos,
                    st.last_server_yaw,
                    st.last_server_pitch,
                    st.last_server_at,
                )
            } else {
                (pos, yaw, clamped_pitch, now)
            };

        if found_on_client || server_posted || (!should_sync_server && self.integrated.is_some()) {
            pose_state.entities.insert(
                id,
                StudioEntityPose {
                    last_pos: pos,
                    last_at: now,
                    last_server_pos,
                    last_server_yaw,
                    last_server_pitch,
                    last_server_at,
                    limb_speed: next_limb_speed,
                    limb_position: next_limb_position,
                },
            );
            Ok(())
        } else {
            Err(server_error.unwrap_or_else(|| format!("entity {id} not found in active level")))
        }
    }

    pub(crate) fn studio_despawn_entity(&mut self, id: u32) -> std::result::Result<(), String> {
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for despawn_entity".to_owned())?;
        if id as i32 == self.own_entity_id() {
            return Err("cannot despawn the local player entity".to_owned());
        }
        let posted = server.post(move |g| {
            g.in_owner_level(|g| {
                if let Some(entity) = g.entity(id) {
                    let _ = g.entity_discard(entity);
                    g.native_removals_flush();
                }
                if let Some(m) = g.mobs.iter_mut().find(|m| m.id == id) {
                    m.removed = true;
                }
                g.armor_stands.retain(|s| s.id != id);
                if g.others.iter().any(|o| o.id == id) {
                    g.others.retain(|o| o.id != id);
                    g.forget_entity(id);
                }
                let removed_frame_pos = g
                    .item_frames
                    .iter()
                    .find(|f| f.id == id)
                    .map(|f| f.pos);
                let removed_painting_pos = g
                    .paintings
                    .iter()
                    .find(|p| p.id == id)
                    .map(|p| p.pos);
                g.dropped.retain(|d| d.id != id);
                g.orbs.retain(|o| o.id != id);
                g.creatures.projectiles.retain(|p| p.id != id);
                g.item_frames.retain(|f| f.id != id);
                g.paintings.retain(|p| p.id != id);
                if let Some(pos) = removed_frame_pos {
                    g.world.mark_dirty((pos[0] >> 4, pos[2] >> 4));
                    g.frame_output_changed(pos);
                    g.forget_entity(id);
                }
                if let Some(pos) = removed_painting_pos {
                    g.world.mark_dirty((pos[0] >> 4, pos[2] >> 4));
                    g.forget_entity(id);
                }
                g.fangs.list.retain(|f| f.id != id);
                if g.boats.iter().any(|b| b.id == id) {
                    let _ = g.kill_vehicle_object(commands::Target::Boat(id));
                }
                if g.carts.iter().any(|c| c.id == id) {
                    let _ = g.kill_vehicle_object(commands::Target::Cart(id));
                }
            });
        });
        if !posted {
            return Err("integrated server is no longer accepting despawn_entity".to_owned());
        }
        // Remove immediately on the local client too so the entity disappears on the same frame;
        // the server's subsequent `RemoveEntities` packet is an idempotent no-op.
        self.remove_entity(id as i32);
        Ok(())
    }

    pub(crate) fn studio_set_entity_no_ai(
        &mut self,
        id: u32,
        no_ai: bool,
    ) -> std::result::Result<(), String> {
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for set_entity_no_ai".to_owned())?;
        let updated = server
            .call(move |g| {
                g.in_owner_level(|g| {
                    let Some(m) = g.mobs.iter_mut().find(|m| m.id == id && !m.removed) else {
                        return false;
                    };
                    m.no_ai = no_ai;
                    if no_ai {
                        m.ai.nav.stop();
                        m.velocity = Vec3::ZERO;
                        m.persistent = true;
                    }
                    m.needs_sync = true;
                    true
                })
            })
            .unwrap_or(false);
        if !updated {
            return Err(format!("mob {id} not found in active level"));
        }
        if let Some(m) = self.mobs.iter_mut().find(|m| m.id == id) {
            m.no_ai = no_ai;
            if no_ai {
                m.velocity = Vec3::ZERO;
            }
        }
        Ok(())
    }

    pub(crate) fn studio_apply_combat_hit(
        &mut self,
        entity_id: u32,
        damage: f32,
        knockback: glam::Vec3,
        hurt_ticks: u8,
    ) -> std::result::Result<bool, String> {
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for apply_combat_hit".to_owned())?;
        let (damage, kb, hurt_time) = sanitize_combat_hit(damage, knockback, hurt_ticks);
        let hit = server
            .call(move |g| {
                g.in_owner_level(|g| {
                    let (at, new_health, new_vel) = {
                        let Some(m) = g
                            .mobs
                            .iter_mut()
                            .find(|m| m.id == entity_id && !m.removed && m.alive())
                        else {
                            return None;
                        };
                        let base_hp = if m.health.is_finite() { m.health } else { 0.0 };
                        let new_health = (base_hp - damage).max(0.0);
                        m.health = new_health;
                        m.hurt_time = hurt_time;
                        m.last_hurt = damage;
                        m.last_damage = Some((
                            horizon_client::mobs::Damage::of(
                                horizon_client::mobs::DamageKind::Generic,
                            ),
                            i64::from(m.age),
                        ));
                        let new_vel = apply_combat_knockback(m.velocity, kb);
                        m.velocity = new_vel;
                        if kb[1] > 0.0 {
                            m.on_ground = false;
                            m.fall_distance = 0.0;
                        }
                        m.needs_sync = true;
                        let voice_idx = if new_health <= 0.0 { 2 } else { 1 };
                        let sound = horizon_client::mobs::entity_sounds::voices(m)[voice_idx];
                        if !sound.is_empty() && !m.silent {
                            let pitch = m.voice_pitch();
                            let played = m.played_sound(
                                sound,
                                horizon_client::mobs::ai::sound_volume(m),
                                pitch,
                            );
                            m.outbox.push(played);
                        }
                        (
                            [m.position.x, m.position.y, m.position.z],
                            new_health,
                            [new_vel.x, new_vel.y, new_vel.z],
                        )
                    };
                    if damage > 0.0 {
                        g.mob_damage_event(entity_id);
                    }
                    let cx = (at[0].floor() as i32) >> 4;
                    let cz = (at[2].floor() as i32) >> 4;
                    g.world.mark_dirty((cx, cz));
                    Some((new_health, new_vel))
                })
            })
            .ok_or_else(|| "integrated server did not respond to apply_combat_hit".to_owned())?;
        let Some((new_health, new_vel)) = hit else {
            return Ok(false);
        };
        // Mirror immediately on the local client so the red hurt flash and knockback velocity
        // appear on the very next frame at 120 FPS without waiting for the 20 Hz server packet.
        if let Some(m) = self.mobs.iter_mut().find(|m| m.id == entity_id) {
            m.health = new_health;
            m.hurt_time = hurt_time;
            m.limb_speed = 1.5;
            m.velocity = Vec3::new(new_vel[0], new_vel[1], new_vel[2]);
            if kb[1] > 0.0 {
                m.on_ground = false;
            }
        }
        Ok(true)
    }

    /// Zero-stall client-side hurt-flash & red death-topple batch trigger for high-density
    /// horde modes (e.g. MCBOX Survivors). Runs purely on `self.mobs` with zero `server.call`
    /// locks and zero chunk dirtying (< 0.01 ms even for 100 simultaneous mob hits).
    pub(crate) fn studio_flash_mobs_hurt_client(&mut self, hits: &[(u32, u8, bool)]) {
        if hits.is_empty() || self.mobs.is_empty() {
            return;
        }
        if hits.len() <= 3 {
            for &(id, hurt_ticks, lethal) in hits {
                if let Some(m) = self.mobs.iter_mut().find(|m| m.id == id) {
                    m.hurt_time = i32::from(hurt_ticks.clamp(1, 20));
                    m.limb_speed = 1.5;
                    if lethal {
                        m.health = 0.0;
                        m.death_time = m.death_time.max(1);
                    }
                }
            }
            return;
        }
        let mut by_id: std::collections::HashMap<u32, usize> =
            std::collections::HashMap::with_capacity(self.mobs.len());
        for (idx, m) in self.mobs.iter().enumerate() {
            by_id.insert(m.id, idx);
        }
        for &(id, hurt_ticks, lethal) in hits {
            if let Some(&idx) = by_id.get(&id) {
                let m = &mut self.mobs[idx];
                m.hurt_time = i32::from(hurt_ticks.clamp(1, 20));
                m.limb_speed = 1.5;
                if lethal {
                    m.health = 0.0;
                    m.death_time = m.death_time.max(1);
                }
            }
        }
    }

    /// O(N) batched 120 FPS client-side mob steering with optional throttled single-closure
    /// server sync (eliminates O(N^2) scans and thousands of per-mob server closures/sec).
    pub(crate) fn studio_move_mobs_fast_batch(
        &mut self,
        pose_state: &mut StudioPoseState,
        moves: &[(u32, glam::DVec3, f32, f32)],
        sync_server: bool,
    ) {
        if moves.is_empty() {
            return;
        }
        let now = Instant::now();
        let alpha = self.clock.fraction() as f32;
        if pose_state.entities.len() > 256 {
            pose_state
                .entities
                .retain(|_, st| now.duration_since(st.last_at) < Duration::from_secs(20));
        }

        let mut mob_idx_by_id: std::collections::HashMap<u32, usize> =
            std::collections::HashMap::with_capacity(self.mobs.len());
        for (idx, m) in self.mobs.iter().enumerate() {
            mob_idx_by_id.insert(m.id, idx);
        }

        let mut section_moves: Vec<(u32, [f64; 3], [f64; 3])> = Vec::new();
        let mut server_batch: Vec<(u32, [f64; 3], f32, f32)> = if sync_server {
            Vec::with_capacity(moves.len())
        } else {
            Vec::new()
        };

        for &(id, pos, yaw, pitch) in moves {
            if !pos.is_finite() || !yaw.is_finite() || !pitch.is_finite() {
                continue;
            }
            let clamped_pitch = pitch.clamp(-90.0, 90.0);
            let new_pos = Vec3::new(pos.x, pos.y, pos.z);
            let pos_arr = [pos.x, pos.y, pos.z];

            if let Some(&idx) = mob_idx_by_id.get(&id) {
                let m = &mut self.mobs[idx];
                let old_arr = [m.position.x, m.position.y, m.position.z];
                let prev_entry = pose_state.entities.get(&id);
                let dt_secs = prev_entry
                    .map_or(1.0 / 60.0, |st| now.duration_since(st.last_at).as_secs_f64())
                    .clamp(1.0 / 500.0, 0.25);
                let dt_ticks = (dt_secs * 20.0).clamp(0.02, 2.0);
                let ref_pos = prev_entry.map_or(
                    glam::DVec3::new(old_arr[0], old_arr[1], old_arr[2]),
                    |st| st.last_pos,
                );
                let delta = pos - ref_pos;
                let large_jump = delta.length_squared() > 64.0;
                let horiz = (pos.x - ref_pos.x).hypot(pos.z - ref_pos.z);

                m.previous = new_pos;
                m.position = new_pos;
                m.yaw = yaw;
                m.previous_yaw = yaw;
                m.body_yaw = yaw;
                m.previous_body_yaw = yaw;
                m.head_yaw = yaw;
                m.previous_head_yaw = yaw;
                m.head_pitch = clamped_pitch;
                m.previous_head_pitch = clamped_pitch;
                m.velocity = Vec3::ZERO;

                let mut next_limb_speed = prev_entry.map_or(m.limb_speed, |st| st.limb_speed);
                let mut next_limb_position = prev_entry.map_or(
                    m.limb_position - m.limb_speed * (1.0 - alpha),
                    |st| st.limb_position,
                );
                if large_jump {
                    next_limb_speed = 0.0;
                    next_limb_position = 0.0;
                    m.limb_speed = 0.0;
                    m.previous_limb_speed = 0.0;
                    m.limb_position = 0.0;
                } else {
                    let blocks_per_tick = (horiz / dt_ticks) as f32;
                    let target_limb_speed = (blocks_per_tick * 4.0).min(1.0);
                    let limb_ease = (1.0 - 0.6_f32.powf(dt_ticks as f32)).clamp(0.0, 1.0);
                    next_limb_speed += (target_limb_speed - next_limb_speed) * limb_ease;
                    if next_limb_speed < 1e-4 && target_limb_speed == 0.0 {
                        next_limb_speed = 0.0;
                    }
                    next_limb_position += next_limb_speed * (dt_ticks as f32);
                    m.limb_speed = next_limb_speed;
                    m.previous_limb_speed = next_limb_speed;
                    m.limb_position = next_limb_position + next_limb_speed * (1.0 - alpha);
                }

                let net_id = id as i32;
                if let Some(r) = self.remote.as_mut() {
                    r.stepped.remove(&net_id);
                    r.lerps.remove(&net_id);
                    r.head_lerps.remove(&net_id);
                }
                if ((old_arr[0].floor() as i32) >> 4) != ((pos_arr[0].floor() as i32) >> 4)
                    || ((old_arr[2].floor() as i32) >> 4) != ((pos_arr[2].floor() as i32) >> 4)
                {
                    section_moves.push((id, old_arr, pos_arr));
                }

                pose_state.entities.insert(
                    id,
                    StudioEntityPose {
                        last_pos: pos,
                        last_at: now,
                        last_server_pos: if sync_server {
                            pos
                        } else {
                            prev_entry.map_or(pos, |st| st.last_server_pos)
                        },
                        last_server_yaw: if sync_server {
                            yaw
                        } else {
                            prev_entry.map_or(yaw, |st| st.last_server_yaw)
                        },
                        last_server_pitch: if sync_server {
                            clamped_pitch
                        } else {
                            prev_entry.map_or(clamped_pitch, |st| st.last_server_pitch)
                        },
                        last_server_at: if sync_server {
                            now
                        } else {
                            prev_entry.map_or(now, |st| st.last_server_at)
                        },
                        limb_speed: next_limb_speed,
                        limb_position: next_limb_position,
                    },
                );
                if sync_server {
                    server_batch.push((id, pos_arr, yaw, clamped_pitch));
                }
            }
        }

        for (id, from, to) in section_moves {
            self.entity_section_moved(id, Some(from), to);
        }

        if !server_batch.is_empty()
            && let Some(server) = self.integrated.as_ref()
        {
            let _ = server.post(move |g| {
                g.in_owner_level(|g| {
                    let mut idx_map: std::collections::HashMap<u32, usize> =
                        std::collections::HashMap::with_capacity(g.mobs.len());
                    for (idx, m) in g.mobs.iter().enumerate() {
                        idx_map.insert(m.id, idx);
                    }
                    let mut sec_moves: Vec<(u32, [f64; 3], [f64; 3])> = Vec::new();
                    for (id, pos_arr, yaw, pitch) in server_batch {
                        if let Some(&idx) = idx_map.get(&id) {
                            let m = &mut g.mobs[idx];
                            if m.removed {
                                continue;
                            }
                            let from = [m.position.x, m.position.y, m.position.z];
                            let v = Vec3::new(pos_arr[0], pos_arr[1], pos_arr[2]);
                            m.position = v;
                            m.previous = v;
                            m.velocity = Vec3::ZERO;
                            m.yaw = yaw;
                            m.previous_yaw = yaw;
                            m.body_yaw = yaw;
                            m.previous_body_yaw = yaw;
                            m.head_yaw = yaw;
                            m.previous_head_yaw = yaw;
                            m.head_pitch = pitch;
                            m.previous_head_pitch = pitch;
                            if ((from[0].floor() as i32) >> 4) != ((pos_arr[0].floor() as i32) >> 4)
                                || ((from[2].floor() as i32) >> 4)
                                    != ((pos_arr[2].floor() as i32) >> 4)
                            {
                                sec_moves.push((id, from, pos_arr));
                            }
                        }
                    }
                    for (id, from, to) in sec_moves {
                        g.entity_section_moved(id, Some(from), to);
                    }
                });
            });
        }
    }

    /// Spawns a batch of `NoAI + persistent` mobs in ONE single integrated-server call instead of
    /// `2 * N` synchronous round-trips (`summon_entity` + `set_entity_no_ai`).
    pub(crate) fn studio_summon_no_ai_mobs_batch(
        &mut self,
        requests: &[(String, glam::DVec3, f32)],
    ) -> std::result::Result<Vec<Option<u32>>, String> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for summon_no_ai_mobs_batch".to_owned())?;
        let prepared: Vec<(Option<String>, [f64; 3], f32)> = requests
            .iter()
            .map(|(kind, pos, yaw)| {
                let norm = if pos.is_finite() {
                    normalize_namespaced_id(kind)
                } else {
                    None
                };
                (norm, pos.to_array(), *yaw)
            })
            .collect();
        let spawned = server
            .call(move |g| {
                g.in_owner_level(|g| {
                    let dim_id = g.dim.id();
                    let mut out = Vec::with_capacity(prepared.len());
                    for (kind_opt, pos_arr, yaw) in prepared {
                        let Some(kind_id) = kind_opt else {
                            out.push(None);
                            continue;
                        };
                        let mut nbt = Compound::new();
                        nbt.insert("NoAI".into(), Tag::Byte(1));
                        nbt.insert("PersistenceRequired".into(), Tag::Byte(1));
                        let id_opt = g.summon(dim_id, &kind_id, pos_arr, nbt);
                        if let Some(eid) = id_opt
                            && let Some(m) = g.mobs.iter_mut().find(|m| m.id == eid)
                        {
                            m.no_ai = true;
                            m.persistent = true;
                            m.ai.nav.stop();
                            m.velocity = Vec3::ZERO;
                            m.yaw = yaw;
                            m.previous_yaw = yaw;
                            m.body_yaw = yaw;
                            m.previous_body_yaw = yaw;
                            m.head_yaw = yaw;
                            m.previous_head_yaw = yaw;
                            m.needs_sync = true;
                        }
                        out.push(id_opt);
                    }
                    out
                })
            })
            .ok_or_else(|| "integrated server did not respond to summon_no_ai_mobs_batch".to_owned())?;
        Ok(spawned)
    }

    /// Cleanly despawns a batch of entities in ONE single non-blocking server post and removes
    /// them immediately on the local client.
    pub(crate) fn studio_despawn_entities_batch(
        &mut self,
        ids: &[u32],
    ) -> std::result::Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let own = self.own_entity_id();
        let filtered: Vec<u32> = ids.iter().copied().filter(|&id| id as i32 != own).collect();
        if filtered.is_empty() {
            return Ok(());
        }
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for despawn_entities_batch".to_owned())?;
        let post_ids = filtered.clone();
        let posted = server.post(move |g| {
            g.in_owner_level(|g| {
                let id_set: std::collections::HashSet<u32> = post_ids.iter().copied().collect();
                for &id in &post_ids {
                    if let Some(entity) = g.entity(id) {
                        let _ = g.entity_discard(entity);
                    }
                }
                g.native_removals_flush();
                for m in &mut g.mobs {
                    if id_set.contains(&m.id) {
                        m.removed = true;
                    }
                }
            });
        });
        if !posted {
            return Err("integrated server is no longer accepting despawn_entities_batch".to_owned());
        }
        for id in filtered {
            self.remove_entity(id as i32);
        }
        Ok(())
    }

    pub(crate) fn studio_run_command(&mut self, cmd: &str) -> std::result::Result<String, String> {
        let trimmed = cmd.trim();
        let trimmed = trimmed.strip_prefix('/').unwrap_or(trimmed);
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for run_command".to_owned())?;
        let line = trimmed.to_owned();
        server
            .call(move |g| {
                let owner_lines = g.owner_console_command_silent(&line);
                if !owner_lines.is_empty() {
                    return owner_lines.join("\n");
                }
                let res = g.native_run_command_with_output(&line);
                res.feedback.join("\n")
            })
            .ok_or_else(|| "integrated server did not respond to run_command".to_owned())
    }

    pub(crate) fn studio_run_command_async(
        &mut self,
        cmd: &str,
    ) -> std::result::Result<(), String> {
        let trimmed = cmd.trim();
        let trimmed = trimmed.strip_prefix('/').unwrap_or(trimmed);
        if trimmed.is_empty() {
            return Ok(());
        }
        let server = self
            .integrated
            .as_ref()
            .ok_or_else(|| "no active integrated server for run_command_async".to_owned())?;
        let line = trimmed.to_owned();
        let posted = server.post(move |g| {
            let has_placed_owner =
                g.serving
                    .as_ref()
                    .zip(g.lan.as_ref())
                    .is_some_and(|(s, host)| {
                        host.hub
                            .guests
                            .iter()
                            .any(|guest| guest.uuid == s.owner && guest.placed)
                    });
            if has_placed_owner {
                let _ = g.owner_console_command_silent(&line);
            } else {
                let _ = g.native_run_command_with_output(&line);
            }
        });
        if posted {
            Ok(())
        } else {
            Err("integrated server is no longer accepting run_command_async".to_owned())
        }
    }

    pub(crate) fn studio_set_time_of_day(&mut self, ticks: i64) {
        self.world.day_time = ticks;
        if let Some(server) = &self.integrated {
            let cmd = format!("time set {}", ticks.rem_euclid(24_000));
            let _ = server.post(move |g| {
                let _ = g.owner_console_command_silent(&cmd);
            });
        }
    }

    pub(crate) fn studio_set_gamemode_creative(&mut self, creative: bool) {
        let mode = if creative { "creative" } else { "survival" };
        self.studio_set_gamemode(mode);
    }

    pub(crate) fn studio_set_gamemode(&mut self, mode: &str) {
        let normalized = match mode.trim().to_ascii_lowercase().as_str() {
            "adventure" => "adventure",
            "survival" => "survival",
            "creative" => "creative",
            "spectator" => "spectator",
            _ => return,
        };
        let _ = self.studio_run_command_async(&format!("gamemode {normalized} @s"));
    }

    pub(crate) fn studio_load_shader_pack(
        &mut self,
        path: Option<&Path>,
    ) -> std::result::Result<(), String> {
        match path {
            None => {
                self.settings.horizon.shader_pack.clear();
                self.native_shaders.select("");
                self.pack_ids = None;
                self.set_translucent_layers(Vec::new());
                if let Some(renderer) = &mut self.renderer {
                    renderer.drop_shader_packs();
                }
                Ok(())
            }
            Some(pack_path) => {
                if !pack_path.exists() {
                    return Err(format!("shader pack not found: {}", pack_path.display()));
                }
                let packs_dir = Self::shader_packs_dir();
                let picked = if let Ok(rel) = pack_path.strip_prefix(&packs_dir) {
                    rel.to_string_lossy().into_owned()
                } else if horizon_shader_api::package::is_pack(pack_path) {
                    std::fs::create_dir_all(&packs_dir).map_err(|e| e.to_string())?;
                    let file_name = pack_path
                        .file_name()
                        .ok_or_else(|| "shader pack has no filename".to_owned())?;
                    let dest = packs_dir.join(file_name);
                    if pack_path.is_dir() {
                        copy_dir_excluding_lock(pack_path, &dest)?;
                    } else {
                        std::fs::copy(pack_path, &dest).map_err(|e| e.to_string())?;
                    }
                    file_name.to_string_lossy().into_owned()
                } else {
                    std::path::absolute(pack_path)
                        .unwrap_or_else(|_| pack_path.to_path_buf())
                        .to_string_lossy()
                        .into_owned()
                };
                self.settings.horizon.shader_pack = picked;
                self.native_shaders.select("");
                self.pack_ids = None;
                self.set_translucent_layers(Vec::new());
                if let Some(renderer) = &mut self.renderer {
                    renderer.drop_shader_packs();
                }
                Ok(())
            }
        }
    }

    pub(crate) fn studio_start_mcpr_recording(&mut self) -> std::result::Result<(), String> {
        let val = self
            .start_studio_recording(None)
            .map_err(|e| e.to_string())?;
        if val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            Ok(())
        } else {
            Err(val
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("failed to start .mcpr recording")
                .to_owned())
        }
    }

    pub(crate) fn studio_stop_mcpr_recording(
        &mut self,
    ) -> std::result::Result<Option<PathBuf>, String> {
        let val = self.stop_studio_recording().map_err(|e| e.to_string())?;
        if val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            Ok(val.get("path").and_then(|v| v.as_str()).map(PathBuf::from))
        } else if val
            .get("error")
            .and_then(|v| v.as_str())
            .is_some_and(|e| e == "no active recording")
        {
            Ok(None)
        } else {
            Err(val
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("failed to stop .mcpr recording")
                .to_owned())
        }
    }

    pub(crate) fn studio_is_mcpr_recording(&self) -> bool {
        self.remote
            .as_ref()
            .is_some_and(|r| r.session.is_recording())
    }

    pub(crate) fn studio_has_prepared_sounds(&self) -> bool {
        !self.audio.engine.registry.is_empty()
    }

    pub(crate) fn studio_list_sound_events(&self) -> Vec<StudioSoundEventInfo> {
        let registry = &self.audio.engine.registry;
        let mut out = Vec::new();
        for id in registry.names() {
            let Some(weighed) = registry.get(id) else {
                continue;
            };
            if registry.weight(id) <= 0 {
                continue;
            }
            let cat_idx = horizon_client_render::settings::sound_source(id);
            let category = horizon_client_render::settings::SOUND_SOURCES
                .get(cat_idx)
                .copied()
                .unwrap_or("master")
                .to_owned();
            let variants = registry.tracks(id);
            let stream = weighed.sounds.iter().any(|s| s.stream);
            let attenuation_distance = weighed
                .sounds
                .first()
                .map_or(16, |s| s.attenuation_distance);
            out.push(StudioSoundEventInfo {
                id: id.clone(),
                category,
                subtitle: weighed.subtitle.clone(),
                variants,
                stream,
                attenuation_distance,
            });
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    pub(crate) fn studio_resolve_mc_sound_ogg_bytes(
        &self,
        event_id: &str,
        seed: u64,
    ) -> Option<(Vec<u8>, String)> {
        self.audio.resolve_sound_ogg_bytes(event_id, seed as i64)
    }

    pub(crate) fn studio_play_mc_sound(
        &mut self,
        event_id: &str,
        pos: Option<[f64; 3]>,
        volume: f32,
        pitch: f32,
    ) {
        let trimmed = event_id.trim();
        if trimmed.is_empty() {
            return;
        }
        let normalized = if trimmed.contains(':') {
            trimmed.to_owned()
        } else {
            format!("minecraft:{trimmed}")
        };
        self.audio.play(
            &normalized,
            pos,
            volume.clamp(0.0, 2.0),
            pitch.clamp(0.5, 2.0),
        );
    }

    pub(crate) fn studio_reload_audio(&mut self) {
        self.audio.reload(&self.pack.source);
    }

    /// Updates Horizon's live Minecraft sound engine master & per-category volumes immediately
    /// (including currently playing background music, ambient loops, and mod/block SFX).
    pub(crate) fn studio_set_game_audio_volumes(
        &mut self,
        master: f32,
        music: f32,
        blocks: f32,
        ambient: f32,
        entities: f32,
    ) {
        let master = master.clamp(0.0, 1.0);
        let music = music.clamp(0.0, 1.0);
        let blocks = blocks.clamp(0.0, 1.0);
        let ambient = ambient.clamp(0.0, 1.0);
        let entities = entities.clamp(0.0, 1.0);

        self.settings.master_volume = master;
        // Vanilla SOUND_SOURCES order:
        // 0:master, 1:music, 2:record, 3:weather, 4:block,
        // 5:hostile, 6:neutral, 7:player, 8:ambient, 9:voice, 10:ui
        let volumes = [
            1.0,
            music,
            music,
            ambient,
            blocks,
            entities,
            entities,
            entities,
            ambient,
            entities,
            blocks,
        ];
        self.settings.volumes = volumes;
        self.audio.master = master;
        if !self.options.split_guest {
            horizon_client::settings::set_source_volumes(volumes);
        }
        self.audio.sync_volumes();
    }

    /// Reads Horizon's current `(master, music, blocks, ambient, entities)` live volume levels.
    pub(crate) fn studio_game_audio_volumes(&self) -> (f32, f32, f32, f32, f32) {
        (
            self.settings.master_volume,
            self.settings.volumes[1],
            self.settings.volumes[4],
            self.settings.volumes[8],
            self.settings.volumes[6],
        )
    }

    pub(crate) fn studio_request_exit(&mut self) -> Result<()> {
        self.begin_closing_save(true)
    }
}

/// Single-window `winit` application handler hosting `horizon-client` under a [`StudioHost`].
struct StudioApp<'a> {
    game: Game<'a>,
    host: Box<dyn StudioHost>,
    pose_state: StudioPoseState,
    ready_called: bool,
    last_frame: Instant,
}

impl<'a> StudioApp<'a> {
    fn new(game: Game<'a>, host: Box<dyn StudioHost>) -> Self {
        Self {
            game,
            host,
            pose_state: StudioPoseState::default(),
            ready_called: false,
            last_frame: Instant::now(),
        }
    }
}

impl ApplicationHandler for StudioApp<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.game.resumed(event_loop);
        if !self.ready_called && self.game.window.is_some() && self.game.renderer.is_some() {
            self.ready_called = true;
            self.last_frame = Instant::now();
            let exit = {
                let mut bridge = StudioGameBridge::new(
                    &mut self.game,
                    Some(event_loop),
                    &mut self.pose_state,
                );
                self.host.on_ready(&mut bridge);
                bridge.exit_requested()
            };
            if exit && self.game.pending_save.is_none() {
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if self.game.window.as_ref().is_none_or(|w| w.id() != id) {
            return;
        }
        let (consumed, exit) = {
            let mut bridge = StudioGameBridge::new(
                &mut self.game,
                Some(event_loop),
                &mut self.pose_state,
            );
            let consumed = self.host.on_window_event(&mut bridge, &event);
            (consumed, bridge.exit_requested())
        };
        if exit && self.game.pending_save.is_none() {
            event_loop.exit();
            return;
        }
        // Studio host owns window resize (via `bridge.set_viewport_rect`) and drives frames in
        // `about_to_wait` (offscreen rendering + post-render swapchain presentation).
        if matches!(
            event,
            WindowEvent::Resized(_) | WindowEvent::RedrawRequested
        ) {
            return;
        }
        if !consumed {
            let translated = match event {
                WindowEvent::CursorMoved {
                    device_id,
                    position,
                } => WindowEvent::CursorMoved {
                    device_id,
                    position: winit::dpi::PhysicalPosition::new(
                        position.x - f64::from(self.game.view_at[0]),
                        position.y - f64::from(self.game.view_at[1]),
                    ),
                },
                other => other,
            };
            self.game.window_event(event_loop, id, translated);
        }
    }

    fn device_event(&mut self, event_loop: &ActiveEventLoop, id: DeviceId, event: DeviceEvent) {
        let (consumed, exit) = {
            let mut bridge = StudioGameBridge::new(
                &mut self.game,
                Some(event_loop),
                &mut self.pose_state,
            );
            let consumed = self.host.on_device_event(&mut bridge, &event);
            (consumed, bridge.exit_requested())
        };
        if exit && self.game.pending_save.is_none() {
            event_loop.exit();
            return;
        }
        if !consumed {
            self.game.device_event(event_loop, id, event);
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.25);
        self.last_frame = now;

        self.game.studio_tick_pending_post_open();

        if self.ready_called {
            // Drain integrated-server packets before `on_pre_frame` so newly summoned
            // entities and streamed chunks are immediately visible and any 20 Hz server
            // entity-move packets get superseded by 120 FPS `move_entity` steering before
            // the client tick and frame render run.
            if self.game.studio_is_in_world()
                && self.game.remote.is_some()
                && self.game.pending_save.is_none()
            {
                let _ = self.game.poll_remote();
            }
            let (inject, exit) = {
                let mut bridge = StudioGameBridge::new(
                    &mut self.game,
                    Some(event_loop),
                    &mut self.pose_state,
                );
                let inject = self.host.on_pre_frame(&mut bridge, dt);
                (inject, bridge.exit_requested())
            };
            self.game.studio_inject = inject;
            if exit && self.game.pending_save.is_none() {
                event_loop.exit();
                return;
            }
        }

        self.game.about_to_wait(event_loop);

        if let Some(renderer) = self.game.renderer.as_mut() {
            renderer.wait_submissions();
        }
        if self.ready_called {
            let exit = {
                let mut bridge = StudioGameBridge::new(
                    &mut self.game,
                    Some(event_loop),
                    &mut self.pose_state,
                );
                self.host.on_post_render(&mut bridge);
                bridge.exit_requested()
            };
            if exit && self.game.pending_save.is_none() {
                event_loop.exit();
            }
        }
        if let Some(renderer) = self.game.renderer.as_mut() {
            renderer.wait_in_flight();
        }
        self.game.studio_inject = StudioFrameInject::default();
    }

    fn exiting(&mut self, event_loop: &ActiveEventLoop) {
        self.game.exiting(event_loop);
    }
}

pub(super) fn run_studio_event_loop(mut game: Game<'_>, host: Box<dyn StudioHost>) -> Result<()> {
    game.studio_hosted = true;
    game.split_window = true;
    game.options.offscreen = true;
    game.options.paced_by_split = true;
    let mut app = StudioApp::new(game, host);
    let result = EventLoop::new()?.run_app(&mut app);
    game = app.game;
    narrator::stop();
    leave_fullscreen_after(&result, &mut game.settings);
    let result = result
        .map_err(Into::into)
        .and_then(|()| write_report(&game))
        .and_then(|()| game.error.take().map_or(Ok(()), |e| Err(e.boxed())));
    if game.options.is_client_start() {
        game.native_client_stopped();
        game.native_game_shutting_down();
    }
    result
}

#[cfg(test)]
mod studio_phase2_tests {
    use super::*;
    use horizon_client::item_render::{Foil, ItemQuad, ItemSink};

    #[test]
    fn equipment_slot_ordinals_match_horizon_items() {
        assert_eq!(StudioEquipmentSlot::MainHand.ordinal(), horizon_items::equipment::MAINHAND);
        assert_eq!(StudioEquipmentSlot::OffHand.ordinal(), horizon_items::equipment::OFFHAND);
        assert_eq!(StudioEquipmentSlot::Feet.ordinal(), horizon_items::equipment::FEET);
        assert_eq!(StudioEquipmentSlot::Legs.ordinal(), horizon_items::equipment::LEGS);
        assert_eq!(StudioEquipmentSlot::Chest.ordinal(), horizon_items::equipment::CHEST);
        assert_eq!(StudioEquipmentSlot::Head.ordinal(), horizon_items::equipment::HEAD);
        assert_eq!(StudioEquipmentSlot::Body.ordinal(), horizon_items::equipment::BODY);
        assert_eq!(StudioEquipmentSlot::Saddle.ordinal(), horizon_items::equipment::SADDLE);
    }

    #[test]
    fn painting_facing_and_nbt_round_trip() {
        let cases = [
            (glam::IVec3::Z, 0u8, 0.0f32),
            (glam::IVec3::NEG_X, 1, 90.0),
            (glam::IVec3::NEG_Z, 2, 180.0),
            (glam::IVec3::X, 3, 270.0),
        ];
        let support = glam::IVec3::new(10, 64, -5);
        for (normal, expected_facing, expected_yaw) in cases {
            assert_eq!(painting_facing_from_normal(normal), Some(expected_facing));
            assert_eq!(painting_facing_from_yaw(expected_yaw), expected_facing);
            let (summon_pos, hang_arr, facing_2d, mut nbt) =
                build_painting_nbt(support, normal, "kebab").expect("valid horizontal face");
            assert_eq!(facing_2d, expected_facing);
            assert_eq!(hang_arr, (support + normal).to_array());
            nbt.insert(
                "Pos".into(),
                Tag::List(
                    summon_pos
                        .into_iter()
                        .map(|v| Tag::Double(v.to_bits()))
                        .collect(),
                ),
            );
            let parsed = horizon_client::entity_nbt::painting_from_nbt(&Tag::Compound(nbt))
                .expect("painting_from_nbt parses built NBT");
            assert_eq!(parsed, (hang_arr, expected_facing, Some("minecraft:kebab".into())));
        }
        assert_eq!(painting_facing_from_normal(glam::IVec3::Y), None);
        assert_eq!(painting_facing_from_normal(glam::IVec3::NEG_Y), None);
        assert_eq!(painting_facing_from_normal(glam::IVec3::new(1, 0, 1)), None);
        assert_eq!(painting_facing_from_normal(glam::IVec3::ZERO), None);
    }

    #[test]
    fn item_frame_facing_yaw_pitch_and_nbt_round_trip() {
        let cases = [
            (glam::IVec3::NEG_Y, 0u8),
            (glam::IVec3::Y, 1),
            (glam::IVec3::NEG_Z, 2),
            (glam::IVec3::Z, 3),
            (glam::IVec3::NEG_X, 4),
            (glam::IVec3::X, 5),
        ];
        let support = glam::IVec3::new(-3, 70, 12);
        for (normal, expected_facing) in cases {
            assert_eq!(item_frame_facing_from_normal(normal), Some(expected_facing));
            let (yaw, pitch) = item_frame_yaw_pitch(expected_facing);
            assert_eq!(item_frame_facing_from_yaw_pitch(yaw, pitch), expected_facing);
            let (summon_pos, hang_arr, facing_3d, stack, mut nbt) =
                build_item_frame_nbt(support, normal, Some("diamond_sword"))
                    .expect("valid cardinal face");
            assert_eq!(facing_3d, expected_facing);
            assert_eq!(hang_arr, (support + normal).to_array());
            assert_eq!(
                stack.as_ref().map(|s| &*s.item),
                Some("minecraft:diamond_sword")
            );
            nbt.insert("id".into(), Tag::String("minecraft:glow_item_frame".into()));
            nbt.insert(
                "Pos".into(),
                Tag::List(
                    summon_pos
                        .into_iter()
                        .map(|v| Tag::Double(v.to_bits()))
                        .collect(),
                ),
            );
            let parsed = horizon_client::entity_nbt::item_frame_from_nbt(&Tag::Compound(nbt), 42)
                .expect("item_frame_from_nbt parses built NBT");
            assert_eq!(parsed.id, 42);
            assert_eq!(parsed.pos, hang_arr);
            assert_eq!(parsed.facing, expected_facing);
            assert!(parsed.glow);
            assert_eq!(parsed.rotation, 0);
            assert_eq!(
                parsed.item.as_ref().map(|s| &*s.item),
                Some("minecraft:diamond_sword")
            );
        }
        let (_, _, _, empty_stack, empty_nbt) =
            build_item_frame_nbt(support, glam::IVec3::Z, Some("minecraft:air")).unwrap();
        assert!(empty_stack.is_none());
        assert!(!empty_nbt.contains_key(&"Item".into()));
        assert_eq!(item_frame_facing_from_normal(glam::IVec3::ZERO), None);
        assert_eq!(item_frame_facing_from_normal(glam::IVec3::new(1, 1, 0)), None);
    }

    #[test]
    fn hanging_center_to_block_pos_inverts_bounds_exactly() {
        for facing in 0u8..4 {
            for (width, height) in [(1, 1), (2, 1), (1, 2), (2, 2), (4, 3)] {
                let p = Painting {
                    attachment_lifetime: Default::default(),
                    join: Default::default(),
                    id: 1,
                    pos: [12, 65, -8],
                    facing,
                    variant: Arc::from("minecraft:kebab"),
                    width,
                    height,
                    check_interval: 0,
                };
                let (lo, hi) = p.bounds();
                let center = glam::DVec3::new(
                    (lo[0] + hi[0]) * 0.5,
                    (lo[1] + hi[1]) * 0.5,
                    (lo[2] + hi[2]) * 0.5,
                );
                assert_eq!(
                    painting_block_pos_from_center(center, facing, width, height),
                    p.pos,
                    "painting facing={facing} size={width}x{height}"
                );
            }
        }
        for facing in 0u8..6 {
            let f = ItemFrame {
                attachment_lifetime: Default::default(),
                join: Default::default(),
                id: 2,
                pos: [-4, 80, 19],
                facing,
                glow: false,
                item: None,
                rotation: 0,
                drop_chance: 1.0,
                fixed: false,
                invisible: false,
                check_interval: 0,
                custom_name: None,
                random: horizon_core::random::EntityRandom::own(
                    horizon_client::random_source::entity(),
                ),
            };
            let (lo, hi) = f.bounds();
            let center = glam::DVec3::new(
                (lo[0] + hi[0]) * 0.5,
                (lo[1] + hi[1]) * 0.5,
                (lo[2] + hi[2]) * 0.5,
            );
            assert_eq!(
                item_frame_block_pos_from_center(center, facing),
                f.pos,
                "item_frame facing={facing}"
            );
        }
    }

    #[test]
    fn item_name_helpers_and_preview_sink_packing() {
        assert_eq!(
            normalize_namespaced_id("diamond_sword").as_deref(),
            Some("minecraft:diamond_sword")
        );
        assert_eq!(
            normalize_namespaced_id("custom:staff").as_deref(),
            Some("custom:staff")
        );
        assert_eq!(normalize_non_air_item_id(Some("air")), None);
        assert_eq!(normalize_non_air_item_id(Some("minecraft:air")), None);
        assert_eq!(humanize_item_id("minecraft:diamond_sword"), "Diamond Sword");
        assert_eq!(humanize_item_id("minecraft:glow_item_frame"), "Glow Item Frame");

        let mut verts = Vec::new();
        let mut sink = PreviewItemSink { out: &mut verts };
        sink.quad(ItemQuad {
            pos: [
                glam::Vec3::new(0.0, 0.0, 0.0),
                glam::Vec3::new(1.0, 0.0, 0.0),
                glam::Vec3::new(1.0, 1.0, 0.0),
                glam::Vec3::new(0.0, 1.0, 0.0),
            ],
            uv: [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]],
            foil_uv: [[0.0; 2]; 4],
            gui_glint_uv: None,
            normal: glam::Vec3::Z,
            color: 0x0011_2233, // bare RGB tint (alpha 0) on cutout quad -> alpha forced to 0xFF
            foil: Foil::None,
            light_emission: 0,
            cull_back: true,
            translucent: false,
            oit: false,
        });
        assert_eq!(verts.len(), 4);
        assert_eq!(verts[0].normal, [0, 0, 127, -126]);
        assert_eq!(verts[0].color, 0xFF33_2211);
        assert_eq!(verts[0].light, 240 | (240 << 8));
        assert_eq!(verts[0].layer, 0);
    }

    #[test]
    fn mob_pose_default_and_sanitization() {
        let def = StudioMobPose::default();
        assert_eq!(def.body_yaw, 0.0);
        assert_eq!(def.head_yaw, 0.0);
        assert_eq!(def.head_pitch, 0.0);
        assert_eq!(def.limb_position, 0.0);
        assert_eq!(def.limb_speed, 0.0);
        assert_eq!(def.attack_progress, 0.0);
        assert_eq!(def.age_ticks, 0.0);
        assert!(!def.crouching);

        let (clean, whole, partial) = sanitize_mob_pose(StudioMobPose {
            body_yaw: f32::NAN,
            head_yaw: 45.0,
            head_pitch: 140.0,
            limb_position: 3.25,
            limb_speed: 2.5,
            attack_progress: -0.4,
            age_ticks: 12.75,
            crouching: true,
        });
        assert_eq!(clean.body_yaw, 0.0);
        assert_eq!(clean.head_yaw, 45.0);
        assert_eq!(clean.head_pitch, 90.0);
        assert_eq!(clean.limb_position, 3.25);
        assert_eq!(clean.limb_speed, 1.0);
        assert_eq!(clean.attack_progress, 0.0);
        assert_eq!(whole, 12);
        assert!((partial - 0.75).abs() < 1e-6);
        assert!(clean.crouching);

        let (neg_age, neg_whole, neg_partial) = sanitize_mob_pose(StudioMobPose {
            age_ticks: -10.0,
            ..StudioMobPose::default()
        });
        assert_eq!(neg_age.age_ticks, 0.0);
        assert_eq!((neg_whole, neg_partial), (0, 0.0));
    }

    #[test]
    fn combat_hit_sanitization_and_knockback_juggle() {
        let (dmg, kb, ticks) =
            sanitize_combat_hit(-5.0, glam::Vec3::new(f32::NAN, 12.0, -9.0), 0);
        assert_eq!(dmg, 0.0);
        assert_eq!(kb, [0.0, MAX_STUDIO_KNOCKBACK, -MAX_STUDIO_KNOCKBACK]);
        assert_eq!(ticks, 1);

        let (dmg2, kb2, ticks2) =
            sanitize_combat_hit(6.5, glam::Vec3::new(0.25, 0.75, -0.5), 10);
        assert_eq!(dmg2, 6.5);
        assert!((kb2[0] - 0.25).abs() < 1e-6);
        assert!((kb2[1] - 0.75).abs() < 1e-6);
        assert!((kb2[2] + 0.5).abs() < 1e-6);
        assert_eq!(ticks2, 10);

        // Launcher from ground allows vertical impulses above vanilla's 0.4 cap.
        let launched = apply_combat_knockback(Vec3::ZERO, [0.2, 0.75, -0.1]);
        assert!((launched.x - 0.2).abs() < 1e-9);
        assert!((launched.y - 0.75).abs() < 1e-9);
        assert!((launched.z + 0.1).abs() < 1e-9);

        // Aerial juggle cancels downward fall velocity so upward pop stays responsive.
        let juggled = apply_combat_knockback(Vec3::new(0.1, -0.4, 0.0), [0.15, 0.5, 0.0]);
        assert!((juggled.x - 0.25).abs() < 1e-9);
        assert!((juggled.y - 0.5).abs() < 1e-9);

        // Zero vertical impulse preserves current vertical velocity.
        let preserved = apply_combat_knockback(Vec3::new(0.0, -0.25, 0.0), [0.3, 0.0, 0.0]);
        assert!((preserved.x - 0.3).abs() < 1e-9);
        assert!((preserved.y + 0.25).abs() < 1e-9);
    }
}
