"""DeviceSpec: the single source of every FLIPSCREEN number (eng review F4).

Base parameters are the canonical Device Spec table in the design doc. Every
derived value (rpm, lag, tip speed, hold, ...) is computed here, and the asset
builder and the shot 7 ticker read them from this module.

World frame (meters): X is the drum axis, Y points from the viewer (-Y) to the
back of the machine, Z is up. A world polar angle phi lives in the YZ plane:
point = drum_center + r * (0, cos phi, sin phi). The drum turns toward +phi.

Travel angle alpha (degrees) measures a leaf root's position along the
direction of travel from the aperture, so phi = aperture_world_deg + alpha.
Leaf lean psi (degrees) is measured from the radial line, positive with the
tip forward (downstream); the leaf's world direction is phi + psi.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Fixture2D:
    """A fixture as a cross-section in the YZ plane, extruded along X.

    segments: list of ((y0, z0), (y1, z1)) world-space line segments.
    half_thickness: half the fixture's thickness around each segment (m).
    x_extent: (x_min, x_max) of the fixture along the drum axis.
    contact: name of the leaf state allowed to touch it, or None.
    """

    name: str
    segments: tuple
    half_thickness: float
    x_extent: tuple
    contact: str | None = None


@dataclass(frozen=True)
class DeviceSpec:
    # Base parameters (design doc, Device Spec table)
    leaf_width_m: float = 2.4
    leaf_height_m: float = 1.35
    leaf_thickness_m: float = 0.003
    leaf_count: int = 120
    display_rate_hz: int = 30
    hub_radius_m: float = 0.65
    snap_ms: float = 18.0
    strobe_flash_ms: float = 0.5
    pack_lean_deg: float = 45.0
    jet_ms: float = 5.0
    # Gate travel angles (deg): aperture, wipe, print
    gate_alpha_deg: tuple = (("aperture", 0.0), ("wipe", 90.0), ("print", 180.0))
    # Re-cock rails: (name, center alpha deg, span deg). Spans are set by the
    # neighbor non-crossing limit (see leaf.py), not by the doc's 0.5 s guess.
    rails: tuple = (("rail45", 45.0, 76.0), ("rail135", 135.0, 76.0), ("rail270", 270.0, 120.0))
    # Bend amplitudes: tip deflection (m) at bow = 1 and whip = 1
    bow_tip_m: float = 0.012
    whip_tip_m: float = 0.05
    release_decay_ms: float = 40.0
    # Placement in the hall
    drum_center_z_m: float = 2.5
    aperture_world_deg: float = 135.0
    proscenium_y_m: float = -2.15
    proscenium_lip_m: float = 0.07
    proscenium_skirt_m: float = 1.2
    frame_height_m: float = 5.0
    machine_width_m: float = 3.2
    jet_standoff_m: float = 0.10  # gap between the snap arc and the jet array
    wipe_blade_radius_m: float = 1.97  # from the drum axis

    # ---- derived timing -------------------------------------------------
    @property
    def period_s(self) -> Fraction:
        return Fraction(1, self.display_rate_hz)

    @property
    def period_ms(self) -> float:
        return 1000.0 / self.display_rate_hz

    @property
    def rev_per_s(self) -> Fraction:
        return Fraction(self.display_rate_hz, self.leaf_count)

    @property
    def rpm(self) -> float:
        return float(60 * self.rev_per_s)

    @property
    def pitch_deg(self) -> Fraction:
        return Fraction(360, self.leaf_count)

    @property
    def deg_per_s(self) -> Fraction:
        return 360 * self.rev_per_s

    @property
    def hold_ms(self) -> float:
        return self.period_ms - self.snap_ms

    def ms_to_deg(self, ms: float) -> float:
        return float(self.deg_per_s) * ms / 1000.0

    @property
    def hold_half_deg(self) -> float:
        return self.ms_to_deg(self.hold_ms / 2.0)

    @property
    def snap_deg(self) -> float:
        return self.ms_to_deg(self.snap_ms)

    @property
    def snap_sweep_deg(self) -> float:
        """Nominal snap sweep: upstream pack lean to downstream pack lean."""
        return 2.0 * self.pack_lean_deg

    @property
    def avg_tip_speed_mps(self) -> float:
        return math.radians(self.snap_sweep_deg) * self.leaf_height_m / (self.snap_ms / 1000.0)

    @property
    def avg_tip_speed_kmh(self) -> float:
        return self.avg_tip_speed_mps * 3.6

    def gate_alpha(self, name: str) -> float:
        return dict(self.gate_alpha_deg)[name]

    @property
    def input_lag_leaves(self) -> int:
        d = (360.0 - self.gate_alpha("print") + self.gate_alpha("aperture")) % 360.0
        return round(d / float(self.pitch_deg))

    @property
    def input_lag_s(self) -> Fraction:
        return Fraction(self.input_lag_leaves, self.display_rate_hz)

    @property
    def diagonal_in(self) -> float:
        return math.hypot(self.leaf_width_m, self.leaf_height_m) / 0.0254

    @property
    def drum_diameter_m(self) -> float:
        return 2.0 * (self.hub_radius_m + self.leaf_height_m)

    @property
    def root_pitch_mm(self) -> float:
        return 1000.0 * math.radians(float(self.pitch_deg)) * self.hub_radius_m

    pixel_count: int = 0

    def ticker(self) -> str:
        """The shot 7 spec ticker, generated from the spec (F4)."""
        lag = self.input_lag_s
        lag_txt = f"{lag.numerator // lag.denominator}" if lag.denominator == 1 else f"{float(lag):.2f}"
        return (
            f"{self.display_rate_hz} fps / {self.leaf_count} leaves / "
            f"{round(self.diagonal_in)} in / {round(self.avg_tip_speed_kmh)} km/h / "
            f"{lag_txt} s lag / {self.pixel_count} pixels"
        )

    # ---- world geometry -------------------------------------------------
    def world_deg(self, alpha_deg: float) -> float:
        return self.aperture_world_deg + alpha_deg

    def polar_yz(self, phi_deg: float, r: float) -> tuple:
        p = math.radians(phi_deg)
        return (r * math.cos(p), self.drum_center_z_m + r * math.sin(p))

    def gate_root_yz(self, gate: str) -> tuple:
        return self.polar_yz(self.world_deg(self.gate_alpha(gate)), self.hub_radius_m)

    def held_direction_deg(self, gate: str) -> float:
        """World direction of a leaf pinned at a gate (fixed during the hold)."""
        a = self.gate_alpha(gate) - self.hold_half_deg
        return self.world_deg(a) - self.pack_lean_deg

    def screen_center(self) -> tuple:
        """World center of the held leaf face at the aperture (x, y, z)."""
        ry, rz = self.gate_root_yz("aperture")
        d = math.radians(self.held_direction_deg("aperture"))
        s = self.leaf_height_m / 2.0
        return (0.0, ry + s * math.cos(d), rz + s * math.sin(d))

    def fixtures(self) -> list:
        """Fixed hardware that leaves must clear (YZ cross-sections)."""
        w = self.leaf_width_m / 2.0
        out = []

        # Proscenium: the black aperture frame in front of the screen, outside
        # the aperture snap arc. Four bars around the opening, in plane y = py.
        py = self.proscenium_y_m
        cx, cy, cz = self.screen_center()
        h = self.leaf_height_m / 2.0
        border = 0.35
        out.append(Fixture2D("proscenium_top", (((py, cz + h + 0.02), (py, cz + h + border)),), 0.03, (-w - border, w + border)))
        # bottom bezel: a lip over the screen's bottom edge hides the just-snapped
        # leaves lying there, and the skirt below hides the re-cocking pack
        out.append(Fixture2D("proscenium_bottom", (((py, cz - h - self.proscenium_skirt_m), (py, cz - h + self.proscenium_lip_m)),),
                             0.03, (-w - border, w + border)))

        # Wipe blade: a fixed solvent-wet blade parallel to the axis, just inside
        # the tip circle where a snapping leaf passes radial (tip radius = R+L).
        # Packed leaves (lean +-45 deg) have a smaller tip radius and never reach it.
        a_mid = self.gate_alpha("wipe") + self.hold_half_deg + self.snap_deg / 2.0
        phi = self.world_deg(a_mid)
        by, bz = self.polar_yz(phi, self.wipe_blade_radius_m)
        ty, tz = self.polar_yz(phi, self.wipe_blade_radius_m + 0.06)
        out.append(Fixture2D("wipe_blade", (((by, bz), (ty, tz)),), 0.004, (-w - 0.05, w + 0.05), contact="wipe_snap"))

        # Print gate jet array: a fixed flat array tangent to the 90 deg snap arc
        # on its bisector, outside the swept quarter disc (R2-4).
        ry, rz = self.gate_root_yz("print")
        d0 = self.held_direction_deg("print")
        bis = math.radians(d0 + self.pack_lean_deg)
        dist = self.leaf_height_m + self.jet_standoff_m
        jy, jz = ry + dist * math.cos(bis), rz + dist * math.sin(bis)
        ty_, tz_ = -math.sin(bis), math.cos(bis)
        half = self.leaf_height_m / 2.0
        out.append(Fixture2D(
            "jet_array",
            (((jy - half * ty_, jz - half * tz_), (jy + half * ty_, jz + half * tz_)),),
            0.04, (-w - 0.05, w + 0.05)))

        # IR flash bar: beyond the landing edge of the print snap.
        land = math.radians(d0 + 2 * self.pack_lean_deg - 8.0)
        dist_ir = self.leaf_height_m + 0.12
        iy, iz = ry + dist_ir * math.cos(land), rz + dist_ir * math.sin(land)
        out.append(Fixture2D("ir_bar", (((iy, iz), (iy + 0.001, iz + 0.001)),), 0.05, (-w - 0.05, w + 0.05)))

        return out

    def strobe_lit_box(self) -> tuple:
        """Axis-aligned world box around everything the aperture strobe lights:
        the held leaf, the strobe bars and the haze between it and the proscenium.
        Returns ((xmin, ymin, zmin), (xmax, ymax, zmax))."""
        # Generous on purpose: a 40 deg strobe cone spills past the screen edges
        # into the drum behind it and the haze in front (red-team review). M0(c)
        # diffs a full-frame STROBE render against this border on an s04/s06 frame.
        cx, cy, cz = self.screen_center()
        w = self.leaf_width_m / 2.0 + 0.6
        h = self.leaf_height_m / 2.0 + 0.8
        return ((-w, self.proscenium_y_m - 0.4, cz - h), (w, cy + 1.0, cz + h))


SPEC = DeviceSpec()
