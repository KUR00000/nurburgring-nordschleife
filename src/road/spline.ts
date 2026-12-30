/**
 * Compatibility facade forwarding road queries to the active real-world
 * Nürburgring Nordschleife circuit (`NordschleifeTrack`).
 * Re-exports pure math utilities (`seededRandom`, `noise2D`, `fbm2D`).
 */

import {
  fbm2D,
  getActiveTrack,
  noise2D,
  seededRandom,
  type TrackSample,
  type Vec3Like,
} from './nordschleife';

export const ROAD_HALF_WIDTH = 4.2;
export const ROAD_MESH_HALF_WIDTH = 5.0;
export const CHUNK_LENGTH = 80;

export type Vec3 = Vec3Like;
export type RoadSample = TrackSample;

export { fbm2D, noise2D, seededRandom };

export function sampleRoad(s: number): RoadSample {
  return getActiveTrack().sampleRoad(s);
}

export function roadElevationAt(sample: RoadSample, lateral: number): number {
  return getActiveTrack().roadElevationAt(sample, lateral);
}

export function roadBankAngle(curvature: number): number {
  return Math.max(-0.068, Math.min(0.068, -curvature * 3.8));
}

export function terrainHeight(
  s: number,
  lateral: number,
  worldX?: number,
  worldZ?: number,
): number {
  const track = getActiveTrack();
  const sample = track.sampleRoad(s);
  const wx = worldX ?? sample.pos.x + sample.right.x * lateral;
  const wz = worldZ ?? sample.pos.z + sample.right.z * lateral;
  return track.terrainHeightAtRoad(s, lateral, wx, wz);
}
