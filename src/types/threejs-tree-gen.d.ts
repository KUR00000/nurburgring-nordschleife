declare module 'threejs-tree-gen' {
  import type * as THREE from 'three';

  export interface TreeRecipe {
    species: string;
    seed?: number;
    height?: number;
    detail?: 'balanced' | 'closeup';
    resolution?: number;
    variant?: string;
    season?: number;
    autumn?: number;
    [key: string]: unknown;
  }

  export class ThreeJSTreeGen extends THREE.Group {
    constructor(recipe: TreeRecipe);
    dispose(): void;
  }

  export function createTree(recipe: TreeRecipe): ThreeJSTreeGen;
}
