import { defineConfig } from 'vite';
import path from 'node:path';

export default defineConfig({
  resolve: {
    alias: {
      'threejs-tree-gen': path.resolve(__dirname, '.cache/ProcThreeTree/src/index.js'),
    },
  },
  server: {
    port: 5173,
    open: false,
  },
  build: {
    target: 'es2022',
    assetsInlineLimit: 0,
  },
});
