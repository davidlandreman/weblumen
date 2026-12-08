import { defineConfig } from 'vite';
import { resolve } from 'path';

export default defineConfig({
  publicDir: false,
  build: {
    target: 'esnext',
    outDir: 'dist/lib',
    lib: {
      entry: {
        weblumen: resolve(__dirname, 'src/lib/index.ts'),
      },
      formats: ['es'],
    },
    rollupOptions: {
      external: (id) =>
        id === 'three' ||
        id.startsWith('three/') ||
        id === 'webnite' ||
        id.startsWith('webnite/'),
    },
  },
});
